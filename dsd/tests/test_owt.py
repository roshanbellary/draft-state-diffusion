"""OpenWebText data format, upstream checkpoint loading and the upstream
sampler ports (CPU, tiny random models, no downloads)."""

import numpy as np
import pytest
import torch

from dsd import owt_data
from dsd.dit import DiT, DiTConfig
from dsd.upstream_ckpt import UpstreamDenoiser, infer_config, load_upstream
from dsd.upstream_samplers import (SamplerSpec, nucleus_sorted, remdm_step_probs, sample, sample_tokens,
                                   select_top_k_changes, token_probs, top_prob)

V, L = 20, 16  # real tokens (mask id = V), sequence length


def tiny_model(seed=0) -> UpstreamDenoiser:
    torch.manual_seed(seed)
    m = UpstreamDenoiser(DiTConfig(vocab_size=V + 1, hidden_size=32, cond_dim=16, n_blocks=2, n_heads=2), V)
    with torch.no_grad():  # upstream zero-initialises the output layer; make the logits non-trivial
        m.backbone.output_layer.linear.weight.normal_(0, 0.5)
    return m.eval()


def test_grouping_matches_upstream_group_texts():
    rng = np.random.default_rng(0)
    docs = [rng.integers(0, 50000, size=int(n)).tolist() for n in rng.integers(1, 60, size=2500)]
    blocks = owt_data.group_documents(docs, seq_len=16, batch=1000)
    assert (blocks[:, 0] == owt_data.BOS_ID).all() and (blocks[:, -1] == owt_data.EOS_ID).all()
    # per batch of 1000 documents: concatenate doc + EOS, cut into 14-token chunks, drop the remainder
    expect, row = [], 0
    for i in range(0, len(docs), 1000):
        flat = [t for d in docs[i: i + 1000] for t in d + [owt_data.EOS_ID]]
        for j in range(0, (len(flat) // 14) * 14, 14):
            expect.append(flat[j: j + 14])
    assert blocks.shape == (len(expect), 16)
    assert (blocks[:, 1:-1] == np.asarray(expect)).all()
    lens = np.array([len(d) + 1 for d in docs])
    assert owt_data.blocks_per_batch(lens, 16, 1000).sum() == len(expect)


def test_write_split_agrees_with_reference(tmp_path):
    rng = np.random.default_rng(1)
    docs = [rng.integers(0, 50000, size=int(n)) for n in rng.integers(1, 3000, size=2300)]
    file_lens, start = [], 0
    for i, n in enumerate((700, 900, 700)):  # three "parquet files"
        part = docs[start: start + n]
        flat = np.concatenate([np.append(d, owt_data.EOS_ID) for d in part]).astype(np.uint16)
        flat.tofile(tmp_path / f"tok-{i:05d}.bin")
        file_lens.append(np.array([len(d) + 1 for d in part], dtype=np.uint32))
        start += n
    for name, lo, hi in (("train", 0, 2100), ("valid", 2100, 2300)):
        info = owt_data._write_split(name, tmp_path, tmp_path, file_lens, lo, hi)
        got = owt_data.load_owt(name, tmp_path)
        want = owt_data.group_documents([d.tolist() for d in docs[lo:hi]])
        assert got.shape == want.shape == (info["blocks"], owt_data.SEQ_LEN)
        assert (np.asarray(got) == want).all()


def test_decode_keeps_special_tokens_and_marks_masks():
    tok = pytest.importorskip("transformers")
    try:
        t = owt_data.get_tokenizer()
    except Exception:
        pytest.skip("gpt2 tokenizer not available offline")
    ids = t("Hello world . Isn't it ?", add_special_tokens=False)["input_ids"]
    row = np.array([owt_data.BOS_ID] + ids + [owt_data.MASK_ID, owt_data.EOS_ID])
    text = owt_data.decode(row[None])[0]
    assert text == "<|endoftext|>Hello world. Isn't it?[PAD]<|endoftext|>"
    del tok


def test_upstream_loader_roundtrip(tmp_path):
    from safetensors.torch import save_file

    src = tiny_model(3)
    for prefix in ("backbone.", ""):
        state = {prefix + k: v for k, v in src.backbone.state_dict().items() if k != "rotary_emb.inv_freq"}
        path = tmp_path / f"m{len(prefix)}.safetensors"
        save_file(state, str(path))
        got, info = load_upstream(path, n_heads=2)
        assert got.mask_id == V and info["params"] == src.backbone.num_params()
        x = torch.randint(0, V + 1, (2, L))
        assert torch.allclose(got.logits(x), src.logits(x))
    cfg = infer_config(src.backbone.state_dict(), n_heads=2)
    assert (cfg.vocab_size, cfg.hidden_size, cfg.cond_dim, cfg.n_blocks) == (V + 1, 32, 16, 2)
    assert isinstance(got.backbone, DiT)


def test_nucleus_and_token_sampling():
    torch.manual_seed(0)
    p = torch.tensor([[0.5, 0.3, 0.15, 0.05]], dtype=torch.float64)
    sp, idx = nucleus_sorted(p, 0.9)
    assert idx.tolist() == [[0, 1, 2, 3]] and torch.allclose(sp, torch.tensor([[0.625, 0.375, 0.0, 0.0]], dtype=torch.float64))
    sp, _ = nucleus_sorted(torch.tensor([[0.95, 0.05]], dtype=torch.float64), 0.9)
    assert sp.tolist() == [[1.0, 0.0]]  # the top token is always kept
    logits = torch.randn(1, V + 1).repeat(20000, 1)
    g = torch.Generator().manual_seed(0)
    for kind in ("remdm", "proseco", "corrector"):
        probs = token_probs(logits[:1], V, kind)
        assert probs[0, V] == 0 and abs(float(probs.sum()) - 1) < 1e-5
        tok = sample_tokens(logits, V, 0.9, kind, g)
        sp, idx = nucleus_sorted(probs.double(), 0.9)
        want = torch.zeros(V + 1, dtype=torch.float64).scatter_(0, idx[0], sp[0])
        freq = torch.bincount(tok, minlength=V + 1).double() / len(tok)
        assert (freq[want == 0] == 0).all() and (freq - want).abs().max() < 0.015


@pytest.mark.parametrize("method,eta", [("mdlm", 0.0), ("remdm-cap", 0.04), ("remdm-rescale", 0.015),
                                        ("remdm-loop", 0.02)])
def test_remdm_step_probabilities_are_valid(method, eta):
    for steps in (8, 128, 1024):
        spec = SamplerSpec(method=method, steps=steps, eta=eta)
        ts = torch.linspace(1, spec.eps, steps + 1)
        dt = (1 - spec.eps) / steps
        for i in range(steps):
            pu, pr = remdm_step_probs(spec, float(ts[i]), dt)
            assert -1e-9 <= pu <= 1 + 1e-9 and 0 <= pr <= 1, (method, steps, i, pu, pr)
    # sigma = 0 is the MDLM step
    spec0 = SamplerSpec(method="remdm-cap", steps=16, eta=0.0)
    pu, pr = remdm_step_probs(spec0, 0.5, 1 / 16)
    pm, _ = remdm_step_probs(SamplerSpec(method="mdlm", steps=16), 0.5, 1 / 16)
    assert pr == 0 and abs(pu - pm) < 1e-12


@pytest.mark.parametrize("spec", [
    SamplerSpec(method="mdlm", steps=12),
    SamplerSpec(method="mdlm", steps=12, precision="exact"),
    SamplerSpec(method="remdm-cap", steps=12, eta=0.2),
    SamplerSpec(method="remdm-loop", steps=40, eta=0.1),
    SamplerSpec(method="proseco", steps=6, corrector_steps=3, corrector_top_k=4),
])
def test_samplers_run_and_count_calls(spec):
    model = tiny_model()
    g = torch.Generator().manual_seed(1)
    x, st = sample(model, spec, batch=5, seq_len=L, generator=g, amp=False)
    assert x.shape == (5, L) and int(x.max()) <= V
    nfe = st["nfe"]
    if spec.method == "proseco":
        assert (st["denoiser_nfe"] <= spec.steps).all() and (st["corrector_nfe"] <= spec.steps * spec.corrector_steps).all()
        assert (st["masks_left"] == (x == V).sum(1)).all()
    else:
        assert not (x == V).any()  # noise removal fills every mask
        assert (nfe >= 2).all() and (nfe <= spec.steps + 1).all()
    # same seed, same samples; and the result does not depend on the forward batch size
    x2, _ = sample(model, spec, batch=5, seq_len=L, generator=torch.Generator().manual_seed(1), amp=False, fwd_batch=2)
    assert (x == x2).all()


def test_mdlm_cache_matches_uncached_sampler():
    """With caching, the network is only re-run for rows that changed; the
    samples must be the ones an uncached sampler draws from the same noise."""
    model = tiny_model()
    spec = SamplerSpec(method="mdlm", steps=64, nucleus_p=1.0, precision="exact")
    x, st = sample(model, spec, batch=4, seq_len=L, generator=torch.Generator().manual_seed(5), amp=False)
    assert (st["nfe"] < spec.steps + 1).any()  # 64 steps for 16 tokens: some steps change nothing
    # reference: recompute the logits for every row at every step
    g = torch.Generator().manual_seed(5)
    ref = torch.full((4, L), V, dtype=torch.int64)
    ts = torch.linspace(1, spec.eps, spec.steps + 1)
    dt = (1 - spec.eps) / spec.steps
    for i in range(spec.steps):
        t = float(ts[i])
        lg = model.logits(ref, False)
        u = torch.rand(ref.shape, generator=g, dtype=torch.float64)
        un = (ref == V) & (u < dt / t)
        b, l = un.nonzero(as_tuple=True)
        if b.numel():
            ref[b, l] = sample_tokens(lg[b, l], V, 1.0, "exact", g)
    lg = model.logits(ref, False)
    left = ref == V
    ref[left] = lg[..., :V].argmax(-1)[left]
    assert (x == ref).all()


@pytest.mark.parametrize("top_p", [0.9, 1.0])
def test_select_top_k_changes_matches_brute_force(top_p):
    """The bounded-cost selection picks the positions upstream's sort picks."""
    torch.manual_seed(0)
    R, Lq, Vq, k = 6, 40, 30, 5
    for scale in (0.5, 2.0, 6.0):  # flat to peaked distributions
        logits = torch.randn(R, Lq, Vq + 1) * scale
        diff = torch.rand(R, Lq) < torch.tensor([0.05, 0.1, 0.3, 0.6, 0.9, 1.0])[:, None]
        got = select_top_k_changes(logits, diff, k, Vq, top_p)
        conf = torch.full((R, Lq), -float("inf"), dtype=torch.float64)
        bi, li = diff.nonzero(as_tuple=True)
        conf[bi, li] = top_prob(logits[bi, li], Vq, top_p, "corrector")
        val, pos = conf.topk(k, dim=1)
        want = torch.zeros_like(diff).scatter_(1, pos, val > -float("inf"))
        assert (got == want).all(), (top_p, scale)
        assert (got.sum(1) == diff.sum(1).clamp(max=k)).all() and not (got & ~diff).any()


def test_cumsum_upstream_shape_is_a_plain_cumsum_in_float64():
    from dsd.upstream_samplers import cumsum_upstream_shape

    x = torch.rand(7, 50, dtype=torch.float64)
    assert torch.allclose(cumsum_upstream_shape(x, rows=4), torch.cumsum(x, -1))
    assert torch.allclose(cumsum_upstream_shape(x, rows=16), torch.cumsum(x, -1))
