import math

import numpy as np
import pytest
import torch

from dsd.dit import DiTConfig
from dsd.draft_state import (DRAFT, FINAL, MASK, DraftState, DraftStateConfig, alpha, beta,
                             draft_entropy, estimate_nelbo, load_draft_state, mask_prob, sample)
from dsd.mdlm import MDLM, MDLMConfig, make_generator

V = 11


def tiny(p=None, V=V, pad_id=None):
    b = dict(hidden_size=32, cond_dim=16, n_blocks=1, n_heads=2, dropout=0.0)
    return DraftStateConfig.from_dict({"num_classes": V, "draft_correct_prob": p, "seq_len": 16,
                                       "pad_id": pad_id, "backbone": b})


def test_config_and_param_count():
    cfg = tiny()
    assert cfg.backbone.vocab_size == 2 * V + 1 and cfg.backbone.out_dim == V
    assert cfg.p_correct == pytest.approx(1 / V)
    with pytest.raises(ValueError):
        DraftStateConfig(backbone=DiTConfig(vocab_size=V + 1, out_dim=V), num_classes=V)
    # same DiT as MDLM except V extra embedding rows (drafts)
    b = DiTConfig(vocab_size=V + 1, out_dim=V, **{k: getattr(cfg.backbone, k) for k in
                                                   ("hidden_size", "cond_dim", "n_blocks", "n_heads", "dropout")})
    mdlm = MDLM(MDLMConfig(backbone=b, num_classes=V))
    assert DraftState(cfg).num_params() - mdlm.num_params() == V * cfg.backbone.hidden_size
    # full-size LM1B arm: +V*768 over an MDLM with the same output width
    full = DraftStateConfig()
    assert full.backbone.vocab_size == 61045 and full.backbone.out_dim == 30522


@pytest.mark.parametrize("p", [None, 0.5, 0.0, 1.0, 0.2])
def test_kernel_and_credit(p):
    model = DraftState(tiny(p))
    pc = model.cfg.p_correct
    g = make_generator(0)
    x0 = torch.randint(0, V, (4000, 16), generator=g)
    d = model.sample_drafts(x0, g)
    assert d.min() >= 0 and d.max() < V
    assert (d == x0).float().mean().item() == pytest.approx(pc, abs=0.01)
    # off-target drafts uniform over V \ {x}
    off = (d - x0) % V
    off = off[off != 0]
    if len(off):
        freq = torch.bincount(off, minlength=V)[1:].float() / len(off)
        assert torch.allclose(freq, torch.full_like(freq, 1 / (V - 1)), atol=0.01)
    # closed-form entropy = enumerated entropy of K(.|x)
    k = np.array([pc] + [(1 - pc) / (V - 1)] * (V - 1))
    k = k[k > 0]
    assert draft_entropy(pc, V) == pytest.approx(float(-(k * np.log(k)).sum()), abs=1e-12)
    if p is None:
        assert draft_entropy(pc, V) == pytest.approx(math.log(V))


def test_stage_marginals():
    model = DraftState(tiny(0.5))
    g = make_generator(1)
    for tv in (0.1, 0.5, 0.9):
        x0 = torch.randint(0, V, (2000, 16), generator=g)
        t = torch.full((2000,), tv)
        z, stage = model.q_zt(x0, model.sample_drafts(x0, g), t, g)
        for s, f in ((FINAL, alpha), (DRAFT, beta), (MASK, mask_prob)):
            assert (stage == s).float().mean().item() == pytest.approx(f(tv), abs=0.01)
        assert torch.equal(z[stage == FINAL], x0[stage == FINAL])
        assert (z[stage == DRAFT] >= V).all() and (z[stage == DRAFT] < 2 * V).all()
        assert (z[stage == MASK] == 2 * V).all()
    # each token is proposed once and reviewed once in expectation
    ts = np.linspace(1e-6, 1, 200001)
    assert np.trapezoid(mask_prob(ts) * 2 / ts, ts) == pytest.approx(1.0, abs=1e-4)
    assert np.trapezoid(beta(ts) / ts, ts) == pytest.approx(1.0, abs=1e-4)


def test_uniform_arm_mask_term_equals_credit():
    """With uniform drafts the optimal proposal is uniform; an untrained model
    (zero-initialised output layer) outputs exactly uniform logits, so its
    expected mask term is the credit log V."""
    torch.manual_seed(0)
    model = DraftState(tiny(None))
    blocks = np.random.default_rng(0).integers(0, V, (2000, 16))
    r = estimate_nelbo(model, blocks, batch_size=500, seed=0, n_mc=4)
    assert r["mask_term_nats"] == pytest.approx(math.log(V), rel=0.03)
    assert r["draft_term_nats"] == pytest.approx(math.log(V), rel=0.03)
    assert r["nelbo_nats"] == pytest.approx(r["uncorrected_nats"] - math.log(V))
    assert r["ppl"] == pytest.approx(math.exp(r["nelbo_nats"]))


def test_loss_backprop_and_padding():
    model = DraftState(tiny(0.5, pad_id=0))
    g = make_generator(0)
    x0 = torch.randint(1, V, (8, 16), generator=g)
    x0[:, 10:] = 0  # padding
    loss, terms = model.loss(x0, g)
    assert torch.isfinite(loss) and loss.requires_grad
    loss.backward()
    assert model.backbone.vocab_embed.embedding.grad is not None
    out = model.nll(x0, make_generator(3))
    assert (out["mask_term"][:, 10:] == 0).all() and (out["draft_term"][:, 10:] == 0).all()
    assert not out["valid"][:, 10:].any()


@pytest.mark.parametrize("nfe", [2, 3, 8])
def test_sampler(nfe):
    model = DraftState(tiny(0.5)).eval()
    ids, calls, stats = sample(model, 6, 16, nfe, generator=make_generator(0))
    assert calls == nfe and ids.shape == (6, 16)
    assert ids.min() >= 0 and ids.max() < V
    assert stats["reviewed"] == 6 * 16  # every token reviewed exactly once
    with pytest.raises(ValueError):
        sample(model, 2, 16, 1)


def test_save_load_roundtrip(tmp_path):
    from dsd.ema import EMA
    from dsd.mdlm import save_checkpoint

    model = DraftState(tiny(0.5))
    save_checkpoint(tmp_path / "c.pt", model, EMA(model, 0.9))
    loaded, _ = load_draft_state(tmp_path / "c.pt")
    assert loaded.cfg == model.cfg
    for a, b in zip(loaded.state_dict().values(), model.state_dict().values()):
        assert torch.equal(a, b)
