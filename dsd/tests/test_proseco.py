"""ProSeCo: objective, sampler, NFE accounting, training loop, adapter.

Upstream formulas (kuleshov-group/proseco ``diffusion.py``) are re-derived
here from their definition; upstream code is never imported.
"""

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from dsd import data_sources, train_mdlm
from dsd.mdlm import MDLM, MDLMConfig, ancestral_sample, load_mdlm, make_generator, nelbo_bpc
from dsd.proseco import (FrozenMDLMDraft, ProSeCo, ProSeCoConfig, ProSeCoSampler,
                         ProSeCoSamplerConfig, corrector_update, load_proseco, make_proseco,
                         mdlm_term_nelbo_bpc, nucleus, plan_nfe, proseco_sample)
from dsd.train_proseco import ProSeCoTrainConfig, train

from text8_pipeline import evaluate
from text8_pipeline.evaluator import ARTransformer, EvaluatorConfig, save_checkpoint
from text8_pipeline.samplers import Sampler, load_sampler

L = 32
M = 27  # mask id
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TINY = {"hidden_size": 64, "cond_dim": 32, "n_blocks": 2, "n_heads": 4, "dropout": 0.0}


def tiny_model(seed=0, **kw):
    torch.manual_seed(seed)
    model = ProSeCo(ProSeCoConfig.from_dict({"seq_len": L, "backbone": TINY, **kw}))
    # the port zero-initializes the output layer; make the outputs input-dependent
    for p in model.parameters():
        if p.abs().sum() == 0:
            nn.init.normal_(p, std=0.1)
    return model


class Table(nn.Module):
    """Stand-in backbone: the logits at a position depend only on its token."""

    def __init__(self, probs):
        super().__init__()
        self.table = nn.Parameter(torch.log(probs))

    def forward(self, indices, cond):
        return self.table[indices]

    @property
    def vocab_embed(self):  # MDLM.device looks here
        return SimpleNamespace(embedding=self.table)


def table_model(**kw):
    """mask -> p(0) = 0.5; token v -> p(v) = 0.9, except token 3 -> p(4) = 0.6, p(3) = 0.3."""
    probs = torch.zeros(28, 27, dtype=torch.float64)
    for v in range(27):
        probs[v] = 0.1 / 26
        probs[v, v] = 0.9
    probs[3] = 0.1 / 25
    probs[3, 4], probs[3, 3] = 0.6, 0.3
    probs[M] = 0.5 / 26
    probs[M, 0] = 0.5
    model = ProSeCo(ProSeCoConfig.from_dict({"seq_len": 4, "backbone": TINY, **kw}))
    model.backbone = Table(probs.float())
    return model


X0 = torch.tensor([[0, 1, 2, 3]])
XT = torch.tensor([[M, M, 2, 3]])
T = torch.tensor([0.5])  # loss weight 1 / t = 2


# --------------------------------------------------------------------------
# objective
# --------------------------------------------------------------------------
def test_loss_on_a_hand_checkable_case():
    out = table_model().losses(X0, t=T, xt=XT)
    log = math.log
    # first pass: both masked positions predict token 0 with p = 0.5
    mdlm = [-2 * log(0.5), -2 * log(0.5 / 26), 0.0, 0.0]
    assert out["mdlm_loss"][0].tolist() == pytest.approx(mdlm, rel=1e-5)
    # draft = argmax at EVERY position: masks -> 0, token 2 -> 2, token 3 -> 4 (an error at an unmasked position)
    assert out["corrector_xt"].tolist() == [[0, 0, 2, 4]]
    # corrector pass on [0, 0, 2, 4]; right positions use -w p, wrong ones -w log p (Eq. 11)
    corr = [-2 * 0.9, -2 * log(0.1 / 26), -2 * 0.9, -2 * log(0.1 / 26)]
    assert out["corrector_loss"][0].tolist() == pytest.approx(corr, rel=1e-5)
    assert out["loss"][0].tolist() == pytest.approx([a + b for a, b in zip(mdlm, corr)], rel=1e-5)

    # plain cross-entropy corrector term (Algorithm 1), unweighted, and loss weights
    out = table_model(corrector_loss_errors_upweighted=False, use_weighted_corrector_loss=False,
                      mdlm_loss_weight=0.5, corrector_loss_weight=3.0).losses(X0, t=T, xt=XT)
    corr = [-log(0.9), -log(0.1 / 26), -log(0.9), -log(0.1 / 26)]
    assert out["corrector_loss"][0].tolist() == pytest.approx(corr, rel=1e-5)
    assert out["loss"][0].tolist() == pytest.approx([0.5 * a + 3 * b for a, b in zip(mdlm, corr)], rel=1e-5)

    # the hand-checkable table above is also the smallest case of the split error metrics:
    # one of the two visible positions is drafted wrong (token 3 -> 4) and stays wrong after the
    # corrector pass (token 4 -> 4); one of the two masked positions is drafted wrong (x0 = 1 -> 0)
    from dsd.proseco import corrector_val_metrics
    m = table_model()
    m.sample_t = lambda n, *a, **k: T.expand(n)
    m.q_xt = lambda x0, *a, **k: XT.expand_as(x0)
    v = corrector_val_metrics(m, X0.numpy(), batch_size=1)
    assert v["val_draft_error_unmasked"] == 0.5 and v["val_draft_error_masked"] == 0.5
    assert v["val_draft_error"] == 0.5 and v["val_corrected_error_unmasked"] == 0.5

    # drafting only the masked positions keeps x0 elsewhere: [0, 0, 2, 3]
    out = table_model(use_model_outputs_as_corrector_input=False).losses(X0, t=T, xt=XT)
    assert out["corrector_xt"].tolist() == [[0, 0, 2, 3]]
    assert out["corrector_loss"][0].tolist() == pytest.approx(
        [-2 * 0.9, -2 * log(0.1 / 26), -2 * 0.9, -2 * 0.3], rel=1e-5)

    # the corrector term is off before corrector_training_start_step and at weight 0
    late = table_model(corrector_training_start_step=10)
    assert late.losses(X0, t=T, xt=XT, step=9)["corrector_xt"] is None
    assert late.losses(X0, t=T, xt=XT, step=10)["corrector_xt"] is not None
    off = table_model(corrector_loss_weight=0.0).losses(X0, t=T, xt=XT)
    assert off["corrector_xt"] is None and torch.equal(off["loss"], off["mdlm_loss"])


def test_mdlm_term_equals_the_mdlm_loss_and_total_is_the_sum():
    model = tiny_model()
    mdlm = MDLM(MDLMConfig.from_dict({"seq_len": L, "backbone": TINY}))
    mdlm.load_state_dict(model.state_dict())
    x0 = torch.randint(0, 27, (6, L), generator=make_generator(1))
    t = torch.linspace(0.15, 0.95, 6)
    out = model.losses(x0, make_generator(2), t=t)
    ref = mdlm.nll(x0, make_generator(2), t=t)  # SUBS loss of the same weights, same masks
    assert torch.equal(out["xt"], ref["xt"]) and (out["xt"] == M).any() and (out["xt"] != M).any()
    assert torch.allclose(out["mdlm_loss"], ref["nll"], atol=1e-6)

    # corrector term re-derived: second pass on the first pass's argmax, 1/t on every position
    with torch.no_grad():
        zeros = torch.zeros(6)
        draft = torch.log_softmax(model.backbone(out["xt"], zeros), -1).argmax(-1)
        clogp = torch.log_softmax(model.backbone(draft, zeros), -1).gather(-1, x0[..., None])[..., 0]
        corr = -(1 / t)[:, None] * torch.where(draft != x0, clogp, clogp.exp())
    assert torch.equal(out["corrector_xt"], draft)
    assert (draft != x0).any() and (draft[out["xt"] != M] != x0[out["xt"] != M]).any()
    assert torch.allclose(out["corrector_loss"], corr, rtol=1e-4, atol=1e-5)
    assert torch.allclose(out["loss"], out["mdlm_loss"] + out["corrector_loss"], atol=1e-6)
    assert model.loss(x0, make_generator(2)).ndim == 0


def test_training_times_respect_the_minimum_only_in_train_mode():
    model = tiny_model()
    model.train()
    t = model.sample_t(64, make_generator(0))
    assert float(t.min()) >= 0.1 and float(t.max()) <= 1.0
    # stratified: one time per stratum of [0.1, 1]
    assert torch.equal(((t - 0.1) / 0.9 * 64).floor().clamp(max=63).long(), torch.arange(64))
    model.eval()
    assert float(model.sample_t(64, make_generator(0)).min()) < 0.1  # eval: sampling_eps = 1e-3


def test_no_gradient_flows_from_the_corrector_term_into_the_first_pass():
    # Table model: the mask row is used by the first pass only (drafts hold no mask)
    for kw in ({}, {"use_argmax_for_corrector": False}):
        model = table_model(**kw)
        out = model.losses(X0, make_generator(0), t=T, xt=XT)
        assert out["corrector_xt"].dtype == torch.int64 and not out["corrector_xt"].requires_grad
        (g_corr,) = torch.autograd.grad(out["corrector_loss"].sum(), model.backbone.table, retain_graph=True)
        (g_mdlm,) = torch.autograd.grad(out["mdlm_loss"].sum(), model.backbone.table)
        assert torch.count_nonzero(g_corr[M]) == 0 and torch.count_nonzero(g_mdlm[M]) > 0

    # real backbone: the corrector gradient equals that of a standalone pass on the draft ids
    model = tiny_model()
    x0 = torch.randint(0, 27, (4, L), generator=make_generator(1))
    t = torch.tensor([0.2, 0.4, 0.6, 0.8])
    out = model.losses(x0, make_generator(2), t=t)
    params = [p for p in model.parameters()]
    g1 = torch.autograd.grad(out["corrector_loss"].mean(), params, allow_unused=True)
    clogp = model.log_p_full(out["corrector_xt"].clone(), torch.zeros(4)).gather(-1, x0[..., None])[..., 0]
    alone = (-(1 / t)[:, None] * torch.where(out["corrector_xt"] != x0, clogp, clogp.exp())).mean()
    g2 = torch.autograd.grad(alone, params, allow_unused=True)
    for a, b in zip(g1, g2):
        assert (a is None and b is None) or torch.allclose(a, b, atol=1e-6)


def test_draft_source_hook_replaces_the_corrector_input():
    model = tiny_model()
    x0 = torch.randint(0, 27, (4, L), generator=make_generator(1))
    t = torch.tensor([0.2, 0.4, 0.6, 0.8])
    seen = {}

    def clean_draft(**kw):
        seen.update(kw)
        return kw["x0"].clone()

    out = model.losses(x0, make_generator(2), t=t, draft_source=clean_draft)
    assert set(seen) == {"x0", "xt", "t", "sigma", "model_draft", "generator"}
    assert torch.equal(out["corrector_xt"], x0)
    assert torch.equal(seen["model_draft"], out["model_draft"]) and not torch.equal(out["model_draft"], x0)
    with torch.no_grad():
        p = torch.log_softmax(model.backbone(x0, torch.zeros(4)), -1).gather(-1, x0[..., None])[..., 0].exp()
    assert torch.allclose(out["corrector_loss"], -(1 / t)[:, None] * p, atol=1e-5)  # every position "right"
    base = model.losses(x0, make_generator(2), t=t)
    assert torch.equal(out["mdlm_loss"], base["mdlm_loss"])  # the first pass is untouched
    with pytest.raises(ValueError):
        model.losses(x0, make_generator(2), t=t, draft_source=lambda **kw: kw["xt"])  # mask ids are not a draft

    # a frozen MDLM as the common draft source: its argmax at masked positions, x0 elsewhere
    torch.manual_seed(5)
    teacher = MDLM(MDLMConfig.from_dict({"seq_len": L, "backbone": TINY}))
    nn.init.normal_(teacher.backbone.output_layer.linear.weight, std=0.5)
    out = model.losses(x0, make_generator(2), t=t, draft_source=FrozenMDLMDraft(teacher))
    masked = out["xt"] == M
    with torch.no_grad():
        ref = torch.log_softmax(teacher.backbone(out["xt"], torch.zeros(4)), -1).argmax(-1)
    assert torch.equal(out["corrector_xt"], torch.where(masked, ref, x0))
    assert not any(k.startswith("teacher") for k in model.state_dict())


# --------------------------------------------------------------------------
# NFE plan and sampler
# --------------------------------------------------------------------------
def test_plan_spends_exactly_the_budget():
    # paper setting: a loop of S = 3 after every step -> nfe / 4 unmasking steps
    p = plan_nfe(16, ProSeCoSamplerConfig(corrector_steps=3))
    assert (p["unmask_nfe"], p["corrector_nfe"], p["corrector_loops"], p["loop_steps"]) == (4, 12, 4, [1, 2, 3, 4])
    # leftover calls become extra unmasking steps at the start, without a loop
    p = plan_nfe(18, ProSeCoSamplerConfig(corrector_steps=3))
    assert (p["unmask_nfe"], p["corrector_nfe"], p["loop_steps"]) == (6, 12, [3, 4, 5, 6])
    assert p["eligible_steps_without_loop"] == 2
    # too small for a loop
    assert plan_nfe(3, ProSeCoSamplerConfig(corrector_steps=3))["corrector_loops"] == 0
    assert plan_nfe(4, ProSeCoSamplerConfig(corrector_steps=3))["loop_steps"] == [1]
    # every 2nd step, delayed start
    p = plan_nfe(16, ProSeCoSamplerConfig(corrector_steps=2, corrector_every_n_steps=2, corrector_start_iter=4))
    assert (p["unmask_nfe"], p["corrector_nfe"], p["loop_steps"]) == (10, 6, [6, 8, 10])
    assert plan_nfe(16, ProSeCoSamplerConfig(corrector_steps=0))["unmask_nfe"] == 16

    for nfe in range(1, 70):
        for S in range(0, 6):
            for every in (1, 2, 3):
                for start in (0, 5):
                    c = ProSeCoSamplerConfig(corrector_steps=S, corrector_every_n_steps=every,
                                             corrector_start_iter=start)
                    p = plan_nfe(nfe, c)
                    U, K = p["unmask_nfe"], p["corrector_loops"]
                    assert U >= 1 and U + S * K == nfe == U + p["corrector_nfe"]
                    assert len(p["loop_steps"]) == K
                    assert all(1 <= i <= U and i % every == 0 and i >= start for i in p["loop_steps"])
                    if S:  # one more loop would not fit
                        u2 = nfe - S * (K + 1)
                        assert u2 < 1 or sum(i % every == 0 and i >= start for i in range(1, u2 + 1)) < K + 1


def test_select_top_k_matches_algorithm_4():
    g = make_generator(0)
    probs = torch.softmax(3 * torch.randn(5, 12, 27, generator=g, dtype=torch.float64), -1)
    y = torch.randint(0, 27, (5, 12), generator=g)
    y[:, :6] = probs.argmax(-1)[:, :6]  # half the positions already agree
    y[4] = probs.argmax(-1)[4]  # one converged sequence
    for k in (1, 3, 12, 50):
        got = corrector_update(y, probs, ProSeCoSamplerConfig(corrector_top_k=k))
        for b in range(5):
            best = probs[b].argmax(-1)
            conf = [probs[b, i, best[i]].item() if best[i] != y[b, i] else -math.inf for i in range(12)]
            order = sorted(range(12), key=lambda i: -conf[i])[:k]
            want = y[b].clone()
            for i in order:
                if conf[i] > -math.inf:
                    want[i] = best[i]
            assert torch.equal(got[b], want)
        assert torch.equal(got[4], y[4])
    assert torch.equal(corrector_update(y, probs, ProSeCoSamplerConfig(corrector_sampling="argmax")),
                       probs.argmax(-1))
    s = corrector_update(y, probs, ProSeCoSamplerConfig(corrector_sampling="sample"), make_generator(1))
    assert s.shape == y.shape and not torch.equal(s, probs.argmax(-1))

    p = torch.tensor([[0.5, 0.3, 0.15, 0.05]], dtype=torch.float64)
    assert torch.allclose(nucleus(p, 0.9), torch.tensor([[0.5 / 0.8, 0.3 / 0.8, 0.0, 0.0]], dtype=torch.float64))
    assert nucleus(p, 1.0) is p


def count_calls(model):
    calls = []
    handle = model.backbone.register_forward_hook(lambda mod, args, out: calls.append((args[0] == M).any().item()))
    return calls, handle


@pytest.mark.parametrize("opts", [
    {},  # select_top_k, S = 3, every step
    {"corrector_sampling": "argmax", "corrector_steps": 2, "corrector_every_n_steps": 2},
    {"corrector_sampling": "sample", "corrector_steps": 1, "corrector_prior_is_argmax": False, "nucleus_p": 0.9},
    {"corrector_steps": 4, "corrector_start_iter": 3, "corrector_top_k": 4},
])
def test_sampler_is_valid_reproducible_and_uses_exactly_nfe_calls(opts):
    model = tiny_model().eval()
    scfg = ProSeCoSamplerConfig(**opts)
    for nfe in (1, 5, 8, 13, 16):
        calls, handle = count_calls(model)
        x, stats = proseco_sample(model, 6, L, nfe, make_generator(3), scfg)
        handle.remove()
        assert x.shape == (6, L) and x.dtype == torch.int64
        assert int(x.min()) >= 0 and int(x.max()) < 27
        # independent count of the network calls: total, and by kind (mask ids in the input or not)
        assert len(calls) == nfe == stats["calls"]
        plan = plan_nfe(nfe, scfg)
        assert sum(calls) == stats["unmask_calls"] == plan["unmask_nfe"]
        assert len(calls) - sum(calls) == stats["corrector_calls"] == plan["corrector_nfe"]
        again, _ = proseco_sample(model, 6, L, nfe, make_generator(3), scfg)
        other, _ = proseco_sample(model, 6, L, nfe, make_generator(4), scfg)
        assert torch.equal(x, again) and not torch.equal(x, other)


def test_zero_corrector_steps_is_the_mdlm_ancestral_sampler():
    model = tiny_model().eval()
    for nfe in (1, 4, 9):
        a, stats = proseco_sample(model, 5, L, nfe, make_generator(7), ProSeCoSamplerConfig(corrector_steps=0))
        b, calls = ancestral_sample(model, 5, L, nfe, make_generator(7))
        assert torch.equal(a, b) and stats["calls"] == calls == nfe and stats["corrector_calls"] == 0


def test_corrector_loop_changes_decoded_tokens_and_drives_the_unmasking():
    # Table model: the corrector maps token 3 to 4 and keeps everything else, the
    # unmasking pass proposes token 0 with p = 0.5 and e.g. token 3 with p = 0.5 / 26.
    model = table_model().eval()
    model.backbone.table.data[M, 3] = math.log(0.4)  # make 3 a common first draw
    scfg = ProSeCoSamplerConfig(corrector_steps=1, corrector_sampling="argmax")
    plain, _ = ancestral_sample(model, 400, 8, 4, make_generator(0))
    x, stats = proseco_sample(model, 400, 8, 8, make_generator(0), scfg)  # 4 unmasking steps + 4 loops
    assert (plain == 3).float().mean() > 0.2
    # every 3 decoded before the last step was turned into a 4; only tokens drawn in the very last
    # unmasking step can still be 3, and those are drawn from the corrector's output for an
    # argmax draft of zeros, i.e. p(3) = 0.1 / 26
    assert (x == 3).float().mean() < 0.01 and stats["corrector_changed_tokens"] > 0
    assert (x == 0).float().mean() > 0.8  # unmasking used the corrector output p(0 | draft 0) = 0.9


# --------------------------------------------------------------------------
# bound
# --------------------------------------------------------------------------
def test_bound_is_the_mdlm_term_nelbo_with_the_untrained_part_split_out():
    model = tiny_model().eval()
    tokens = torch.randint(0, 27, (40, L), generator=make_generator(1))
    out = mdlm_term_nelbo_bpc(model, tokens, seed=5, n_mc=2)
    assert np.array_equal(out["bound_bpc"], nelbo_bpc(model, tokens, 5, n_mc=2).numpy())
    low = out["untrained_t_part_bpc"]
    assert low.shape == (40,) and (low >= 0).all() and (low <= out["bound_bpc"] + 1e-12).all()
    # 80 stratified times on [1e-3, 1]: about a tenth fall below sampling_eps_training = 0.1
    assert 4 <= (low > 0).sum() <= 12


# --------------------------------------------------------------------------
# configs
# --------------------------------------------------------------------------
def test_shipped_configs_match_mdlm_outside_the_proseco_options():
    real = ProSeCoTrainConfig.from_yaml(CONFIGS / "proseco_text8.yaml")
    assert ProSeCo(real.model).num_params() == 92_422_939  # same network as MDLM
    m = real.model
    assert (m.sampling_eps_training, m.mdlm_loss_weight, m.corrector_loss_weight) == (0.1, 1.0, 1.0)
    assert m.use_weighted_corrector_loss and m.corrector_loss_errors_upweighted
    assert m.use_argmax_for_corrector and m.use_model_outputs_as_corrector_input
    assert m.corrector_training_start_step == 0 and not m.time_conditioning and not real.smoke

    for name in ("text8", "smoke"):
        ours = yaml.safe_load((CONFIGS / f"proseco_{name}.yaml").read_text())
        mdlm = yaml.safe_load((CONFIGS / f"mdlm_{name}.yaml").read_text())
        ours.pop("select_metric", None)
        assert ours.pop("out_dir") != mdlm.pop("out_dir")
        proseco_keys = set(ours["model"]) - set(mdlm["model"])
        assert proseco_keys <= {f for f in ProSeCoConfig.__dataclass_fields__} - set(MDLMConfig.__dataclass_fields__)
        ours["model"] = {k: v for k, v in ours["model"].items() if k not in proseco_keys}
        assert ours == mdlm
    assert ProSeCoTrainConfig.from_yaml(CONFIGS / "proseco_smoke.yaml").smoke
    with pytest.raises(ValueError):
        ProSeCoTrainConfig.from_dict({"select_metric": "test_bpc"})
    with pytest.raises(ValueError):
        ProSeCoTrainConfig.from_dict({"not_a_key": 1})


# --------------------------------------------------------------------------
# training (CPU smoke scale; never for results)
# --------------------------------------------------------------------------
@pytest.fixture()
def cfg(tiny_text8):
    return ProSeCoTrainConfig.from_dict({
        "model": {"seq_len": L, "backbone": TINY},
        "out_dir": str(tiny_text8 / "ckpt"), "data_dir": str(tiny_text8 / "data"),
        "seed": 0, "device": "cpu", "amp": False, "batch_size": 32, "max_steps": 40,
        "lr": 2e-3, "warmup_steps": 10, "ema_decay": 0.9, "log_every": 1000,
        "eval_every": 20, "val_blocks": 0, "eval_batch_size": 16, "smoke": True,
    })


def with_(cfg, **kw):
    cfg = copy.deepcopy(cfg)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_smoke_training_reduces_both_loss_terms(cfg, capsys):
    report = train(with_(cfg, max_steps=240, eval_every=80, log_every=40))
    h = report["history"]
    assert [e["step"] for e in h] == [80, 160, 240]
    for key in ("val_mdlm_nelbo_bpc", "val_mdlm_loss_bpc", "val_corrector_loss", "val_total_loss"):
        assert h[-1][key] < h[0][key], key
    assert h[-1]["val_mdlm_nelbo_bpc"] < 3.5  # from log2(27) = 4.75 at initialization
    assert h[-1]["val_corrected_error"] < h[-1]["val_draft_error"] < h[0]["val_draft_error"]
    assert all(e["val_nelbo_bpc"] == e["val_mdlm_nelbo_bpc"] for e in h)  # default select_metric
    # the per-position-type split is consistent with the totals and present in every entry
    for e in h:
        lo, hi = sorted((e["val_draft_error_masked"], e["val_draft_error_unmasked"]))
        assert lo <= e["val_draft_error"] <= hi
        lo, hi = sorted((e["val_corrected_error_masked"], e["val_corrected_error_unmasked"]))
        assert lo <= e["val_corrected_error"] <= hi

    lines = [ln for ln in capsys.readouterr().out.splitlines() if "train_loss_bits" in ln]
    mdlm = [float(ln.split("mdlm_bpc")[1].split()[0]) for ln in lines]
    corr = [float(ln.split("corrector")[1].split()[0]) for ln in lines]
    assert len(lines) == 6 and mdlm[-1] < mdlm[0] - 0.5 and corr[-1] < corr[0] - 0.5
    derr = [float(ln.split("draft_err_unmasked")[1].split()[0]) for ln in lines]
    assert all(0.0 <= d <= 1.0 for d in derr)  # logged on the raw weights at every log line

    assert report["kind"] == "proseco" and report["smoke"] and report["select_metric"] == "mdlm_nelbo"
    assert math.isfinite(report["test_nelbo_bpc"]) and "val_corrector_loss" in report["test_extra"]
    model, meta = load_proseco(Path(cfg.out_dir) / "best.pt")
    assert isinstance(model, ProSeCo) and not model.training and meta["train_cfg"]["smoke"]
    assert meta["model_cfg"]["sampling_eps_training"] == 0.1


def test_select_metric_and_split_hygiene(cfg, monkeypatch):
    real = data_sources.load_blocks
    seen = []

    def spy(split, *a, **k):
        seen.append(split)
        return real(split, *a, **k)

    monkeypatch.setattr(data_sources, "load_blocks", spy)  # the text8 source reads blocks here
    assert train(with_(cfg, select_metric="corrector_loss"), stop_at=20) is None
    assert seen == ["val"]  # training and selection never read the test split
    last = torch.load(Path(cfg.out_dir) / "last.pt", weights_only=False)
    assert last["history"][0]["val_nelbo_bpc"] == last["history"][0]["val_corrector_loss"]
    assert last["train_cfg"]["select_metric"] == "corrector_loss"


def _same(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}/{i}")
    elif isinstance(a, torch.Tensor):
        assert torch.equal(a, b), path
    else:
        assert a == b, path


def test_resume_is_identical_to_an_uninterrupted_run(cfg, tiny_text8):
    base = copy.deepcopy(cfg)
    base.model.backbone.dropout = 0.1  # exercises the global RNG state too
    base.model.use_argmax_for_corrector = False  # sampled drafts use the noise generator
    straight = with_(base, out_dir=str(tiny_text8 / "straight"))
    split = with_(base, out_dir=str(tiny_text8 / "split"))
    r1 = train(straight)
    assert train(split, stop_at=13) is None
    assert torch.load(Path(split.out_dir) / "last.pt", weights_only=False)["step"] == 13
    r2 = train(split, resume=True)
    a = torch.load(Path(straight.out_dir) / "last.pt", weights_only=False)
    b = torch.load(Path(split.out_dir) / "last.pt", weights_only=False)
    assert a["step"] == b["step"] == 40
    for key in ("model", "ema", "optimizer", "rng", "history", "best_val_bpc", "val_bpc"):
        _same(a[key], b[key], key)
    assert r1["history"] == r2["history"] and r1["test_nelbo_bpc"] == r2["test_nelbo_bpc"]


def test_zero_corrector_weight_trains_exactly_like_mdlm(cfg, tiny_text8):
    cfg = with_(cfg, max_steps=20, out_dir=str(tiny_text8 / "p"))
    cfg.model.corrector_loss_weight = 0.0
    cfg.model.sampling_eps_training = cfg.model.sampling_eps  # MDLM trains on [1e-3, 1]
    raw = {k: v for k, v in vars(cfg).items() if k not in ("model", "select_metric")}
    mcfg = train_mdlm.TrainConfig(model=MDLMConfig.from_dict({"seq_len": L, "backbone": TINY}),
                                  **{**raw, "out_dir": str(tiny_text8 / "m")})
    rp, rm = train(cfg), train_mdlm.train(mcfg)
    a = torch.load(tiny_text8 / "p" / "last.pt", weights_only=False)
    b = torch.load(tiny_text8 / "m" / "last.pt", weights_only=False)
    assert a["model"].keys() == b["model"].keys() and a["ema"]["shadow"].keys() == b["ema"]["shadow"].keys()
    for k in b["model"]:
        assert torch.allclose(a["model"][k], b["model"][k], atol=1e-6), k
    for k in b["ema"]["shadow"]:
        assert torch.allclose(a["ema"]["shadow"][k], b["ema"]["shadow"][k], atol=1e-6), k
    assert rp["val_nelbo_bpc"] == pytest.approx(rm["val_nelbo_bpc"], abs=1e-5)
    with pytest.raises(ValueError):
        load_proseco(tiny_text8 / "m" / "best.pt")  # an MDLM checkpoint has no trained corrector
    with pytest.raises(TypeError):
        load_mdlm(tiny_text8 / "p" / "best.pt")


def test_training_with_a_frozen_draft_source_runs(cfg):
    torch.manual_seed(5)
    teacher = MDLM(MDLMConfig.from_dict({"seq_len": L, "backbone": TINY}))
    report = train(with_(cfg, max_steps=10, eval_every=10), draft_source=FrozenMDLMDraft(teacher))
    assert report["draft_source"] == "FrozenMDLMDraft" and math.isfinite(report["val_nelbo_bpc"])
    assert train(with_(cfg, max_steps=10, eval_every=10, out_dir=cfg.out_dir + "2"))["draft_source"].startswith("model")


# --------------------------------------------------------------------------
# adapter
# --------------------------------------------------------------------------
@pytest.fixture()
def env(tiny_text8, cfg):
    train(cfg)
    torch.manual_seed(0)
    ev = ARTransformer(EvaluatorConfig(seq_len=L, n_layer=1, n_head=2, d_model=16, dropout=0.0))
    save_checkpoint(tiny_text8 / "ev.pt", ev, step=1, val_bpc=4.7, train_cfg={"seed": 0, "smoke": True})
    return tiny_text8


def test_adapter_follows_the_sampler_interface(env):
    ckpt = str(env / "ckpt" / "best.pt")
    s = load_sampler("dsd.proseco:make_proseco", ckpt=ckpt, device="cpu")
    assert isinstance(s, ProSeCoSampler) and isinstance(s, Sampler) and s.name == "proseco"
    a, b, c = s.sample(5, L, 8, 1), s.sample(5, L, 8, 1), s.sample(5, L, 8, 2)
    assert a.shape == (5, L) and a.dtype == torch.int64 and a.device.type == "cpu"
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert int(a.min()) >= 0 and int(a.max()) < 27 and s.last_nfe == 8
    info = s.info()
    split = info["nfe_split"]
    assert (split["unmask_nfe"], split["corrector_nfe"], split["calls"]) == (2, 6, 8)
    assert info["kind"] == "proseco" and info["smoke"] is True and info["weights"] == "ema"
    assert "NOT a bound" in info["bound"] and info["sampler_cfg"]["corrector_steps"] == 3
    json.dumps(info)
    s.sample(2, L, 7, 0)
    assert s.last_nfe == 7 and s.info()["nfe_split"]["unmask_nfe"] == 4

    tokens = torch.from_numpy(np.load(env / "data" / "test.npy")[: 6 * L].reshape(6, L).astype(np.int64))
    bound = s.bound_bpc(tokens, 3)
    assert set(bound) == {"bound_bpc", "untrained_t_part_bpc"} and bound["bound_bpc"].shape == (6,)
    assert np.array_equal(bound["bound_bpc"], s.bound_bpc(tokens, 3)["bound_bpc"])

    none = make_proseco(ckpt, device="cpu", bound="none", corrector_steps=0)
    assert none.bound_bpc is None and none.info()["bound"] is None
    with pytest.raises(TypeError):
        make_proseco(ckpt, device="cpu", corrector_stepz=2)


def test_end_to_end_through_the_eval_cli(env):
    ckpt = env / "ckpt" / "best.pt"
    results = evaluate.main([
        "--num-samples", "48", "--seq-len", str(L), "--sample-batch-size", "20",
        "--data-dir", str(env / "data"), "--manifest", str(env / "m.json"),
        "--out-dir", str(env / "results"), "--n-boot", "50", "--cost-batch-size", "8",
        "--cost-batches", "2", "--device", "cpu",
        "--sampler", "dsd.proseco:make_proseco", "--sampler-arg", f"ckpt={ckpt}",
        "--sampler-arg", "device=cpu", "--sampler-arg", "corrector_steps=1",
        "--sampler-arg", "corrector_sampling=argmax",
        "--model", "proseco", "--checkpoint", "smoke", "--nfe", "4", "9", "--seed", "0",
        "--evaluator-ckpt", str(env / "ev.pt"), "--bound", "--save-samples"])
    assert len(results) == 2
    out = env / "results" / "proseco" / "smoke"
    for nfe, unmask in ((4, 2), (9, 5)):
        r = json.loads((out / f"nfe{nfe:04d}_seed0.json").read_text())
        assert (r["model"], r["nfe"], r["num_samples"], r["seq_len"]) == ("proseco", nfe, 48, L)
        assert r["generation"]["nfe_reported_by_sampler"] == [nfe]
        assert not any("sampler reported NFE" in w for w in r["warnings"])
        si = r["sampler_info"]
        assert si["kind"] == "proseco" and si["smoke"] is True
        assert si["nfe_split"]["unmask_nfe"] == unmask and si["nfe_split"]["corrector_nfe"] == nfe - unmask
        for k in ("eval_bpc", "unigram_entropy_bits"):
            assert math.isfinite(r["metrics"][k]["value"]), k
        b = r["bound"]
        assert 0 < b["bound_bpc"]["value"] < 6 and 0 <= b["untrained_t_part_bpc"]["value"] < b["bound_bpc"]["value"]
        assert r["cost"]["nfe"] == nfe
        samples = np.load(out / f"nfe{nfe:04d}_seed0.samples.npy")
        assert samples.shape == (48, L) and samples.max() < 27
