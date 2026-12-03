import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from dsd.dit import DiT, DiTConfig
from dsd.draft_diagnostics import correction_diagnostics
from dsd.draft_state import alpha, beta, binary_entropy
from dsd.mdlm import MDLM, MDLMConfig, make_generator
from dsd.teacher_draft import (DRAFT, FINAL, MASK, TeacherDraft, TeacherDraftConfig, TeacherKernel,
                               UniformKernel, build_kernel, build_model, copy_rows_loss, copy_rows_loss_chunked,
                               estimate_bound, hash_partition,
                               infer_backbone_config, load_frozen_backbone, load_teacher_draft, nelbo_terms,
                               read_backbone_state, sample)

REPO = Path(__file__).resolve().parents[2]
BB = dict(hidden_size=32, cond_dim=16, n_blocks=1, n_heads=2, dropout=0.0)
# three vocabulary layouts: (input rows, output width, mask id)
LAYOUTS = {"bert": (12, None, 5), "gpt2": (12, None, 11), "text8": (12, 11, 11)}


def cfg_for(layout="gpt2", arm="visible", source="uniform", rho=0.3, **kw):
    rows, out, mask = LAYOUTS[layout]
    return TeacherDraftConfig.from_dict({"backbone": {**BB, "vocab_size": rows, "out_dim": out}, "mask_id": mask,
                                         "arm": arm, "draft_source": source, "rho": rho, "seq_len": 16, **kw})


def randomize(module, seed=0, scale=0.5):
    """Give every parameter (the output layers start at zero) a non-trivial value."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))
    return module


def tokens(cfg, shape, seed=0):
    """Random token ids of the layout (never the mask)."""
    x = torch.randint(0, cfg.num_tokens, shape, generator=make_generator(seed))
    return x + (x >= cfg.mask_id).long() if cfg.mask_in_output else x


def teacher_for(cfg, seed=1):
    return randomize(DiT(DiTConfig(**{**BB, "vocab_size": cfg.backbone.vocab_size,
                                      "out_dim": cfg.backbone.out_dim})), seed).eval()


# --------------------------------------------------------------------------
# configuration and parameters
# --------------------------------------------------------------------------
@pytest.mark.parametrize("layout", LAYOUTS)
def test_layouts_and_param_counts(layout):
    rows, out, mask = LAYOUTS[layout]
    cfg = cfg_for(layout)
    assert cfg.out_width == (rows if out is None else out)
    assert cfg.num_tokens == 11 and cfg.mask_in_output == (layout != "text8")
    base = DiT(cfg.backbone).num_params()
    H = BB["hidden_size"]
    assert TeacherDraft(cfg_for(layout, "visible")).num_params() == base + 2 * H + 1
    assert TeacherDraft(cfg_for(layout, "hidden")).num_params() == base + 1
    assert TeacherDraft(cfg_for(layout, "mdlm")).num_params() == base
    assert TeacherDraft(cfg_for(layout, "visible", copy_bias=False)).num_params() == base + 2 * H
    groups = TeacherDraft(cfg).param_groups()
    assert [g["lr_mult"] for g in groups] == [1.0, 10.0]
    assert sum(p.numel() for p in groups[1]["params"]) == 2 * H + 1
    assert len(TeacherDraft(cfg_for(layout, "mdlm")).param_groups()) == 1
    for bad in (dict(arm="x"), dict(source="x"), dict(rho=1.5), dict(partition="x")):
        with pytest.raises(ValueError):
            cfg_for(layout, **bad)


# --------------------------------------------------------------------------
# kernels
# --------------------------------------------------------------------------
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("rho", [0.0, 0.3, 1.0])
def test_uniform_kernel(layout, rho):
    cfg = cfg_for(layout, rho=rho)
    k = UniformKernel(cfg)
    x0 = tokens(cfg, (3000, 16))
    valid = torch.ones_like(x0, dtype=torch.bool)
    d, credit, info = k.sample(x0, valid, make_generator(1))
    assert (d != x0).float().mean().item() == pytest.approx(rho, abs=0.01)
    assert ((d != x0) == info["wrong"]).all()
    assert not (d == cfg.mask_id).any() and d.max() < cfg.out_width
    w = k.wrong_tokens(x0, make_generator(2))
    assert not (w == x0).any() and not (w == cfg.mask_id).any() and w.max() < cfg.out_width
    # wrong tokens uniform over the other tokens: every (x, w != x) pair equally likely
    freq = torch.bincount(w[x0 == x0[0, 0]], minlength=cfg.out_width).float()
    freq = freq[freq > 0] / freq.sum()
    assert len(freq) == cfg.num_tokens - 1
    assert torch.allclose(freq, torch.full_like(freq, 1 / (cfg.num_tokens - 1)), atol=0.02)
    # closed-form credit = entropy of K(. | x)
    n = cfg.num_tokens
    K = np.array([1 - rho] + [rho / (n - 1)] * (n - 1))
    K = K[K > 0]
    assert k.credit_per_token == pytest.approx(float(-(K * np.log(K)).sum()), abs=1e-12)
    assert torch.allclose(credit, torch.full_like(credit, 16 * k.credit_per_token))


def dense_pi_tilde(cfg, teacher, x0, part):
    """pi~ for every position, straight from the definition (dense teacher calls)."""
    out = torch.zeros(x0.shape + (cfg.out_width,), dtype=torch.float64)
    zeros = torch.zeros(x0.shape[0])
    for half in (part, ~part):
        logits = teacher(torch.where(half, cfg.mask_id, x0), zeros).double()
        if cfg.mask_in_output:
            logits[..., cfg.mask_id] = -math.inf
        w = torch.softmax(logits / cfg.teacher_temperature, -1) + cfg.teacher_eps
        if cfg.mask_in_output:
            w[..., cfg.mask_id] = 0
        w.scatter_(-1, x0[..., None], 0.0)
        out[half] = (w / w.sum(-1, keepdim=True))[half]
    return out


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("partition", ["hash", "random"])
def test_teacher_kernel(layout, partition):
    cfg = cfg_for(layout, source="teacher", rho=0.3, partition=partition, teacher_eps=1e-3)
    teacher = teacher_for(cfg)
    k = TeacherKernel(cfg, teacher, chunk=37)
    x0 = tokens(cfg, (400, 16))
    valid = torch.ones_like(x0, dtype=torch.bool)
    d, credit, info = k.sample(x0, valid, make_generator(1))
    part, wrong = info["part"], info["wrong"]
    assert ((d != x0) == wrong).all() and not (d == cfg.mask_id).any() and d.max() < cfg.out_width
    # corruption indicators: Bernoulli(rho), the same in both halves of the partition
    assert wrong.float().mean().item() == pytest.approx(0.3, abs=0.02)
    assert wrong[part].float().mean().item() == pytest.approx(wrong[~part].float().mean().item(), abs=0.04)
    assert part.float().mean().item() == pytest.approx(0.5, abs=0.03)
    # credit = sum_i [h(rho) + rho H(pi~_i)] with pi~ computed from the definition
    pt = dense_pi_tilde(cfg, teacher, x0, part)
    ent = -torch.xlogy(pt, pt).sum(-1)
    h = -(0.3 * math.log(0.3) + 0.7 * math.log(0.7))
    assert torch.allclose(credit, (h + 0.3 * ent).sum(1), rtol=1e-5)
    assert torch.allclose(info["entropy"], ent, rtol=1e-4, atol=1e-6)
    # ... which equals the brute-force entropy of K_i = (1 - rho) delta_x + rho pi~_i
    K = 0.3 * pt
    K.scatter_add_(-1, x0[..., None], torch.full(x0.shape + (1,), 0.7, dtype=torch.float64))
    assert torch.allclose(-torch.xlogy(K, K).sum(-1).sum(1), credit, rtol=1e-5)
    assert torch.allclose(K.sum(-1), torch.ones(x0.shape, dtype=torch.float64))
    # the wrong draws follow pi~ (one sequence, many draws)
    one = x0[:1].repeat(6000, 1)
    k1 = TeacherKernel(cfg_for(layout, source="teacher", rho=1.0, partition="hash", teacher_eps=1e-3), teacher)
    d1, _, i1 = k1.sample(one, torch.ones_like(one, dtype=torch.bool), make_generator(3))
    pt1 = dense_pi_tilde(cfg, teacher, x0[:1], i1["part"][:1])[0]
    for pos in (0, 7):
        emp = torch.bincount(d1[:, pos], minlength=cfg.out_width).double() / len(d1)
        assert torch.allclose(emp, pt1[pos], atol=0.03)
    # a position's prediction never depends on its own token
    y0 = x0.clone()
    y0[:, 4] = tokens(cfg, (400,), seed=9)
    fixed_part = hash_partition(x0)
    a = dict(((int(b_), int(l_)), p) for b, l, pp in k.wrong_distributions(x0, fixed_part, valid)
             for b_, l_, p in zip(b, l, pp) if l_ == 4 and b_ < 20)
    c = dict(((int(b_), int(l_)), p) for b, l, pp in k.wrong_distributions(y0, fixed_part, valid)
             for b_, l_, p in zip(b, l, pp) if l_ == 4 and b_ < 20)
    for key in a:
        xa, xc = int(x0[key]), int(y0[key])
        keep = [v for v in range(cfg.out_width) if v not in (xa, xc)]
        ra, rc = a[key][keep], c[key][keep]
        assert torch.allclose(ra / ra.sum(), rc / rc.sum(), atol=1e-5)


def test_teacher_kernel_rho0_padding_and_partition():
    cfg = cfg_for("bert", source="teacher", rho=0.0, pad_id=0)
    k = TeacherKernel(cfg, teacher_for(cfg))
    x0 = tokens(cfg, (50, 16)).clamp(min=1)
    x0[:, 10:] = 0
    valid = x0 != 0
    d, credit, _ = k.sample(x0, valid, make_generator(0))
    assert (d == x0).all() and (credit == 0).all()
    k = TeacherKernel(cfg_for("bert", source="teacher", rho=0.5, pad_id=0), teacher_for(cfg))
    d, credit, info = k.sample(x0, valid, make_generator(0))
    assert (d[~valid] == x0[~valid]).all() and (info["entropy"][~valid] == 0).all()
    assert credit.min() > 0
    # hash partition: a deterministic function of the row, balanced, content-dependent
    x = torch.randint(0, 50000, (500, 64), generator=make_generator(0))
    p = hash_partition(x)
    assert (hash_partition(x.clone()) == p).all()
    assert p.float().mean().item() == pytest.approx(0.5, abs=0.02)
    y = x.clone()
    y[:, 3] += 1
    assert (hash_partition(y) != p).float().mean().item() == pytest.approx(0.5, abs=0.03)
    with pytest.raises(ValueError):
        TeacherKernel(cfg_for("gpt2", source="teacher"), teacher_for(cfg_for("text8")))


# --------------------------------------------------------------------------
# network: step-0 equivalence and status visibility
# --------------------------------------------------------------------------
def state(cfg, B=6, L=16, seed=0, t=0.5):
    g = make_generator(seed)
    x0, d = tokens(cfg, (B, L), seed), tokens(cfg, (B, L), seed + 1)
    u = torch.rand((B, L), generator=g)
    stage = torch.where(u < alpha(t), FINAL, torch.where(u < alpha(t) + beta(t), DRAFT, MASK))
    return x0, d, stage, torch.where(stage == DRAFT, d, x0)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_step0_equivalence_visible(layout):
    """With the gate at zero the visible model is the source MDLM applied to
    the sequence with drafts masked: bit-identical outputs everywhere."""
    cfg = cfg_for(layout, "visible")
    model = TeacherDraft(cfg)
    randomize(model.backbone)
    model.eval()
    x0, d, stage, values = state(cfg)
    zeros = torch.zeros(len(x0))
    ref = model.backbone(torch.where(stage == FINAL, x0, cfg.mask_id), zeros)
    if cfg.mask_in_output:
        ref[..., cfg.mask_id] = -math.inf
    out = model.logits(values, stage, zeros)
    assert torch.equal(out, ref)
    # once the gate opens the draft values matter and the equivalence is gone
    with torch.no_grad():
        model.gate.fill_(0.5)
    assert not torch.allclose(model.logits(values, stage, zeros)[stage == MASK], ref[stage == MASK])
    # the copy logit only touches the draft's own value at draft positions
    with torch.no_grad():
        model.gate.zero_()
        model.copy_logit.fill_(2.0)
    out2 = model.logits(values, stage, zeros)
    diff = out2 - ref
    is_d = stage == DRAFT
    own = torch.zeros_like(diff, dtype=torch.bool).scatter_(-1, values[..., None], True) & is_d[..., None]
    assert torch.allclose(diff[own], torch.full_like(diff[own], 2.0))
    finite = torch.isfinite(ref)
    assert torch.equal(out2[~own & finite], ref[~own & finite])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_hidden_status_is_invisible(layout):
    cfg = cfg_for(layout, "hidden")
    model = TeacherDraft(cfg)
    randomize(model.backbone)
    model.eval()
    x0, d, stage, values = state(cfg)
    zeros = torch.zeros(len(x0))
    # the trunk sees a draft exactly as it would see that token marked final
    h_draft, _ = model.trunk(values, stage, zeros)
    h_final, _ = model.trunk(values, torch.where(stage == DRAFT, FINAL, stage), zeros)
    assert torch.equal(h_draft, h_final)
    # ... and it is the source MDLM function on those ids
    ref = model.backbone(torch.where(stage == MASK, cfg.mask_id, values), zeros)
    if cfg.mask_in_output:
        ref[..., cfg.mask_id] = -math.inf
    assert torch.equal(model.logits(values, stage, zeros), ref)
    # the visible arm does distinguish them once trained
    vis = TeacherDraft(cfg_for(layout, "visible"))
    randomize(vis)
    vis.eval()
    a, _ = vis.trunk(values, stage, zeros)
    b, _ = vis.trunk(values, torch.where(stage == DRAFT, FINAL, stage), zeros)
    assert not torch.allclose(a, b)


def test_mdlm_arm_matches_dsd_mdlm():
    """arm = mdlm computes the same loss as dsd.mdlm.MDLM with the same weights."""
    cfg = cfg_for("text8", "mdlm")
    model = TeacherDraft(cfg)
    randomize(model.backbone)
    ref = MDLM(MDLMConfig(backbone=cfg.backbone, num_classes=11, seq_len=16))
    ref.backbone.load_state_dict(model.backbone.state_dict())
    x0 = tokens(cfg, (64, 16))
    t = model.sample_t(64, make_generator(5))
    a = model.nll(x0, None, make_generator(7), t=t)
    b = ref.nll(x0, make_generator(7), t=t)
    assert torch.equal(a["stage"] == MASK, b["xt"] == ref.mask_id)
    assert torch.allclose(a["mask_term"], b["nll"], rtol=1e-5, atol=1e-6)
    assert (a["draft_term"] == 0).all()
    loss, terms = model.loss(x0, None, make_generator(7))
    assert loss.item() == pytest.approx(ref.loss(x0, make_generator(7)).item(), rel=1e-5)


# --------------------------------------------------------------------------
# objective, bound, sampler
# --------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ["visible", "hidden"])
@pytest.mark.parametrize("source", ["teacher", "uniform"])
def test_loss_bound_and_padding(arm, source):
    cfg = cfg_for("bert", arm, source, pad_id=0)
    model = randomize(TeacherDraft(cfg))
    kernel = build_kernel(cfg, teacher_for(cfg))
    x0 = tokens(cfg, (32, 16)).clamp(min=1)
    x0[:, 12:] = 0
    out = model.nll(x0, kernel.sample(x0, x0 != 0, make_generator(0))[0], make_generator(1))
    assert (out["mask_term"][:, 12:] == 0).all() and (out["draft_term"][:, 12:] == 0).all()
    assert ((out["mask_term"] > 0) <= (out["stage"] == MASK)).all()
    assert ((out["draft_term"] > 0) <= (out["stage"] == DRAFT)).all()
    loss, terms = model.loss(x0, kernel, make_generator(2))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.new_parameters())
    assert terms["bound_bits"].item() == pytest.approx(
        (terms["mask_term"] + terms["draft_term"] - terms["credit"]).item() / math.log(2), rel=1e-5)
    r = estimate_bound(model, kernel, x0.numpy(), batch_size=16, n_mc=3)
    assert r["tokens"] == 32 * 12 and r["sequences"] == 32
    assert r["nelbo_nats"] == pytest.approx(r["uncorrected_nats"] - r["credit_nats"])
    if source == "uniform":
        assert r["credit_nats"] == pytest.approx(kernel.credit_per_token)
    assert estimate_bound(model, kernel, x0.numpy(), 16, n_mc=3) == r  # deterministic given the seed
    with pytest.raises(ValueError):
        model.loss(x0, None)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("arm", ARMS := ["visible", "hidden", "mdlm"])
def test_sampler(layout, arm):
    cfg = cfg_for(layout, arm)
    model = randomize(TeacherDraft(cfg)).eval()
    for nfe, top_p in ((2, 1.0), (5, 1.0), (16, 0.9)):
        ids, calls, stats = sample(model, 8, 16, nfe, make_generator(0), top_p=top_p, chunk=7)
        assert calls == nfe and ids.shape == (8, 16)
        assert not (ids == cfg.mask_id).any() and ids.min() >= 0 and ids.max() < cfg.out_width
        assert stats["first_draft"].shape == ids.shape and not (stats["first_draft"] == cfg.mask_id).any()
        if arm == "mdlm":
            assert stats["reviewed"] == 0 and torch.equal(stats["first_draft"], ids)
        else:
            assert stats["reviewed"] == 8 * 16  # every token is reviewed exactly once
            assert stats["changed"] == int((stats["first_draft"] != ids).sum())
    ids2, _, _ = sample(model, 8, 16, 16, make_generator(0), top_p=0.9, chunk=1000)
    assert torch.equal(ids, ids2)  # chunking does not change the draws
    with pytest.raises(ValueError):
        sample(model, 2, 16, 0 if arm == "mdlm" else 1)


def test_review_copies_with_large_copy_logit():
    cfg = cfg_for("gpt2", "visible")
    model = randomize(TeacherDraft(cfg)).eval()
    with torch.no_grad():
        model.copy_logit.fill_(1e4)
    ids, _, stats = sample(model, 16, 16, 8, make_generator(0))
    assert stats["changed"] == 0 and torch.equal(stats["first_draft"], ids)
    kernel = UniformKernel(cfg)
    x0 = tokens(cfg, (64, 16)).numpy()
    for drafts in ("kernel", "self"):
        r = correction_diagnostics(model, x0, kernel, drafts=drafts, batch_size=32)
        c = r["counts"]
        assert c["w2c"] == 0 and c["c2w"] == 0 and c["w2w"] == c["wrong"] and r["net_repair"] == 0
        assert r["wrong_final"] == pytest.approx(r["wrong_draft"])
    assert correction_diagnostics(model, x0, kernel, batch_size=32)["wrong_draft"] == pytest.approx(0.3, abs=0.03)


@pytest.mark.parametrize("arm", ["visible", "hidden"])
def test_correction_diagnostics(arm):
    cfg = cfg_for("bert", arm, "teacher")
    model = randomize(TeacherDraft(cfg)).eval()
    kernel = build_kernel(cfg, teacher_for(cfg))
    x0 = tokens(cfg, (48, 16)).numpy()
    for kw in (dict(drafts="kernel"), dict(drafts="self"), dict(drafts="self", decide="argmax"),
               dict(drafts="kernel", final_error_rate=0.4, final_error_source="kernel"),
               dict(drafts="self", final_error_rate=0.4)):
        r = correction_diagnostics(model, x0, kernel, batch_size=24, **kw)
        c = r["counts"]
        assert c["w2c"] + c["w2w"] == c["wrong"] and c["c2w"] + c["c2c"] == c["reviewed"] - c["wrong"]
        assert c["reviewed"] == sum(v["counts"]["reviewed"] for v in r["per_time"].values()) > 0
        assert r["net_repair"] == pytest.approx((c["w2c"] - c["c2w"]) / c["reviewed"])
        if kw.get("final_error_rate"):
            assert r["final_error_observed"] == pytest.approx(0.4, abs=0.06)
        else:
            assert r["final_error_observed"] == 0
        assert correction_diagnostics(model, x0, kernel, batch_size=24, **kw) == r
    with pytest.raises(ValueError):
        correction_diagnostics(TeacherDraft(cfg_for("bert", "mdlm")), x0, None)


# --------------------------------------------------------------------------
# reading source checkpoints
# --------------------------------------------------------------------------
def test_read_backbone_formats(tmp_path):
    from safetensors.torch import save_file

    cfg = cfg_for("bert", "visible")
    src = randomize(DiT(cfg.backbone))
    sd = src.state_dict()
    ema_sd = {k: v + 1.0 for k, v in sd.items()}
    flat = tmp_path / "flat.safetensors"
    save_file({k: v for k, v in sd.items() if not k.endswith("inv_freq")}, str(flat))  # some exports omit it
    pref = tmp_path / "prefixed.safetensors"
    save_file({f"backbone.{k}": v for k, v in sd.items()}, str(pref))
    plain = tmp_path / "plain.pt"
    torch.save(sd, plain)
    lightning = tmp_path / "lightning.ckpt"
    names = [n for n, _ in src.named_parameters()]
    torch.save({"state_dict": {**{f"backbone.{k}": v for k, v in sd.items()}, "noise.x": torch.zeros(1)},
                "ema": {"shadow_params": [ema_sd[n] for n in names]}}, lightning)
    ours = tmp_path / "ours.pt"
    torch.save({"model_cfg": {}, "model": {**{f"backbone.{k}": v for k, v in sd.items()}, "gate": torch.zeros(3)},
                "ema": {"shadow": {f"backbone.{n}": ema_sd[n] for n in names}, "decay": 0.9}}, ours)

    for path, ema in ((flat, False), (pref, False), (plain, False), (lightning, True), (ours, True)):
        want = ema_sd if ema else sd
        got = read_backbone_state(str(path))
        assert all(torch.equal(got[n], want[n]) for n in names), path.name
        raw = read_backbone_state({"path": str(path), "use_ema": False})
        assert all(torch.equal(raw[n], sd[n]) for n in names), path.name
        model = build_model(cfg, str(path))
        assert all(torch.equal(dict(model.backbone.named_parameters())[n], want[n]) for n in names)
        frozen = load_frozen_backbone({"path": str(path), "n_heads": 2})
        assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
        assert infer_backbone_config(got, n_heads=2) == DiTConfig(**{**BB, "vocab_size": 12})
        x = tokens(cfg, (2, 16))
        assert torch.equal(frozen(x, torch.zeros(2)), model.backbone.eval()(x, torch.zeros(2)))
    with pytest.raises(RuntimeError):  # wrong layout
        build_model(cfg_for("text8"), str(flat))


# --------------------------------------------------------------------------
# implementation against exact enumeration (enumeration/ct_enum.py)
# --------------------------------------------------------------------------
def _tabular(model, teacher, cfg, space):
    """Tabular heads of a network and a tabular teacher, for the enumeration code."""
    V, L = space.V, space.L
    values = torch.tensor([[0 if s == space.M else s % V for s in z] for z in space.states])
    stage = torch.tensor([[FINAL if s < V else (DRAFT if s < 2 * V else MASK) for s in z] for z in space.states])
    with torch.no_grad():
        probs = torch.softmax(model.logits(values, stage, torch.zeros(len(values))).double(), -1)[..., :V].numpy()

    def teach(i, x, masked):
        ids = torch.tensor([[cfg.mask_id if (masked >> j) & 1 else x[j] for j in range(L)]])
        with torch.no_grad():
            logits = teacher(ids, torch.zeros(1)).double()[0, i]
        logits[cfg.mask_id] = -math.inf
        return torch.softmax(logits, -1)[:V].numpy()

    return probs, teach


@pytest.mark.parametrize("arm", ["visible", "hidden"])
def test_monte_carlo_bound_and_sampler_match_enumeration(arm):
    """Tiny networks (3 tokens, L = 2) turned into tables: the Monte-Carlo
    estimates of the code agree with the exact loss terms and credit, the
    exact bounds are ordered, and the sampler's law converges to the exact
    law of the continuous-time model."""
    sys.path.insert(0, str(REPO / "enumeration"))
    import ct_enum as CT
    import dsd_enum as E

    V, L, rho, eps = 3, 2, 0.3, 1e-3
    cfg = TeacherDraftConfig.from_dict({"backbone": {**BB, "vocab_size": V + 1}, "mask_id": V, "arm": arm,
                                        "draft_source": "teacher", "rho": rho, "teacher_eps": eps,
                                        "partition": "random", "seq_len": L})
    model = randomize(TeacherDraft(cfg), seed=3, scale=0.12).eval()
    teacher = randomize(DiT(cfg.backbone), seed=4, scale=0.12).eval()
    space = E.Space(V, L)
    probs, teach = _tabular(model, teacher, cfg, space)
    ct_model = CT.CTModel(probs, probs)  # one shared head: proposal at masks, review at drafts
    dm = E.DraftModel(V, L, rho, "complementary", teach, eps=eps)
    p_data = {x: 1 / len(space.xs) for x in space.xs}
    bounds = CT.Bounds(space, dm, ct_model, p_data)
    kernel = TeacherKernel(cfg, teacher)

    n = 30000
    for x in [(0, 1), (2, 2), (1, 0)]:
        assert bounds.nll[x] <= bounds.B_marg[x] + 1e-9 <= bounds.B[x] + 2e-9 <= bounds.EL[x] + 3e-9
        r = nelbo_terms(model, kernel, torch.tensor([x]).repeat(n, 1), seed=11)
        unc = (r["mask"] + r["draft"]).numpy()
        se = unc.std() / math.sqrt(n)
        assert abs(unc.mean() - bounds.EL[x]) < 5 * se, (x, unc.mean(), bounds.EL[x], se)
        cr = r["credit"].numpy()
        assert abs(cr.mean() - bounds.H_d_A[x]) < 5 * cr.std() / math.sqrt(n) + 1e-6
        # hashed partition: the credit is exactly H(d | x, A(x)) for the one partition used
        hk = TeacherKernel(TeacherDraftConfig.from_dict({**{k: getattr(cfg, k) for k in (
            "mask_id", "arm", "draft_source", "rho", "teacher_eps", "seq_len")}, "backbone": cfg.backbone,
            "partition": "hash"}), teacher)
        xt = torch.tensor([x])
        A = sum(int(b) << i for i, b in enumerate(hash_partition(xt)[0]))
        _, credit, _ = hk.sample(xt, torch.ones_like(xt, dtype=torch.bool), make_generator(0))
        assert credit.item() == pytest.approx(dm.closed_form_entropy(x, A), rel=1e-5)

    exact = np.array([bounds.p_theta[x] for x in space.xs])
    assert exact.sum() == pytest.approx(1.0)
    tv = {}
    for nfe in (2, 8, 64):
        ids, _, _ = sample(model, 40000, L, nfe, make_generator(nfe))
        emp = np.bincount((ids[:, 0] * V + ids[:, 1]).numpy(), minlength=V * V) / len(ids)
        tv[nfe] = 0.5 * np.abs(emp - exact).sum()
    assert tv[64] < 0.02, tv  # sampling noise alone is about 0.01
    assert tv[64] <= tv[2] + 0.01, tv




# --------------------------------------------------------------------------
# training loop, configs, CLI
# --------------------------------------------------------------------------
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
OWT = ["td_owt_teacher_visible", "td_owt_teacher_hidden", "td_owt_uniform_visible", "td_owt_mdlm_control"]


def test_shipped_owt_configs(monkeypatch):
    import yaml

    from dsd import data_sources
    from dsd.train_teacher_draft import TeacherDraftTrainConfig

    raw = {n: yaml.safe_load((CONFIGS / f"{n}.yaml").read_text()) for n in OWT}
    arms = {n: (r["model"].pop("arm"), r["model"].pop("draft_source"), r.pop("out_dir")) for n, r in raw.items()}
    assert all(r == raw[OWT[0]] for r in raw.values())  # identical apart from arm, draft source, out_dir
    assert [arms[n][:2] for n in OWT] == [("visible", "teacher"), ("hidden", "teacher"),
                                          ("visible", "uniform"), ("mdlm", "teacher")]
    assert len({a[2] for a in arms.values()}) == 4
    if "owt" not in data_sources.SOURCES:  # the OpenWebText source is added by the data stream
        monkeypatch.setitem(data_sources.SOURCES, "owt", object)
    sizes = {}
    for n in OWT:
        cfg = TeacherDraftTrainConfig.from_yaml(CONFIGS / f"{n}.yaml")
        m = cfg.model
        assert (m.mask_id, m.out_width, m.num_tokens, m.seq_len, m.pad_id) == (50257, 50258, 50257, 1024, None)
        assert not cfg.select_best and not cfg.smoke and cfg.init_from["path"]
        with torch.device("meta"):
            sizes[n] = TeacherDraft(m).num_params()
    base = sizes["td_owt_mdlm_control"]
    assert base > 160_000_000
    assert sizes["td_owt_teacher_visible"] == sizes["td_owt_uniform_visible"] == base + 2 * 768 + 1
    assert sizes["td_owt_teacher_hidden"] == base + 1
    assert TeacherDraftTrainConfig.from_yaml(CONFIGS / "td_smoke.yaml").smoke


def _synthetic_lm1b(tmp_path, V=13, L=16):
    rng = np.random.default_rng(0)
    data = tmp_path / "data"
    data.mkdir()
    for split, n in (("train", 400), ("test", 64)):
        arr = np.zeros((n, L), dtype=np.uint16)
        for i in range(n):
            k = rng.integers(4, L)
            arr[i, :k] = 1 + (np.arange(k) + rng.integers(0, 3)) % (V - 1)  # learnable pattern
        np.save(data / f"{split}.npy", arr)
    return data


def _train_cfg(data, out, arm, source="teacher", **kw):
    from dsd.train_teacher_draft import TeacherDraftTrainConfig

    return TeacherDraftTrainConfig.from_dict({
        "model": {"arm": arm, "draft_source": source, "rho": 0.3, "mask_id": 13, "seq_len": 16, "pad_id": 0,
                  "backbone": {**BB, "vocab_size": 14}},
        "dataset": "lm1b", "select_best": False, "data_dir": str(data), "out_dir": str(out), "device": "cpu",
        "amp": False, "batch_size": 16, "max_steps": 60, "lr": 3e-3, "warmup_steps": 5, "ema_decay": 0.9,
        "log_every": 20, "eval_every": 30, "val_blocks": 32, "eval_batch_size": 32, "smoke": True, **kw})


def test_train_from_checkpoint_end_to_end(tmp_path, capsys):
    """MDLM from scratch -> draft-state arms fine-tuned from it (it is also the
    teacher) -> checkpoint -> bound, samples, diagnostics; resume; CLI."""
    from dsd.train_teacher_draft import main, teacher_spec, train

    data = _synthetic_lm1b(tmp_path)
    src = tmp_path / "mdlm"
    rep0 = train(_train_cfg(data, src, "mdlm", max_steps=150))
    assert rep0["arm"] == "mdlm" and rep0["rho"] is None and (src / "final.pt").exists()
    h0 = [h["val_nelbo_bpc"] for h in rep0["history"]]
    assert h0[-1] < h0[0]

    # step 0: the fine-tuned model starts as the source MDLM (EMA weights), bit for bit
    init = {"path": str(src / "final.pt")}
    cfg = _train_cfg(data, tmp_path / "vis", "visible", init_from=init, grad_accum=2)
    assert teacher_spec(cfg)["path"] == init["path"]
    model = build_model(cfg.model, init).eval()
    source, _ = load_teacher_draft(src / "final.pt")
    test = np.load(data / "test.npy").astype(np.int64)
    x0 = torch.from_numpy(test[:8])
    d = tokens(cfg.model, x0.shape, seed=3)
    stage = model.q_stage(x0.shape, torch.full((8,), 0.5), make_generator(0))
    zeros = torch.zeros(8)
    assert torch.equal(model.logits(torch.where(stage == DRAFT, d, x0), stage, zeros),
                       source.logits(x0, torch.where(stage == FINAL, FINAL, MASK), zeros))
    kernel = build_kernel(cfg.model, teacher_spec(cfg))
    b0 = estimate_bound(model, kernel, test, 32, n_mc=4)
    m0 = estimate_bound(source, None, test, 32, n_mc=4)
    assert b0["mask_term_nats"] > 0 and b0["draft_term_nats"] > 0 and b0["credit_nats"] > 0
    assert m0["draft_term_nats"] == 0 and m0["credit_nats"] == 0

    rep = train(cfg)
    assert rep["arm"] == "visible" and rep["draft_source"] == "teacher" and rep["effective_batch"] == 32
    assert rep["selection"] == "final_step" and rep["selected_step"] == 60
    assert rep["test_extra"]["credit_nats"] > 0 and rep["test_extra"]["ppl"] > 1
    assert rep["test_nelbo_bpc"] < b0["nelbo_bits"]  # the bound improves over the step-0 model
    out = capsys.readouterr().out
    assert "mask_term" in out and "draft_term" in out and "credit" in out and "wrong_frac" in out
    tuned, meta = load_teacher_draft(tmp_path / "vis" / "final.pt")
    assert meta["step"] == 60 and meta["train_cfg"]["init_from"] == init
    assert tuned.gate.abs().max() > 0  # the gate opened
    ids, calls, stats = sample(tuned, 8, 16, 6, make_generator(0))
    assert calls == 6 and ids.max() < 13
    for drafts in ("kernel", "self"):
        r = correction_diagnostics(tuned, test, kernel, drafts=drafts, final_error_rate=0.2, batch_size=32)
        assert r["counts"]["reviewed"] > 0

    # stop and resume reproduces the uninterrupted run (CPU), with the teacher and accumulation
    cfg2 = _train_cfg(data, tmp_path / "vis2", "visible", init_from=init, grad_accum=2)
    assert train(cfg2, stop_at=30) is None
    rep2 = train(cfg2, resume=True)
    assert rep2["test_nelbo_bpc"] == rep["test_nelbo_bpc"]
    a = torch.load(tmp_path / "vis" / "final.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "vis2" / "final.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)

    # the other arms run through the same loop; an explicit teacher path works
    for arm, source_ in (("hidden", "teacher"), ("visible", "uniform"), ("mdlm", "teacher")):
        c = _train_cfg(data, tmp_path / f"{arm}_{source_}", arm, source_, init_from=init,
                       teacher=init["path"], max_steps=20, eval_every=10)
        assert train(c)["arm"] == arm

    # CLI with the checkpoint given on the command line
    import yaml

    raw = yaml.safe_load((CONFIGS / "td_smoke.yaml").read_text())
    raw["model"].update(mask_id=13, backbone={**BB, "vocab_size": 14}, seq_len=16, draft_source="teacher")
    raw.update(data_dir=str(data), out_dir=str(tmp_path / "cli"), max_steps=10, eval_every=5, val_blocks=16,
               train_examples=None, final_eval_blocks=0)
    (tmp_path / "cli.yaml").write_text(yaml.safe_dump(raw))
    rep3 = main(["--config", str(tmp_path / "cli.yaml"), "--init-from", init["path"]])
    assert rep3["draft_source"] == "teacher" and rep3["train_cfg"]["init_from"] == init["path"]
    with pytest.raises(ValueError):  # a teacher kernel needs a checkpoint
        train(_train_cfg(data, tmp_path / "none", "visible"))


def test_grad_accum_and_param_groups(tmp_path):
    from dsd.train_mdlm import TrainConfig
    from dsd.train_teacher_draft import train

    data = _synthetic_lm1b(tmp_path)
    r = train(_train_cfg(data, tmp_path / "a", "visible", "uniform", batch_size=8, grad_accum=2, max_steps=4,
                         eval_every=2, lr=1e-3))
    assert r["effective_batch"] == 16 and r["selected_step"] == 4
    ck = torch.load(tmp_path / "a" / "last.pt", weights_only=False)
    groups = ck["optimizer"]["param_groups"]
    assert [g["lr_mult"] for g in groups] == [1.0, 10.0]
    assert groups[1]["lr"] == pytest.approx(10 * groups[0]["lr"])
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"grad_accum": 0})
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"dataset": "nope"})


# --------------------------------------------------------------------------
# per-sequence wrong-draft rate (rho_dist = uniform_hash)
# --------------------------------------------------------------------------
def test_hash_rho_is_a_uniform_function_of_the_sequence():
    from dsd.teacher_draft import hash_rho

    cfg = cfg_for()
    x0 = tokens(cfg, (20000, 16))
    r = hash_rho(x0)
    assert r.dtype == torch.float64 and r.shape == (20000,)
    assert (r >= 0).all() and (r < 1).all()
    assert torch.equal(r, hash_rho(x0.clone()))  # deterministic
    assert torch.equal(r[:7], hash_rho(x0[:7]))  # a function of the row alone
    # uniform on [0, 1): moments and deciles
    assert r.mean().item() == pytest.approx(0.5, abs=0.01)
    assert r.var().item() == pytest.approx(1 / 12, abs=0.004)
    hist = torch.histc(r.float(), bins=10, min=0, max=1) / len(r)
    assert torch.allclose(hist, torch.full_like(hist, 0.1), atol=0.012)
    # one changed token changes the rate; unrelated to the partition hash
    y = x0.clone()
    y[:, 3] = (y[:, 3] + 1) % 5
    assert (hash_rho(y) != r).float().mean() > 0.99
    part_frac = hash_partition(x0).float().mean(1)
    assert abs(np.corrcoef(r.numpy(), part_frac.numpy())[0, 1]) < 0.03


@pytest.mark.parametrize("layout", LAYOUTS)
def test_uniform_kernel_per_sequence_rho(layout):
    from dsd.teacher_draft import hash_rho

    cfg = cfg_for(layout, rho_dist="uniform_hash")
    k = UniformKernel(cfg)
    x0 = tokens(cfg, (64, 16)).repeat_interleave(400, 0)  # 400 draws for each of 64 sequences
    valid = torch.ones_like(x0, dtype=torch.bool)
    d, credit, info = k.sample(x0, valid, make_generator(1))
    rho = hash_rho(x0)
    assert torch.equal(info["rho"], rho) and ((d != x0) == info["wrong"]).all()
    emp = (d != x0).double().view(64, -1).mean(1)  # 6,400 Bernoulli draws per sequence
    assert torch.allclose(emp, rho.view(64, 400)[:, 0], atol=0.03)
    n = cfg.num_tokens
    for b in range(0, len(x0), 400):
        r = rho[b].item()
        K = np.array([1 - r] + [r / (n - 1)] * (n - 1))
        K = K[K > 0]
        assert credit[b].item() == pytest.approx(16 * float(-(K * np.log(K)).sum()), rel=1e-12, abs=1e-12)


def test_teacher_kernel_per_sequence_rho():
    from dsd.teacher_draft import hash_rho

    cfg = cfg_for("gpt2", source="teacher", rho_dist="uniform_hash", teacher_eps=1e-3)
    teacher = teacher_for(cfg)
    k = TeacherKernel(cfg, teacher, chunk=37)
    base = tokens(cfg, (40, 16))
    x0 = base.repeat_interleave(300, 0)
    valid = torch.ones_like(x0, dtype=torch.bool)
    d, credit, info = k.sample(x0, valid, make_generator(1))
    rho, part = hash_rho(x0), info["part"]
    assert torch.equal(info["rho"], rho) and ((d != x0) == info["wrong"]).all()
    assert not (d == cfg.mask_id).any()
    emp = (d != x0).double().view(40, -1).mean(1)
    assert torch.allclose(emp, hash_rho(base), atol=0.035)
    # credit = sum_i [h(rho(x)) + rho(x) H(pi~_i)], the brute-force entropy of K(. | x)
    pt = dense_pi_tilde(cfg, teacher, base, hash_partition(base))
    for j in range(40):
        r = hash_rho(base)[j].item()
        K = r * pt[j]
        K.scatter_add_(-1, base[j][:, None], torch.full((16, 1), 1 - r, dtype=torch.float64))
        H = -torch.xlogy(K, K).sum().item()
        assert credit[j * 300].item() == pytest.approx(H, rel=2e-5)
        assert torch.equal(part[j * 300], hash_partition(base)[j])
    # empirical law of the drafts at one position matches K for a few sequences
    for j in (0, 1):
        r = hash_rho(base)[j].item()
        K = r * pt[j, 5]
        K[base[j, 5]] += 1 - r
        many = base[j:j + 1].repeat(20000, 1)
        dd, _, _ = k.sample(many, torch.ones_like(many, dtype=torch.bool), make_generator(7 + j))
        freq = torch.bincount(dd[:, 5], minlength=cfg.out_width).double() / len(dd)
        assert torch.allclose(freq, K, atol=0.015)


@pytest.mark.parametrize("source", ["teacher", "uniform"])
def test_fixed_rho_is_unchanged_by_the_new_option(source):
    """rho_dist defaults to fixed, and that path draws exactly what it drew before."""
    cfg = cfg_for("gpt2", source=source, rho=0.3, teacher_eps=1e-3)
    assert cfg.rho_dist == "fixed"
    k = TeacherKernel(cfg, teacher_for(cfg)) if source == "teacher" else UniformKernel(cfg)
    x0 = tokens(cfg, (50, 16))
    valid = torch.ones_like(x0, dtype=torch.bool)
    d, credit, info = k.sample(x0, valid, make_generator(3))
    # the pre-existing recipe, written out
    g = make_generator(3)
    if source == "teacher":
        part = hash_partition(x0)
        wrong = (torch.rand(x0.shape, generator=g) < 0.3) & valid
        ref = x0.clone()
        ent = torch.zeros(x0.shape, dtype=torch.float64)
        for b, l, p in k.wrong_distributions(x0, part, valid):
            ent[b, l] = -torch.xlogy(p, p).double().sum(-1)
            w = wrong[b, l]
            if w.any():
                ref[b[w], l[w]] = torch.multinomial(p[w], 1, generator=g)[:, 0]
        ref_credit = (binary_entropy(0.3) + 0.3 * ent).sum(1)
    else:
        wrong = (torch.rand(x0.shape, generator=g) < 0.3) & valid
        ref = torch.where(wrong, k.wrong_tokens(x0, g), x0)
        ref_credit = valid.double().sum(1) * k.credit_per_token
    assert torch.equal(d, ref) and torch.equal(credit, ref_credit) and "rho" not in info
    with pytest.raises(ValueError):
        cfg_for(rho_dist="nope")


def test_per_sequence_rho_trains_and_bounds():
    """Loss and bound run end to end with a per-sequence rate; the credit used is the kernel's."""
    cfg = cfg_for("gpt2", source="teacher", rho_dist="uniform_hash", teacher_eps=1e-3)
    model = randomize(TeacherDraft(cfg), seed=1, scale=0.1)
    kernel = TeacherKernel(cfg, teacher_for(cfg))
    x0 = tokens(cfg, (32, 16))
    loss, stats = model.loss(x0, kernel, make_generator(0))
    assert torch.isfinite(loss) and 0.0 <= float(stats["wrong_frac"]) <= 1.0
    loss.backward()
    r = nelbo_terms(model, kernel, x0, seed=5)
    _, credit, _ = kernel.sample(x0, torch.ones_like(x0, dtype=torch.bool), make_generator(9))
    assert torch.allclose(r["credit"].double(), credit.cpu(), rtol=1e-5)  # per-sequence sums; credit is deterministic


R2 = {"td_owt_r2_teacher_visible_rho_mixed": {"rho_dist": "uniform_hash"},
      "td_owt_r2_teacher_visible_rho050": {"rho": 0.5, "rho_dist": "fixed"},
      "td_owt_r2_teacher_visible_rho075": {"rho": 0.75, "rho_dist": "fixed"}}


def test_round2_configs_differ_from_round1_only_in_rho(monkeypatch):
    import yaml

    from dsd import data_sources
    from dsd.train_teacher_draft import TeacherDraftTrainConfig

    ref = yaml.safe_load((CONFIGS / "td_owt_teacher_visible.yaml").read_text())
    ref.pop("out_dir")
    if "owt" not in data_sources.SOURCES:
        monkeypatch.setitem(data_sources.SOURCES, "owt", object)
    outs = set()
    for name, want in R2.items():
        raw = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
        outs.add(raw.pop("out_dir"))
        got = {k: raw["model"].pop(k) for k in ("rho", "rho_dist")}
        base = {k: v for k, v in ref.items()}
        base["model"] = {k: v for k, v in ref["model"].items() if k != "rho"}
        assert raw == base, name
        assert got["rho_dist"] == want["rho_dist"] and got["rho"] == want.get("rho", ref["model"]["rho"])
        cfg = TeacherDraftTrainConfig.from_yaml(CONFIGS / f"{name}.yaml")
        assert (cfg.model.arm, cfg.model.draft_source, cfg.model.rho_dist) == ("visible", "teacher", want["rho_dist"])
    assert outs == {f"checkpoints/{n}" for n in R2}


def test_round2_hidden_config_differs_from_visible_only_in_arm():
    import yaml

    vis = yaml.safe_load((CONFIGS / "td_owt_r2_teacher_visible_rho050.yaml").read_text())
    hid = yaml.safe_load((CONFIGS / "td_owt_r2_teacher_hidden_rho050.yaml").read_text())
    assert hid.pop("out_dir") == "checkpoints/td_owt_r2_teacher_hidden_rho050" and vis.pop("out_dir")
    assert (vis["model"].pop("arm"), hid["model"].pop("arm")) == ("visible", "hidden")
    assert vis == hid


# --------------------------------------------------------------------------
# copy process (process = copy; branch copy-draft-noise)
# --------------------------------------------------------------------------
R3 = {"td_owt_r3_copy_g025": 0.25, "td_owt_r3_copy_g05": 0.5, "td_owt_r3_copy_g2": 2.0}


def _copy_inputs(V, n, seed, dtype=torch.float64):
    g = make_generator(seed)
    lg = 3 * torch.randn(n, V, generator=g, dtype=torch.float64)
    x = torch.randint(0, V, (n,), generator=g)
    shown = torch.where(torch.rand(n, generator=g) < 0.5, x, torch.randint(0, V, (n,), generator=g))
    is_mask = torch.rand(n, generator=g) < 0.5
    t = torch.cat([torch.tensor([1e-3, 5e-3, 0.999, 0.5], dtype=torch.float64),
                   torch.rand(n - 4, generator=g, dtype=torch.float64) * 0.998 + 1e-3])
    return lg.to(dtype), x, shown, is_mask, t


@pytest.mark.parametrize("V", [3, 27, 500])
@pytest.mark.parametrize("g", [0.0, 0.25, 2.0])
def test_copy_rows_loss_matches_the_reference_closed_form(V, g):
    """``copy_rows_loss`` against ``dsd.draft_state.copy_token_loss`` (the closed
    form that enumeration/copy_checks.py verifies) on the same inputs."""
    from dsd.draft_state import copy_token_loss

    lg, x, shown, is_mask, t = _copy_inputs(V, 300, seed=V)
    ref = copy_token_loss(torch.log_softmax(lg, -1), x, shown, is_mask, t, g)
    got = copy_rows_loss(lg, x, shown, is_mask, t, g, V)
    assert got.dtype == torch.float64 and torch.allclose(got, ref, rtol=1e-9, atol=1e-9)
    # float32 logits (as in training): the (n, V) sums are float32, the rest float64
    got32 = copy_rows_loss(lg.float(), x, shown, is_mask, t, g, V)
    assert torch.allclose(got32, ref, rtol=2e-5, atol=2e-4)
    # a column at -inf (the mask logit of the GPT-2 / BERT layouts) is not a token
    mid = V // 2
    lgm = torch.cat([lg[:, :mid], torch.full((len(lg), 1), -math.inf, dtype=lg.dtype), lg[:, mid:]], 1)
    gotm = copy_rows_loss(lgm, x + (x >= mid).long(), shown + (shown >= mid).long(), is_mask, t, g, V)
    assert torch.allclose(gotm, ref, rtol=1e-9, atol=1e-9)
    if g == 0:  # a draft always shows x: the mask term is twice MDLM's, the draft term confirms the copy
        lp = torch.log_softmax(lg, -1)
        lpx = lp.gather(1, x[:, None])[:, 0]
        assert torch.allclose(got[is_mask], (-2 / t * lpx)[is_mask])
        hit = ~is_mask & (shown == x)
        assert torch.allclose(got[hit], ((lpx.exp() - 1 - lpx) / t)[hit])
        assert (got[hit] >= 0).all()


def test_copy_rows_loss_chunked_values_and_gradients():
    V, g = 40, 0.5
    lg, x, shown, is_mask, t = _copy_inputs(V, 200, seed=1, dtype=torch.float32)
    w = torch.rand(200, generator=make_generator(2), dtype=torch.float64)
    a = lg.clone().requires_grad_(True)
    plain = copy_rows_loss(a, x, shown, is_mask, t, g, V)
    (plain * w).sum().backward()
    b = lg.clone().requires_grad_(True)
    chunked = copy_rows_loss_chunked(b * 1.0, x, shown, is_mask, t, g, V, chunk=33)
    (chunked * w).sum().backward()
    assert torch.allclose(chunked, plain, rtol=1e-6, atol=1e-6)
    assert torch.allclose(b.grad, a.grad, rtol=1e-4, atol=1e-4 * float(a.grad.abs().max()))
    with torch.no_grad():
        assert torch.allclose(copy_rows_loss_chunked(lg, x, shown, is_mask, t, g, V, chunk=33), plain.detach(),
                              rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_copy_process_forward_draws_and_loss(layout):
    with pytest.raises(ValueError):
        cfg_for(layout, "hidden", process="copy")
    with pytest.raises(ValueError):
        cfg_for(layout, "visible", renoise_g=0.5)  # needs process = copy
    g = 1.5
    cfg = cfg_for(layout, "visible", process="copy", renoise_g=g)
    assert build_kernel(cfg) is None
    model = randomize(TeacherDraft(cfg)).eval()
    V = cfg.num_tokens
    x0 = tokens(cfg, (4000, 16))
    t = torch.full((4000,), 0.6)
    shown, renoised = model.q_copy_drafts(x0, t, make_generator(0))
    assert (shown != cfg.mask_id).all() and int(shown.max()) < cfg.out_width
    c = (1 - math.exp(-g * 0.6)) / (g * 0.6)
    assert renoised.float().mean().item() == pytest.approx(1 - c, abs=0.01)
    assert (shown == x0).float().mean().item() == pytest.approx(c + (1 - c) / V, abs=0.01)
    assert (shown[~renoised] == x0[~renoised]).all()
    # g = 0: every draft shows the true token
    m0 = TeacherDraft(cfg_for(layout, "visible", process="copy"))
    s0, r0 = m0.q_copy_drafts(x0, t, make_generator(0))
    assert (s0 == x0).all() and not r0.any()
    # the network is the visible arm's; the loss is finite, deterministic, zero at pads and finals
    x = tokens(cfg, (8, 16), seed=1)
    out = model.nll(x, None, make_generator(3))
    again = model.nll(x, None, make_generator(3))
    assert torch.equal(out["mask_term"], again["mask_term"]) and torch.equal(out["draft_term"], again["draft_term"])
    assert torch.isfinite(out["mask_term"]).all() and torch.isfinite(out["draft_term"]).all()
    assert (out["mask_term"][out["stage"] != MASK] == 0).all() and (out["draft_term"][out["stage"] != DRAFT] == 0).all()
    assert (out["draft_term"] >= -1e-4).all() and (out["mask_term"] >= -1e-4).all()
    kernel_model = TeacherDraft(cfg_for(layout, "visible"))
    kernel_model.load_state_dict(model.state_dict())
    st, zeros = out["stage"], torch.zeros(8)
    assert torch.equal(model.logits(out["shown"], st, zeros), kernel_model.eval().logits(out["shown"], st, zeros))
    loss, info = model.loss(x, None, make_generator(3))
    assert float(info["credit"]) == 0 and float(info["bound_bits"]) == pytest.approx(float(loss.detach()) / math.log(2))
    assert 0 <= float(info["wrong_frac"]) <= 1
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    loss, _ = model.loss(x, None, make_generator(3))
    loss.backward()
    assert model.copy_logit.grad is not None and torch.isfinite(model.gate.grad).all()


@pytest.mark.parametrize("g", [0.0, 0.7])
def test_copy_monte_carlo_bound_and_sampler_match_enumeration(g):
    """A tiny network (3 tokens, L = 2) turned into a table: the Monte-Carlo
    bound of the code agrees with the exact ELBO of enumeration/copy_enum.py,
    the ELBO is above the exact -log likelihood of the reverse chain, and the
    protocol sampler's law converges to that chain's law."""
    sys.path.insert(0, str(REPO / "enumeration"))
    import copy_enum as C

    from dsd.draft_samplers import DraftSpec, sample_draft

    V, L = 3, 2
    cfg = TeacherDraftConfig.from_dict({"backbone": {**BB, "vocab_size": V + 1}, "mask_id": V, "arm": "visible",
                                        "process": "copy", "renoise_g": g, "seq_len": L})
    model = randomize(TeacherDraft(cfg), seed=3, scale=0.12).eval()
    sp = C.Seq(V, L)
    values = torch.tensor([[0 if s == 2 * V else s % V for s in z] for z in sp.zs])
    stage = torch.tensor([[FINAL if s < V else (DRAFT if s < 2 * V else MASK) for s in z] for z in sp.zs])
    with torch.no_grad():
        heads = torch.softmax(model.logits(values, stage, torch.zeros(len(values))).double(), -1)[..., :V].numpy()
    heads_fn = lambda t: heads  # noqa: E731  (the backbone is not conditioned on time)
    px = C.model_likelihood(sp, heads_fn, g, n_steps=600)
    assert px.sum() == pytest.approx(1.0, abs=2e-3)
    n = 30000
    for x in [(0, 1), (2, 2)]:
        exact = C.nelbo(sp, x, heads_fn, g)
        assert exact >= -math.log(px[sp.xs.index(x)]) - 1e-3
        r = nelbo_terms(model, None, torch.tensor([x]).repeat(n, 1), seed=11)
        est = (r["mask"] + r["draft"]).numpy()
        assert float(r["credit"].abs().max()) == 0
        se = est.std() / math.sqrt(n)
        assert abs(est.mean() - exact) < 5 * se, (x, est.mean(), exact, se)
    tv = {}
    for steps in (4, 64):
        ids, _ = sample_draft(model, DraftSpec(steps=steps, nucleus_p=1.0, precision="exact"), 40000, L,
                              make_generator(steps), amp=False, fwd_batch=40000)
        emp = np.bincount((ids[:, 0] * V + ids[:, 1]).numpy(), minlength=V * V) / len(ids)
        tv[steps] = 0.5 * np.abs(emp - px / px.sum()).sum()
    assert tv[64] < 0.02, tv
    assert tv[64] <= tv[4] + 0.01, tv


def test_copy_trains_from_checkpoint_end_to_end(tmp_path, capsys):
    from dsd.draft_samplers import DraftSpec, sample_draft
    from dsd.train_teacher_draft import train

    data = _synthetic_lm1b(tmp_path)
    src = tmp_path / "mdlm"
    train(_train_cfg(data, src, "mdlm", max_steps=150))
    init = {"path": str(src / "final.pt")}
    model_kw = {"arm": "visible", "process": "copy", "renoise_g": 0.5, "copy_loss_chunk": 50, "mask_id": 13,
                "seq_len": 16, "pad_id": 0, "backbone": {**BB, "vocab_size": 14}}
    cfg = _train_cfg(data, tmp_path / "copy", "visible", init_from=init, grad_accum=2, model=model_kw)
    # step 0: the source MDLM on the sequence with drafts masked, bit for bit
    model = build_model(cfg.model, init).eval()
    source, _ = load_teacher_draft(src / "final.pt")
    test = np.load(data / "test.npy").astype(np.int64)
    x0 = torch.from_numpy(test[:8])
    stage = model.q_stage(x0.shape, torch.full((8,), 0.5), make_generator(0))
    shown, _ = model.q_copy_drafts(x0, torch.full((8,), 0.5), make_generator(1))
    zeros = torch.zeros(8)
    assert torch.equal(model.logits(torch.where(stage == DRAFT, shown, x0), stage, zeros),
                       source.logits(x0, torch.where(stage == FINAL, FINAL, MASK), zeros))
    b0 = estimate_bound(model, None, test, 32, n_mc=4)
    assert b0["credit_nats"] == 0 and b0["mask_term_nats"] > 0 and b0["draft_term_nats"] > 0

    rep = train(cfg)  # no teacher is needed or loaded
    assert rep["process"] == "copy" and rep["renoise_g"] == 0.5 and rep["draft_source"] is None and rep["rho"] is None
    assert rep["test_extra"]["credit_nats"] == 0 and rep["test_nelbo_bpc"] < b0["nelbo_bits"]
    out = capsys.readouterr().out
    assert "mask_term" in out and "draft_term" in out and "wrong_frac" in out
    tuned, meta = load_teacher_draft(tmp_path / "copy" / "final.pt")
    assert tuned.cfg.process == "copy" and tuned.gate.abs().max() > 0
    ids, st = sample_draft(tuned, DraftSpec(steps=8, precision="exact"), 6, 16, make_generator(0), amp=False)
    assert ids.shape == (6, 16) and int(ids.max()) < 13
    # stop and resume reproduces the uninterrupted run
    cfg2 = _train_cfg(data, tmp_path / "copy2", "visible", init_from=init, grad_accum=2, model=model_kw)
    assert train(cfg2, stop_at=30) is None
    assert train(cfg2, resume=True)["test_nelbo_bpc"] == rep["test_nelbo_bpc"]
    # a checkpoint written before the option existed loads as the kernel process
    old, _ = load_teacher_draft(src / "final.pt")
    assert old.cfg.process == "kernel"


def test_round3_configs_differ_from_round1_only_in_the_process(monkeypatch):
    import yaml

    from dsd import data_sources
    from dsd.train_teacher_draft import TeacherDraftTrainConfig

    ref = yaml.safe_load((CONFIGS / "td_owt_teacher_visible.yaml").read_text())
    ref.pop("out_dir")
    if "owt" not in data_sources.SOURCES:
        monkeypatch.setitem(data_sources.SOURCES, "owt", object)
    outs = set()
    for name, g in R3.items():
        raw = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
        outs.add(raw.pop("out_dir"))
        assert (raw["model"].pop("process"), raw["model"].pop("renoise_g")) == ("copy", g)
        assert raw == ref, name
        cfg = TeacherDraftTrainConfig.from_yaml(CONFIGS / f"{name}.yaml")
        assert (cfg.model.arm, cfg.model.process, cfg.model.renoise_g) == ("visible", "copy", g)
        with torch.device("meta"):
            assert TeacherDraft(cfg.model).num_params() == TeacherDraft(
                TeacherDraftTrainConfig.from_yaml(CONFIGS / "td_owt_teacher_visible.yaml").model).num_params()
    assert outs == {f"checkpoints/{n}" for n in R3}
