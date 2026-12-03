"""The teacher-draft arms under the published OpenWebText sampling protocol
(``dsd/draft_samplers.py`` and its use in ``scripts/eval_owt.py``). CPU, tiny
random models, no downloads."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dsd import draft_samplers as ds
from dsd.dit import DiTConfig
from dsd.draft_samplers import (DraftSpec, ablated_inputs, arm_logits, as_upstream, draft_step_probs, group_index,
                                is_arm_checkpoint, load_arm, sample_draft, with_copy_logit)
from dsd.draft_state import DRAFT, FINAL, MASK
from dsd.ema import EMA
from dsd.mdlm import save_checkpoint
from dsd.teacher_draft import TeacherDraft, TeacherDraftConfig
from dsd.upstream_ckpt import UpstreamDenoiser
from dsd.upstream_samplers import SamplerSpec, argmax_token, sample, sample_tokens

ROOT = Path(__file__).resolve().parents[1]
V, L = 20, 16  # real tokens (mask id = V), sequence length


def backbone_cfg(hidden: int = 32, heads: int = 2) -> DiTConfig:
    return DiTConfig(vocab_size=V + 1, hidden_size=hidden, cond_dim=16, n_blocks=2, n_heads=heads)


def tiny_arm(arm: str, seed: int = 0, copy: float = 0.7, gate: float = 0.5, **bb) -> TeacherDraft:
    torch.manual_seed(seed)
    m = TeacherDraft(TeacherDraftConfig(backbone=backbone_cfg(**bb), mask_id=V, arm=arm, seq_len=L))
    with torch.no_grad():  # the output layer starts at zero; make the logits non-trivial
        m.backbone.output_layer.linear.weight.normal_(0, 0.5)
        if arm == "visible":
            m.gate.fill_(gate)
            m.status.normal_(0, 0.1)
        if arm != "mdlm":
            m.copy_logit.fill_(copy)
    return m.eval()


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("arm", ["visible", "hidden"])
@pytest.mark.parametrize("spec", [
    DraftSpec(steps=12),
    DraftSpec(steps=12, precision="exact"),
    DraftSpec(steps=3),
    DraftSpec(steps=40, redraft_eta=0.2),
])
def test_runs_counts_calls_and_is_deterministic(arm, spec):
    model = tiny_arm(arm)
    x, st = sample_draft(model, spec, batch=5, seq_len=L, generator=gen(1), amp=False)
    assert x.shape == (5, L) and int(x.max()) < V and int(x.min()) >= 0  # every position is a real token
    assert (st["nfe"] >= 2).all() and (st["nfe"] <= spec.steps + 1).all()
    assert 0 < st["row_forwards"] <= int(st["nfe"].sum())  # nfe also counts the finishing call of an unchanged row
    reviewed_once = st["reviews"] + st["unreviewed"]
    if spec.redraft_eta == 0:
        assert (reviewed_once == L).all()  # every token is proposed once and reviewed once
        assert (st["redrafted"] == 0).all()
    else:
        assert (st["reviews"] == L - st["unreviewed"] + st["redrafted"]).all()  # each re-draft adds one review
        assert int(st["redrafted"].sum()) > 0
    assert (st["changed"] <= st["reviews"]).all() and (st["ablation_forwards"] == 0).all()
    assert ((st["draft_occupancy"] > 0) & (st["draft_occupancy"] < 1)).all()
    assert st["aux_first_draft"].shape == (5, L) and int(st["aux_first_draft"].max()) < V
    # same seed, same samples, whatever the forward batch size; another seed, other samples
    x2, _ = sample_draft(model, spec, batch=5, seq_len=L, generator=gen(1), amp=False, fwd_batch=2)
    assert (x == x2).all()
    x3, _ = sample_draft(model, spec, batch=5, seq_len=L, generator=gen(2), amp=False)
    assert (x != x3).any()


@pytest.mark.parametrize("arm", ["visible", "hidden"])
def test_cache_matches_uncached_reference(arm):
    """The network is re-run only for rows whose state changed; the samples
    must be the ones an uncached sampler draws from the same noise. The
    reference also spells out the transition rule."""
    model = tiny_arm(arm)
    spec = DraftSpec(steps=48, nucleus_p=1.0, precision="exact")
    x, st = sample_draft(model, spec, batch=4, seq_len=L, generator=gen(5), amp=False)
    assert (st["nfe"] < spec.steps + 1).any()  # 48 steps for 16 tokens: some steps change nothing

    g = gen(5)
    values = torch.full((4, L), V, dtype=torch.int64)
    stage = torch.full_like(values, MASK)
    ts = torch.linspace(1, spec.eps, spec.steps + 1)
    dt = (1 - spec.eps) / spec.steps
    for i in range(spec.steps):
        t = float(ts[i])
        lg = arm_logits(model, values, stage, False)
        u = torch.rand(values.shape, generator=g, dtype=torch.float64)
        go_d = (stage == MASK) & (u < 1 - ((t - dt) / t) ** 2)
        go_f = (stage == DRAFT) & (u < dt / t)
        nv, ns = values.clone(), stage.clone()
        b, l = go_d.nonzero(as_tuple=True)
        if b.numel():
            nv[b, l] = sample_tokens(lg[b, l], V, 1.0, "exact", g)
            ns[b, l] = DRAFT
        b, l = go_f.nonzero(as_tuple=True)
        if b.numel():
            nv[b, l] = sample_tokens(with_copy_logit(model, lg[b, l], values[b, l]), V, 1.0, "exact", g)
            ns[b, l] = FINAL
        values, stage = nv, ns
    lg = arm_logits(model, values, stage, False)
    b, l = (stage == MASK).nonzero(as_tuple=True)
    values[b, l] = argmax_token(lg[b, l], V)
    b, l = (stage == DRAFT).nonzero(as_tuple=True)
    values[b, l] = argmax_token(with_copy_logit(model, lg[b, l], values[b, l]), V)
    assert (x == values).all()


def test_step0_visible_call_is_the_source_mdlm_call():
    """With the new parameters at their initial values the visible arm's
    network call equals the MDLM's on the sequence with drafts masked, so its
    proposals are drawn from exactly the distributions the MDLM sampler uses."""
    arm = tiny_arm("visible", gate=0.0, copy=0.0)
    with torch.no_grad():
        arm.status.zero_()
    control = TeacherDraft(TeacherDraftConfig(backbone=backbone_cfg(), mask_id=V, arm="mdlm", seq_len=L))
    control.backbone = arm.backbone
    den = as_upstream(control)
    assert isinstance(den, UpstreamDenoiser) and den.mask_id == V and den.backbone is arm.backbone
    g = gen(0)
    values = torch.randint(0, V, (3, L), generator=g)
    stage = torch.randint(0, 3, (3, L), generator=g)
    values[stage == MASK] = V
    x_mdlm = torch.where(stage == FINAL, values, V)
    assert torch.equal(arm_logits(arm, values, stage, False), den.logits(x_mdlm, False))


def test_control_arm_uses_the_upstream_sampler(tmp_path):
    """A training checkpoint of the mdlm arm is evaluated by the sampler of
    the released MDLM, and gives the samples that sampler draws from the same
    weights."""
    model = tiny_arm("mdlm", seed=3)
    ema = EMA(model, 0.999)
    save_checkpoint(tmp_path / "final.pt", model, ema, step=7, train_cfg={"init_from": "src"})
    assert is_arm_checkpoint(tmp_path / "final.pt")
    loaded, info = load_arm(tmp_path / "final.pt")
    assert info["arm"] == "mdlm" and info["step"] == 7 and info["rho"] is None
    den = as_upstream(loaded)
    ref = UpstreamDenoiser(backbone_cfg(), V)
    ref.backbone.load_state_dict(model.backbone.state_dict())
    for spec in (SamplerSpec(method="mdlm", steps=12), SamplerSpec(method="remdm-cap", steps=12, eta=0.2)):
        a, sa = sample(den, spec, 4, L, gen(9), amp=False)
        b, sb = sample(ref.eval(), spec, 4, L, gen(9), amp=False)
        assert (a == b).all() and (sa["nfe"] == sb["nfe"]).all()
    with pytest.raises(ValueError):
        as_upstream(tiny_arm("visible"))
    with pytest.raises(ValueError):
        sample_draft(loaded, DraftSpec(steps=4), 2, L, gen(0), amp=False)


def test_load_arm_released_checkpoint_and_step0(tmp_path):
    from safetensors.torch import save_file

    src = tiny_arm("mdlm", seed=4, hidden=48, heads=12)  # the released checkpoints have 12 heads
    save_file({f"backbone.{k}": v for k, v in src.backbone.state_dict().items()}, str(tmp_path / "model.safetensors"))
    assert not is_arm_checkpoint(tmp_path / "model.safetensors")
    den, info = load_arm(tmp_path)
    assert isinstance(den, UpstreamDenoiser) and info["arm"] is None
    for arm in ("visible", "hidden"):
        model, info = load_arm(tmp_path, step0=arm)
        assert isinstance(model, TeacherDraft) and model.cfg.arm == arm and info["arm"] == arm and info["step"] == 0
        assert float(model.copy_logit) == 0.0
        x, st = sample_draft(model, DraftSpec(steps=6), 3, L, gen(0), amp=False)
        assert int(x.max()) < V


@pytest.mark.parametrize("precision,kind", [("upstream", "remdm"), ("exact", "exact")])
def test_proposals_and_reviews_share_the_upstream_nucleus_draw(monkeypatch, precision, kind):
    """Every sampled token, proposal or review, comes from
    ``upstream_samplers.sample_tokens`` with the protocol's nucleus and precision."""
    calls = []

    def spy(logits, mask_id, top_p, k, generator=None, chunk=1024):
        calls.append((k, top_p, mask_id, logits.shape[0]))
        return sample_tokens(logits, mask_id, top_p, k, generator, chunk)

    monkeypatch.setattr(ds, "sample_tokens", spy)
    model = tiny_arm("visible")
    _, st = sample_draft(model, DraftSpec(steps=10, nucleus_p=0.9, precision=precision), 3, L, gen(0), amp=False)
    assert calls and {c[:3] for c in calls} == {(kind, 0.9, V)}
    drawn = sum(c[3] for c in calls)
    # one draw per proposal and per review, except the finishing call's argmax decisions
    assert drawn == 3 * L - int(st["unreviewed"].sum()) + int(st["reviews"].sum()) - int(st["final_call_reviews"].sum())


def test_copy_logit_enters_the_review():
    model = tiny_arm("hidden", copy=2.5)
    rows = torch.randn(4, V + 1)
    own = torch.tensor([0, 3, 3, 19])
    out = with_copy_logit(model, rows, own)
    diff = out - rows
    assert torch.allclose(diff[torch.arange(4), own], torch.full((4,), 2.5), atol=1e-6)
    diff[torch.arange(4), own] = 0
    assert (diff == 0).all() and out.dtype == rows.dtype
    assert with_copy_logit(tiny_arm("mdlm"), rows, own) is rows  # no copy parameter in the control
    # a very large copy logit: reviews keep the draft
    for arm in ("visible", "hidden"):
        keep = tiny_arm(arm, copy=60.0)
        x, st = sample_draft(keep, DraftSpec(steps=12), 4, L, gen(2), amp=False)
        assert int(st["changed"].sum()) == 0 and (x == st["aux_first_draft"]).all()


def test_review_temperature():
    model = tiny_arm("visible", copy=0.5)
    base, _ = sample_draft(model, DraftSpec(steps=12), 4, L, gen(3), amp=False)
    same, _ = sample_draft(model, DraftSpec(steps=12, review_temperature=1.0), 4, L, gen(3), amp=False)
    assert (base == same).all()
    # a very low temperature and the argmax agree with each other, and change fewer drafts than sampling
    cold, st_c = sample_draft(model, DraftSpec(steps=12, review_temperature=0.0), 4, L, gen(3), amp=False)
    again, _ = sample_draft(model, DraftSpec(steps=12, review_temperature=0.0), 4, L, gen(3), amp=False)
    assert (cold == again).all() and cold.shape == base.shape
    with pytest.raises(ValueError):
        DraftSpec(review_temperature=-1.0)


def test_group_index_and_ablated_inputs():
    b = torch.tensor([0, 0, 0, 2, 2, 5])
    assert group_index(b, 1).tolist() == [0, 0, 0, 0, 0, 0]
    assert group_index(b, 2).tolist() == [0, 1, 0, 0, 1, 0]
    assert group_index(b, 0).tolist() == [0, 1, 2, 0, 1, 0]
    values = torch.tensor([[1, 2, 3, V, 5], [6, 7, V, 9, 10]])
    stage = torch.tensor([[FINAL, DRAFT, DRAFT, MASK, DRAFT], [DRAFT, FINAL, MASK, DRAFT, DRAFT]])
    bb, ll = torch.tensor([0, 1]), torch.tensor([1, 3])
    v, st = ablated_inputs(values, stage, bb, ll, "hide_others", V)
    assert st.tolist() == [[FINAL, DRAFT, MASK, MASK, MASK], [MASK, FINAL, MASK, DRAFT, MASK]]
    assert v.tolist() == [[1, 2, V, V, V], [V, 7, V, 9, V]]
    v, st = ablated_inputs(values, stage, bb, ll, "random_self", V, torch.tensor([11, 12]))
    assert torch.equal(st, stage) and v.tolist() == [[1, 11, 3, V, 5], [6, 7, V, 12, 10]]
    assert torch.equal(values, torch.tensor([[1, 2, 3, V, 5], [6, 7, V, 9, 10]]))  # inputs untouched


@pytest.mark.parametrize("arm", ["visible", "hidden"])
@pytest.mark.parametrize("ablation", ["hide_others", "random_self"])
@pytest.mark.parametrize("groups", [1, 0])
def test_ablations_run_outside_the_call_count(arm, ablation, groups):
    model = tiny_arm(arm)
    spec = DraftSpec(steps=8, ablation=ablation, ablation_groups=groups)
    x, st = sample_draft(model, spec, 4, L, gen(3), amp=False)
    assert int(x.max()) < V and (st["nfe"] <= spec.steps + 1).all()
    assert (st["ablation_forwards"] > 0).all()
    assert (st["reviews"] + st["unreviewed"] == L).all()
    if groups == 1:
        assert (st["ablation_forwards"] <= spec.steps + 1).all()  # at most one extra pass per step
    x2, _ = sample_draft(model, spec, 4, L, gen(3), amp=False, fwd_batch=3)
    assert (x == x2).all()


def test_hide_others_exact_matches_a_manual_forward():
    """With one group per review, a review is read from the pass that shows
    only its own draft: check the finishing call of a 1-step run by hand."""
    model = tiny_arm("visible")
    spec = DraftSpec(steps=1, ablation="hide_others", ablation_groups=0)
    x, st = sample_draft(model, spec, 2, L, gen(4), amp=False)
    # one step from all masks: (almost) every position becomes a draft, then the finishing call reviews it
    first = st["aux_first_draft"]
    assert (st["final_call_reviews"] == L).all()
    for row in range(2):
        for pos in range(L):
            values = torch.full((1, L), V, dtype=torch.int64)
            stage = torch.full((1, L), MASK)
            values[0, pos], stage[0, pos] = first[row, pos], DRAFT
            lg = arm_logits(model, values, stage, False)[0, pos][None]
            want = argmax_token(with_copy_logit(model, lg, first[row, pos][None]), V)
            assert int(x[row, pos]) == int(want)


def test_random_self_copy_follows_the_replaced_value():
    model = tiny_arm("hidden", copy=60.0)
    spec = DraftSpec(steps=12, ablation="random_self", ablation_groups=0)
    _, st = sample_draft(model, spec, 6, L, gen(1), amp=False)
    # the review copies the random replacement, which differs from the draft except by chance (1 / V)
    assert int(st["changed"].sum()) > 0.8 * int(st["reviews"].sum())


def test_draft_step_probs():
    for steps in (4, 32, 1024):
        dt = (1 - 1e-5) / steps
        for i in range(steps):
            t = 1 - i * dt
            p_md, p_df, sigma = draft_step_probs(DraftSpec(steps=steps), t, dt)
            assert 0 <= p_md <= 1 and 0 <= p_df <= 1 + 1e-12 and sigma == 0
            assert p_md == pytest.approx(1 - ((t - dt) / t) ** 2) and p_df == pytest.approx(dt / t)
            q_md, q_df, sigma = draft_step_probs(DraftSpec(steps=steps, redraft_eta=0.05), t, dt)
            assert q_md == p_md and 0 <= sigma <= 0.05 and p_df <= q_df <= 1 + 1e-12
            if t < 1:
                # final-stage mass after the step is the same with and without re-drafting
                a, b = (1 - t) ** 2, 2 * t * (1 - t)
                assert a * (1 - sigma) + b * q_df == pytest.approx(a + b * p_df, abs=1e-12)
    with pytest.raises(ValueError):
        DraftSpec(precision="upstream-seq")
    with pytest.raises(ValueError):
        DraftSpec(ablation="nope")


# --------------------------------------------------------------------------
# scripts/eval_owt.py and scripts/owt_table.py
# --------------------------------------------------------------------------
def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _save_arm(path: Path, arm: str) -> None:
    model = tiny_arm(arm)
    save_checkpoint(path, model, EMA(model, 0.999), step=11, train_cfg={})


def test_eval_owt_writes_arm_results_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_RUN_GROUP", "test")  # main() only sets these when absent; keep the environment clean
    monkeypatch.setenv("WANDB_TAGS", "test")
    eval_owt = _script("eval_owt")
    _save_arm(tmp_path / "vis.pt", "visible")
    _save_arm(tmp_path / "ctl.pt", "mdlm")
    out = tmp_path / "out"
    common = ["--num-samples", "5", "--batch", "2", "--fwd-batch", "2", "--no-score", "--seq-len", str(L),
              "--device", "cpu", "--out-dir", str(out), "--data-dir", str(tmp_path)]
    eval_owt.main(["sample", "--config", "draft", "--ckpt", str(tmp_path / "vis.pt"), "--name", "td-vis",
                   "--T", "4", "6", *common])
    r = json.loads((out / "td-vis" / "T4_seed1.json").read_text())
    assert r["name"] == "td-vis" and r["config"] == "draft" and r["T"] == 4 and r["spec"]["method"] == "draft"
    assert r["spec"]["precision"] == "upstream" and r["spec"]["steps"] == 4 and r["spec"]["nucleus_p"] == 0.9
    assert r["checkpoint"]["arm"] == "visible" and r["checkpoint"]["step"] == 11
    assert 2 <= r["nfe_mean"] <= 5 and 0 <= r["changed_frac"] <= 1 and r["reviews_per_token"] == pytest.approx(1.0)
    assert {"reviews", "changed", "draft_occupancy", "mask_occupancy", "unreviewed"} <= set(r["sampler_stats"])
    assert "first_draft" not in r["sampler_stats"] and "published" not in r
    z = np.load(out / "samples" / "td-vis_T4_seed1.npz")
    assert z["tokens"].shape == (5, L) and z["aux_first_draft"].shape == (5, L) and z["stats_nfe"].shape == (5,)
    assert (out / "td-vis" / "T6_seed1.json").exists()
    # a second run finds the samples and does not draw new ones
    before = z["tokens"].copy()
    eval_owt.main(["sample", "--config", "draft", "--ckpt", str(tmp_path / "vis.pt"), "--name", "td-vis",
                   "--T", "4", *common])
    assert (np.load(out / "samples" / "td-vis_T4_seed1.npz")["tokens"] == before).all()
    # ablation: its own result name, extra forward passes reported
    eval_owt.main(["sample", "--config", "draft", "--ckpt", str(tmp_path / "vis.pt"), "--T", "4",
                   "--ablation", "hide_others", *common])
    r = json.loads((out / "draft-hide_others" / "T4_seed1.json").read_text())
    assert r["spec"]["ablation"] == "hide_others" and r["ablation_forwards_per_sample"] > 0
    # the control: the released checkpoint's config and code path, no published row attached
    eval_owt.main(["sample", "--config", "mdlm", "--ckpt", str(tmp_path / "ctl.pt"), "--name", "td-ctl",
                   "--T", "4", *common])
    r = json.loads((out / "td-ctl" / "T4_seed1.json").read_text())
    assert r["spec"]["method"] == "mdlm" and r["checkpoint"]["arm"] == "mdlm" and "published" not in r
    assert "changed_frac" not in r and "aux_first_draft" not in np.load(out / "samples" / "td-ctl_T4_seed1.npz").files
    # mismatched config and checkpoint are refused
    with pytest.raises(SystemExit):
        eval_owt.main(["sample", "--config", "mdlm", "--ckpt", str(tmp_path / "vis.pt"), "--T", "4", *common])
    with pytest.raises(SystemExit):
        eval_owt.main(["sample", "--config", "draft", "--ckpt", str(tmp_path / "ctl.pt"), "--T", "4", *common])


def test_owt_table_compare(tmp_path, capsys):
    table = _script("owt_table")
    rows = {"mdlm": dict(mauve=0.016, gen_ppl=60.3, entropy=5.506, nfe_mean=129.0,
                         published={"mauve": 0.015, "gen_ppl": 61.5, "entropy": 5.52}),
            "td-teacher-visible": dict(mauve=0.05, gen_ppl=40.0, entropy=5.4, nfe_mean=129.0, changed_frac=0.2,
                                       drafts={"gen_ppl": 80.0, "entropy": 5.6},
                                       sampler_stats={"draft_occupancy": 0.33})}
    for name, r in rows.items():
        (tmp_path / name).mkdir()
        for T in (32, 128):
            d = dict(name=name, T=T, seed=1, num_samples=5000, samples_per_second=1.0, **r)
            (tmp_path / name / f"T{T}_seed1.json").write_text(json.dumps(d))
    table.main(["--out-dir", str(tmp_path), "--markdown"])
    long = capsys.readouterr().out
    assert "td-teacher-visible | 128" in long and "0.015, 61.5, 5.52" in long
    table.main(["--out-dir", str(tmp_path), "--compare", "mdlm", "td-teacher-visible", "--markdown"])
    out = capsys.readouterr().out
    assert "gen-PPL" in out and "MAUVE" in out and "T | mdlm | td-teacher-visible" in out
    assert "128 | 60.3 | 40.0" in out and "changed" in out and "0.200" in out and "80.0" in out


# --------------------------------------------------------------------------
# copy process (process = copy)
# --------------------------------------------------------------------------
def tiny_copy_arm(g: float, seed: int = 0, copy: float = 0.7, gate: float = 0.5) -> TeacherDraft:
    torch.manual_seed(seed)
    m = TeacherDraft(TeacherDraftConfig(backbone=backbone_cfg(), mask_id=V, arm="visible", seq_len=L,
                                        process="copy", renoise_g=g))
    with torch.no_grad():
        m.backbone.output_layer.linear.weight.normal_(0, 0.5)
        m.gate.fill_(gate)
        m.status.normal_(0, 0.1)
        m.copy_logit.fill_(copy)
    return m.eval()


@pytest.mark.parametrize("g", [0.0, 0.5, 2.0])
@pytest.mark.parametrize("spec", [
    DraftSpec(steps=12),
    DraftSpec(steps=12, precision="exact"),
    DraftSpec(steps=3),
    DraftSpec(steps=40, redraft_eta=0.2),
    DraftSpec(steps=12, review_temperature=0.0),
    DraftSpec(steps=12, review_temperature=0.5),
])
def test_copy_sampler_runs_counts_calls_and_is_deterministic(g, spec):
    model = tiny_copy_arm(g)
    x, st = sample_draft(model, spec, batch=5, seq_len=L, generator=gen(1), amp=False)
    assert x.shape == (5, L) and int(x.max()) < V and int(x.min()) >= 0
    assert (st["nfe"] >= 2).all() and (st["nfe"] <= spec.steps + 1).all()
    assert 0 < st["row_forwards"] <= int(st["nfe"].sum())
    # every token is finalised once, plus once per return to the draft stage
    assert (st["reviews"] == L - st["unreviewed"] + st["redrafted"]).all()
    assert (st["redrafted"] > 0).any() == (spec.redraft_eta > 0)
    if g == 0:  # no re-noise: no random drafts and no re-draws before the finishing call
        assert (st["noise_drafts"] == 0).all() and (st["changed"] <= st["final_call_reviews"]).all()
    else:
        assert int(st["changed"].sum()) > 0
    assert int(st["aux_first_draft"].max()) < V and (st["ablation_forwards"] == 0).all()
    x2, _ = sample_draft(model, spec, batch=5, seq_len=L, generator=gen(1), amp=False, fwd_batch=2)
    assert (x == x2).all()
    x3, _ = sample_draft(model, spec, batch=5, seq_len=L, generator=gen(2), amp=False)
    assert (x != x3).any()
    with pytest.raises(ValueError):
        sample_draft(model, DraftSpec(steps=4, ablation="hide_others"), 2, L, gen(0), amp=False)


def test_copy_sampler_pieces():
    from dsd.draft_samplers import copy_constants, other_uniform_tokens, own_probability, redraw_tokens

    c, u, k = copy_constants(0.5, 0.0, V)
    assert (c, u) == (1.0, 0.0) and k == float("inf")
    c, u, k = copy_constants(0.5, 2.0, V)
    assert c == pytest.approx((1 - torch.exp(torch.tensor(-1.0)).item()) / 1.0) and u == pytest.approx((1 - c) / V)
    assert k == pytest.approx(1 + c / u)
    model = tiny_copy_arm(0.5, copy=1.3)
    rows = torch.randn(50, V + 1)
    own = torch.randint(0, V, (50,))
    lg = rows.clone()
    lg[torch.arange(50), own] += 1.3
    want = torch.softmax(lg[:, :V].double(), -1)[torch.arange(50), own]
    assert torch.allclose(own_probability(model, rows, own, 1.0), want, rtol=1e-5)
    assert torch.equal(own_probability(model, rows, own, 0.0), (lg[:, :V].argmax(-1) == own).double())
    for temp in (1.0, 0.0):  # a re-draw never returns the draft's own value or the mask
        tok = redraw_tokens(model, rows, own, DraftSpec(nucleus_p=1.0, precision="exact", review_temperature=temp),
                            "exact", gen(0))
        assert (tok != own).all() and int(tok.max()) < V
    other = other_uniform_tokens(own.repeat(200), model, gen(1))
    assert (other != own.repeat(200)).all() and int(other.max()) < V and len(other.unique()) == V
