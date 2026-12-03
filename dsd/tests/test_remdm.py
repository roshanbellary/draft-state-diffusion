"""ReMDM sampler: update rules against the paper / upstream formulas (written
out here, nothing is imported from upstream), reduction to the MDLM ancestral
sampler, exact NFE, valid ids, reproducibility, and the eval adapter."""

import json
import math

import numpy as np
import pytest
import torch

import dsd.remdm as remdm
from dsd.mdlm import ancestral_sample, make_generator
from dsd.noise import LogLinearNoise
from dsd.remdm import (STRATEGIES, UPSTREAM_ETA, ReMDMConfig, ReMDMSampler, confidence_weights,
                       describe_plan, loop_mask_chance, make_remdm, nucleus_filter, remdm_sample,
                       sigma_max, step_plan, step_sigma, transition_probs, transition_weights)

from test_mdlm import count_calls, make_model

torch.set_num_threads(2)

MASK, K, L = 27, 27, 32
EPS = 1e-3
NOISE = LogLinearNoise(EPS)
F64 = torch.float64

# settings with enough remasking to exercise every branch
ACTIVE = {
    "mdlm": {}, "cap": {"eta": 0.3}, "rescale": {"eta": 0.7}, "conf": {"eta": 8.0},
    "loop": {"eta": 0.1, "t_on": 0.6, "t_off": 0.2, "alpha_on": 0.8}, "fb": {}, "dfm": {},
}


def cfg_for(strategy, **kw):
    return ReMDMConfig(strategy=strategy, **{**ACTIVE[strategy], **kw})


def tens(v):
    return torch.tensor(v, dtype=F64)


def random_state(seed=0, B=3, frac_masked=0.5):
    """x with some masks and SUBS-style probabilities (one-hot at unmasked positions)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, K, (B, L), generator=g)
    x = torch.where(torch.rand(B, L, generator=g) < frac_masked, MASK, x)
    p = torch.softmax(2 * torch.randn(B, L, K, generator=g, dtype=F64), -1)
    onehot = torch.nn.functional.one_hot(x.clamp(max=K - 1), K).to(F64)
    return x, torch.where((x == MASK)[..., None], p, onehot)


def upstream_q(p_x0, x, alpha_t, alpha_s, sigma):
    """The ReMDM branch of upstream ``_ddpm_caching_update`` on a (K + 1)-class
    layout whose last class is the mask. ``sigma`` is a float or (B, L)."""
    p = torch.cat([p_x0, torch.zeros_like(p_x0[..., :1])], -1)
    sig = torch.as_tensor(sigma, dtype=F64).expand(x.shape)
    q_xs = p * (1 - sig[..., None])
    q_xs[..., MASK] = sig
    q_xs_2 = p * ((alpha_s - (1 - sig[..., None]) * alpha_t) / (1 - alpha_t))
    q_xs_2[..., MASK] = (1 - alpha_s - sig * alpha_t) / (1 - alpha_t)
    copy_flag = x != MASK
    return torch.where(copy_flag[..., None], q_xs, q_xs_2)


# ---- configuration ----------------------------------------------------------
def test_config_defaults_aliases_and_validation():
    assert ReMDMConfig().strategy == "cap" and ReMDMConfig().nucleus_p == 1.0
    for k, eta in UPSTREAM_ETA.items():  # upstream scripts/remdm-*.sh
        assert ReMDMConfig(strategy=k).eta == eta
    assert UPSTREAM_ETA == {"cap": 0.008, "rescale": 0.015, "conf": 1.0, "loop": 0.02}
    c = ReMDMConfig(strategy="loop")
    assert (c.t_on, c.t_off, c.alpha_on) == (0.55, 0.05, 0.9)
    assert ReMDMConfig(strategy="remdm-rescale").strategy == "rescale"
    assert ReMDMConfig(strategy="forward-backward").strategy == "fb"
    assert ReMDMConfig(strategy="cap", eta="4e-2").eta == 0.04  # YAML reads 4e-2 as a string
    for bad in ({"strategy": "nope"}, {"strategy": "cap", "eta": 1.5}, {"strategy": "rescale", "eta": -0.1},
                {"strategy": "loop", "eta": 0.2},  # > (1 - 0.9) / 0.9
                {"strategy": "loop", "t_on": 0.1, "t_off": 0.3}, {"strategy": "loop", "alpha_on": 1.0},
                {"nucleus_p": 0.0}, {"strategy": "conf", "eta": -1}):
        with pytest.raises(ValueError):
            ReMDMConfig(**bad)


# ---- remasking probabilities ------------------------------------------------
@pytest.mark.parametrize("nfe", [1, 2, 8, 20, 64])
def test_sigma_matches_the_paper_formulas(nfe):
    ts = torch.linspace(1, 0, nfe + 1, dtype=F64)
    for i in range(nfe):
        t, s = float(ts[i]), float(ts[i + 1])
        alpha_t, alpha_s = 1 - (1 - EPS) * t, 1 - (1 - EPS) * s  # our MDLM schedule
        smax = min(1.0, (1 - alpha_s) / alpha_t)
        beta = 10 * t ** 0.25 * (1 - t) ** 0.25  # upstream's a_t - 1
        want = {
            "mdlm": 0.0,
            "cap": min(0.3, (1 - alpha_s) / alpha_t),  # upstream: min(eta, (1 - alpha_s) / alpha_t)
            "rescale": 0.7 * smax,  # eta * min(1, (1 - alpha_s) / alpha_t)
            "conf": smax,  # the budget that the confidence softmax splits
            "fb": min((alpha_s - alpha_t) / alpha_t, smax),
            "dfm": min(beta * (alpha_s - alpha_t) / alpha_t, smax),
        }
        for k, v in want.items():
            step = step_plan(NOISE, cfg_for(k), nfe)[i]
            assert float(step["t"]) == t and float(step["s"]) == s
            assert float(step["m_t"]) == pytest.approx(1 - alpha_t, abs=1e-15)
            assert float(step["sigma_max"]) == pytest.approx(smax, abs=1e-12)
            assert float(step["sigma"]) == pytest.approx(v, abs=1e-12), (k, i)
            assert 0 <= float(step["sigma"]) <= float(step["sigma_max"])
    for k in STRATEGIES:  # no remasking on the last step, and it ends fully unmasked
        last = step_plan(NOISE, cfg_for(k), nfe)[-1]
        assert float(last["m_s"]) == 0 and float(last["sigma"]) == 0


def test_sigma_max_with_alpha_t_zero_follows_upstream():
    # upstream: sigma = eta (cap) or sigma_max = 1 when alpha_t == 0
    assert float(sigma_max(tens(1.0), tens(0.9))) == 1.0
    c = ReMDMConfig(strategy="cap", eta=0.3)
    assert float(step_sigma(c, tens(1.0), tens(0.9), tens(1.0), tens(0.9))) == 0.3


def test_loop_schedule_equals_upstream_when_the_phase_boundaries_are_on_the_grid():
    nfe, t_on, t_off, a_on, eta = 20, 0.55, 0.05, 0.9, 0.02
    plan = step_plan(NOISE, ReMDMConfig(strategy="loop"), nfe)
    dt = 1 / nfe
    x, p = random_state(1)
    phases = []
    for i, step in enumerate(plan):
        t = round(1 - i * dt, 12)
        if t > t_on:  # upstream 'remdm-loop', MDLM step on the rescaled schedule
            mc_t = 1 - (1 - t) * a_on / (1 - t_on)
            mc_s = 1 - (1 - t + dt) * a_on / (1 - t_on)
            sigma = 0.0
            phases.append(1)
        elif t <= t_off:
            mc_t = t * (1 - a_on) / t_off
            mc_s = (t - dt) * (1 - a_on) / t_off
            sigma = 0.0
            phases.append(3)
        else:  # alpha held at alpha_on, sigma = eta
            mc_t = mc_s = 1 - a_on
            sigma = eta
            phases.append(2)
        assert float(step["m_t"]) == pytest.approx(mc_t, abs=1e-12)
        assert float(step["m_s"]) == pytest.approx(mc_s, abs=1e-12)
        assert float(step["sigma"]) == pytest.approx(sigma, abs=1e-15)
        got = transition_probs(p, x, MASK, step["m_t"], step["m_s"], step["sigma"])
        if phases[-1] == 2:  # upstream writes this branch with alpha_on in both places
            ref = p.new_zeros(*x.shape, K + 1)
            ref[..., :K] = p * (1 - eta)
            ref[..., MASK] = eta
            ref2 = p.new_zeros(*x.shape, K + 1)
            ref2[..., :K] = p * ((a_on - (1 - eta) * a_on) / (1 - a_on))
            ref2[..., MASK] = (1 - a_on - a_on * eta) / (1 - a_on)
            ref = torch.where((x != MASK)[..., None], ref, ref2)
        else:  # upstream MDLM branch: q = p (mc_t - mc_s), mask = mc_s, unmasked copied
            ref2 = p.new_zeros(*x.shape, K + 1)
            ref2[..., :K] = p * (mc_t - mc_s) / mc_t
            ref2[..., MASK] = mc_s / mc_t
            keep = torch.cat([p, torch.zeros_like(p[..., :1])], -1)
            ref = torch.where((x != MASK)[..., None], keep, ref2)
        assert torch.allclose(got, ref, atol=1e-12)
    assert phases == [1] * 9 + [2] * 10 + [3]


def test_loop_schedule_off_the_grid_is_continuous_and_ends_unmasked():
    c = ReMDMConfig(strategy="loop")  # t_off = 0.05 is below the last grid time for nfe < 20
    for nfe in (1, 2, 3, 8, 13, 32, 64):
        d = describe_plan(nfe, c)
        alpha_t, alpha_s, sigma = d[:, 2], d[:, 3], d[:, 4]
        assert alpha_t[0] == 0 and alpha_s[-1] == 1 and sigma[-1] == 0
        assert np.all(alpha_s >= alpha_t) and np.allclose(alpha_s[:-1], alpha_t[1:])
        assert np.all(alpha_t <= 1) and np.all((alpha_t <= 0.9 + 1e-12) | (d[:, 0] < 0.05))
        on = sigma > 0  # remasking exactly on the steps that lie inside [t_off, t_on]
        assert np.array_equal(on, (d[:, 0] <= 0.55 + 1e-9) & (d[:, 1] >= 0.05 - 1e-9))
        assert np.allclose(alpha_t[on], 0.9) and np.allclose(alpha_s[on], 0.9) and np.allclose(sigma[on], 0.02)
    d = describe_plan(8, c)
    assert np.allclose(d[:, 3], [0.25, 0.5, 0.75, 0.9, 0.9, 0.9, 0.9, 1.0])
    assert np.allclose(d[:, 4], [0, 0, 0, 0, 0.02, 0.02, 0.02, 0])
    # the schedule itself
    assert loop_mask_chance(1.0, 0.55, 0.05, 0.9) == 1.0 and loop_mask_chance(0.0, 0.55, 0.05, 0.9) == 0.0
    assert loop_mask_chance(0.3, 0.55, 0.05, 0.9) == pytest.approx(0.1)
    assert loop_mask_chance(0.025, 0.55, 0.05, 0.9) == pytest.approx(0.05)
    assert loop_mask_chance(0.775, 0.55, 0.05, 0.9) == pytest.approx(0.55)
    assert loop_mask_chance(0.3, 0.55, 0.0, 0.9) == pytest.approx(0.1)  # t_off = 0: no third phase
    assert loop_mask_chance(0.0, 0.55, 0.0, 0.9) == 0.0


# ---- transition -------------------------------------------------------------
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("nfe", [1, 3, 8, 64])
def test_transition_probabilities_are_distributions_and_match_upstream(strategy, nfe):
    c = cfg_for(strategy)
    x, p = random_state(nfe)
    masked = x == MASK
    g = torch.Generator().manual_seed(5)
    conf = torch.where(masked, -math.inf, -torch.rand(x.shape, generator=g, dtype=F64))
    for i, step in enumerate(step_plan(NOISE, c, nfe)):
        m_t, m_s, sigma = step["m_t"], step["m_s"], step["sigma"]
        if strategy == "conf":
            sigma = torch.minimum(c.eta * confidence_weights(conf, masked) * sigma, sigma)
            assert sigma.shape == x.shape and (sigma[masked] == 0).all()
        w = transition_weights(p, x, MASK, m_t, m_s, sigma)
        q = transition_probs(p, x, MASK, m_t, m_s, sigma)
        assert q.shape == (*x.shape, K + 1) and q.dtype == F64
        assert (w >= 0).all() and (q >= 0).all() and torch.isfinite(q).all()
        assert torch.allclose(q.sum(-1), torch.ones_like(q[..., 0]), atol=1e-12)
        # unnormalized rows: m_t at masked positions, 1 at unmasked ones
        assert torch.allclose(w.sum(-1), torch.where(masked, m_t, torch.ones_like(m_t)), atol=1e-12)
        if float(m_t) < 1:  # upstream divides by 1 - alpha_t and by nothing else
            ref = upstream_q(p, x, 1 - float(m_t), 1 - float(m_s), sigma)
            assert torch.allclose(q, ref, atol=1e-10), (strategy, i)
        # an unmasked token can only stay or be masked
        stay = torch.gather(q[..., :K], -1, x.clamp(max=K - 1)[..., None]).squeeze(-1)
        assert torch.allclose((stay + q[..., MASK])[~masked], torch.ones(int((~masked).sum()), dtype=F64))
        if i == nfe - 1:
            assert (q[..., MASK] == 0).all()
        if strategy != "conf":
            # ReMDM keeps the marginal: P(masked at s) = m_s if P(masked at t) = m_t
            sig, mt, ms = float(sigma), float(m_t), float(m_s)
            stay_masked = float(q[masked][0, MASK])
            assert mt * stay_masked + (1 - mt) * sig == pytest.approx(ms, abs=1e-12)


def test_zero_sigma_is_the_mdlm_ancestral_step():
    x, p = random_state(3)
    masked = x == MASK
    for t, s in ((1.0, 0.875), (0.5, 0.25), (0.125, 0.0)):
        m_t, m_s = NOISE.move_chance(tens(t)), NOISE.move_chance(tens(s))
        w = transition_weights(p, x, MASK, m_t, m_s, tens(0.0))
        # the rows ancestral_sample builds
        anc = torch.cat([p * (m_t - m_s), m_s.expand(*x.shape, 1)], -1)
        assert torch.equal(w[masked], anc[masked])  # bit-identical
        keep = torch.cat([p, torch.zeros_like(p[..., :1])], -1)
        assert torch.equal(w[~masked], keep[~masked])  # unmasked tokens never change
    for k in ("cap", "rescale", "loop"):
        assert all(float(st["sigma"]) == 0 for st in step_plan(NOISE, ReMDMConfig(strategy=k, eta=0.0), 16))


def test_nucleus_filter_matches_upstream_rule():
    _, p = random_state(4)
    assert nucleus_filter(p, 1.0) is p
    out = nucleus_filter(p, 0.9)
    # upstream: sort, keep cumulative <= p (first always kept), renormalize, scatter back
    sorted_probs, sorted_indices = torch.sort(p, descending=True, dim=-1)
    top_p_mask = torch.cumsum(sorted_probs, dim=-1) <= 0.9
    top_p_mask[..., 0] = True
    nucleus = sorted_probs * top_p_mask
    nucleus = nucleus / nucleus.sum(dim=-1, keepdim=True)
    ref = torch.zeros_like(p).scatter_(-1, sorted_indices, nucleus)
    assert torch.equal(out, ref)
    assert torch.allclose(out.sum(-1), torch.ones_like(out[..., 0]))
    assert ((out > 0).sum(-1) < K).any() and ((out > 0) <= (p > 0)).all()
    onehot = torch.nn.functional.one_hot(torch.tensor([[3, 7]]), K).to(F64)
    assert torch.equal(nucleus_filter(onehot, 0.9), onehot)  # unmasked rows stay one-hot
    peaked = torch.full((1, 1, K), 0.02 / (K - 1), dtype=F64)
    peaked[..., 5] = 0.98  # first class alone exceeds p: it is kept
    assert torch.equal(nucleus_filter(peaked, 0.9), torch.nn.functional.one_hot(torch.tensor([[5]]), K).to(F64))


def test_confidence_weights_are_the_upstream_softmax():
    g = torch.Generator().manual_seed(0)
    conf = -torch.rand(4, L, generator=g, dtype=F64)
    masked = torch.rand(4, L, generator=g) < 0.4
    masked[3] = True  # a fully masked sequence (the first step)
    conf = torch.where(masked, -math.inf, conf)
    got = confidence_weights(conf, masked)
    ref = conf.softmax(dim=-1)  # upstream: eta = conf.softmax(-1); eta[masked] = 0
    ref[masked] = 0
    assert torch.allclose(got, ref, atol=1e-15) and (got[3] == 0).all()
    assert torch.allclose(got[:3].sum(-1), torch.ones(3, dtype=F64))
    # paper: eta_i = exp(-psi_i) / sum_j exp(-psi_j), psi = confidence, psi = inf if masked
    psi = -conf[0]
    assert torch.allclose(got[0], torch.exp(-psi) / torch.exp(-psi).sum())


def test_conf_strategy_tracks_the_decoding_confidence(monkeypatch):
    """Record the confidence state and the draws of a real run and check the
    upstream bookkeeping: conf = -p(x_s) when a token is unmasked, -inf when
    it is (re)masked, unchanged otherwise."""
    model = make_model()
    seen, draws = [], []
    real_cw, real_sc = remdm.confidence_weights, remdm.sample_categorical

    def cw(conf, masked):
        seen.append((conf.clone(), masked.clone()))
        return real_cw(conf, masked)

    def sc(weights, generator=None):
        out = real_sc(weights, generator)
        draws.append((weights.clone(), out.clone()))
        return out

    monkeypatch.setattr(remdm, "confidence_weights", cw)
    monkeypatch.setattr(remdm, "sample_categorical", sc)
    nfe, c = 12, ReMDMConfig(strategy="conf", eta=10.0)
    stats = {}
    remdm_sample(model, 4, L, nfe, c, make_generator(0), stats=stats)
    plan = step_plan(model.noise, c, nfe)
    assert len(seen) == nfe and stats["remasked"] > 0
    assert torch.isinf(seen[0][0]).all() and seen[0][1].all()
    n_unmask = n_remask = 0
    for i in range(nfe - 1):
        (conf, masked), (w, new), (conf2, masked2) = seen[i], draws[i], seen[i + 1]
        assert torch.equal(masked2, new == MASK)
        assert torch.equal(torch.isinf(conf2), masked2)  # finite exactly at unmasked positions
        unmask, remask = masked & ~masked2, ~masked & masked2
        kept = ~masked & ~masked2
        assert torch.equal(conf2[kept], conf[kept]) and torch.equal(new[kept], draws[i - 1][1][kept])
        # at masked positions sigma = 0, so w[..., v] = p_v (m_t - m_s)
        p_new = torch.gather(w[..., :K], -1, new.clamp(max=K - 1)[..., None]).squeeze(-1)
        p_new = p_new / (plan[i]["m_t"] - plan[i]["m_s"])
        assert torch.allclose(conf2[unmask], -p_new[unmask], atol=1e-12)
        # remasking probabilities: eta * softmax * sigma_max, clamped; mask column of the rows
        sig = torch.minimum(c.eta * real_cw(conf, masked) * plan[i]["sigma_max"], plan[i]["sigma_max"])
        assert torch.allclose(w[..., MASK][~masked], sig[~masked], atol=1e-15)
        n_unmask += int(unmask.sum())
        n_remask += int(remask.sum())
    assert n_unmask > 0 and n_remask == stats["remasked"]


# ---- sampling loop ----------------------------------------------------------
def test_reduces_to_ancestral_sampling_with_the_same_seed():
    model = make_model()
    for nfe in (1, 5, 16):
        ref, _ = ancestral_sample(model, 6, L, nfe, make_generator(11))
        for kw in ({"strategy": "mdlm"}, {"strategy": "cap", "eta": 0.0}, {"strategy": "rescale", "eta": 0.0},
                   {"strategy": "conf", "eta": 0.0}):
            stats = {}
            got, calls = remdm_sample(model, 6, L, nfe, ReMDMConfig(**kw), make_generator(11), stats=stats)
            assert torch.equal(got, ref), kw
            assert calls == nfe and stats["remasked"] == 0
    tc = make_model(time_conditioning=True)  # same conditioning as the MDLM sampler
    ref, _ = ancestral_sample(tc, 4, L, 6, make_generator(2))
    got, _ = remdm_sample(tc, 4, L, 6, ReMDMConfig(strategy="cap", eta=0.0), make_generator(2))
    assert torch.equal(got, ref)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_exact_nfe_valid_ids_and_reproducibility(strategy):
    model = make_model()
    calls, handle = count_calls(model)
    c = cfg_for(strategy)
    for nfe in (1, 2, 9):
        calls.clear()
        stats = {}
        x, n = remdm_sample(model, 5, L, nfe, c, make_generator(3), stats=stats)
        assert n == nfe and len(calls) == nfe
        assert x.shape == (5, L) and x.dtype == torch.int64
        assert int(x.min()) >= 0 and int(x.max()) < 27
        assert (calls[0] == MASK).all()  # starts from all masks
        assert all(inp.shape == (5, L) for inp in calls)
        again, _ = remdm_sample(model, 5, L, nfe, c, make_generator(3))
        other, _ = remdm_sample(model, 5, L, nfe, c, make_generator(4))
        assert torch.equal(x, again) and not torch.equal(x, other)
        if nfe == 9 and strategy != "mdlm":
            assert stats["remasked"] > 0  # the remasking branch really runs
            assert stats["remasked_per_token"] == stats["remasked"] / (5 * L)
    handle.remove()


def test_remasking_changes_the_samples_and_nucleus_runs():
    model = make_model()
    base, _ = remdm_sample(model, 5, L, 9, ReMDMConfig(strategy="mdlm"), make_generator(3))
    for k in ("cap", "rescale", "conf", "loop", "fb", "dfm"):
        x, _ = remdm_sample(model, 5, L, 9, cfg_for(k), make_generator(3))
        assert not torch.equal(x, base), k
    for k in ("mdlm", "conf", "loop"):
        x, n = remdm_sample(model, 5, L, 6, cfg_for(k, nucleus_p=0.9), make_generator(3))
        y, _ = remdm_sample(model, 5, L, 6, cfg_for(k, nucleus_p=0.9), make_generator(3))
        assert n == 6 and int(x.max()) < 27 and torch.equal(x, y)
    tc = make_model(time_conditioning=True)
    calls, handle = count_calls(tc)
    x, n = remdm_sample(tc, 3, L, 7, cfg_for("loop"), make_generator(0))
    assert n == 7 == len(calls) and int(x.max()) < 27
    handle.remove()
    with pytest.raises(ValueError):
        remdm_sample(model, 2, L, 0, ReMDMConfig())


def test_empirical_step_frequencies_follow_the_transition_probabilities():
    """Many draws of one step from the code path used by the sampler."""
    from dsd.mdlm import sample_categorical

    x, p = random_state(7, B=1)
    x, p = x[:, :4].repeat(20000, 1), p[:, :4].repeat(20000, 1, 1)
    x[:, 0], x[:, 1] = MASK, 3
    p[:, 1] = torch.nn.functional.one_hot(torch.tensor(3), K).to(F64)
    m_t, m_s, sigma = tens(0.6), tens(0.45), tens(0.25)
    new = sample_categorical(transition_weights(p, x, MASK, m_t, m_s, sigma), make_generator(0))
    alpha_t, alpha_s = 0.4, 0.55
    assert (new[:, 0] == MASK).double().mean().item() == pytest.approx((1 - alpha_s - 0.25 * alpha_t) / 0.6, abs=0.012)
    assert (new[:, 1] == MASK).double().mean().item() == pytest.approx(0.25, abs=0.012)
    assert ((new[:, 1] == 3) | (new[:, 1] == MASK)).all()
    v = int(p[0, 0].argmax())
    want = float(p[0, 0, v]) * (alpha_s - 0.75 * alpha_t) / 0.6
    assert (new[:, 0] == v).double().mean().item() == pytest.approx(want, abs=0.012)


# ---- eval adapter -----------------------------------------------------------
@pytest.fixture()
def env(tiny_text8, tiny_train_cfg):
    from dsd.train_mdlm import train
    from text8_pipeline.evaluator import ARTransformer, EvaluatorConfig, save_checkpoint

    train(tiny_train_cfg)  # 40 steps of a 2-layer model, writes ckpt/best.pt
    torch.manual_seed(0)
    ev = ARTransformer(EvaluatorConfig(seq_len=L, n_layer=1, n_head=2, d_model=16, dropout=0.0))
    save_checkpoint(tiny_text8 / "ev.pt", ev, step=1, val_bpc=4.7, train_cfg={"seed": 0, "smoke": True})
    return tiny_text8


def test_adapter_interface_and_end_to_end_eval(env):
    from dsd.adapters import make_mdlm
    from text8_pipeline import evaluate
    from text8_pipeline.samplers import Sampler, load_sampler

    ckpt = env / "ckpt" / "best.pt"
    s = load_sampler("dsd.remdm:make_remdm", ckpt=str(ckpt), device="cpu", strategy="cap", eta=0.3)
    assert isinstance(s, ReMDMSampler) and isinstance(s, Sampler) and s.name == "remdm-cap"
    a, b, c = s.sample(5, L, 6, 1), s.sample(5, L, 6, 1), s.sample(5, L, 6, 2)
    assert a.shape == (5, L) and a.dtype == torch.int64 and a.device.type == "cpu"
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert int(a.min()) >= 0 and int(a.max()) < 27
    assert s.last_nfe == 6 and s.last_stats["remasked"] > 0
    info = s.info()
    json.dumps(info)
    assert info["kind"] == "remdm" and info["remdm"] == {"strategy": "cap", "nucleus_p": 1.0, "eta": 0.3}
    assert info["remdm_config"]["t_on"] == 0.55 and info["smoke"] is True and info["weights"] == "ema"
    assert len(info["checkpoint_sha256"]) == 64 and "ReMDM-cap" in info["sampler"]

    # strategy=mdlm is the MDLM adapter, sample for sample; the bound is the MDLM NELBO
    mdlm, plain = make_mdlm(str(ckpt), device="cpu"), make_remdm(str(ckpt), device="cpu", strategy="mdlm")
    assert torch.equal(mdlm.sample(4, L, 5, 9), plain.sample(4, L, 5, 9))
    tokens = torch.from_numpy(np.load(env / "data" / "test.npy")[: 4 * L].reshape(4, L).astype(np.int64))
    assert np.array_equal(mdlm.bound_bpc(tokens, 3), s.bound_bpc(tokens, 3))
    loop = make_remdm(str(ckpt), device="cpu", strategy="loop", eta=0.05, t_on=0.5, t_off=0.1, alpha_on=0.85,
                      nucleus_p=0.9)
    assert loop.info()["remdm"] == {"strategy": "loop", "nucleus_p": 0.9, "eta": 0.05, "t_on": 0.5,
                                    "t_off": 0.1, "alpha_on": 0.85}
    assert make_remdm(str(ckpt), device="cpu", strategy="dfm").info()["remdm"]["dfm_scale"] == 10.0

    # through the CLI of the common harness, hyperparameters as --sampler-arg key=value
    results = evaluate.main([
        "--sampler", "dsd.remdm:make_remdm", "--sampler-arg", f"ckpt={ckpt}", "--sampler-arg", "device=cpu",
        "--sampler-arg", "strategy=loop", "--sampler-arg", "eta=5e-2", "--sampler-arg", "t_on=0.6",
        "--sampler-arg", "t_off=0.2", "--sampler-arg", "alpha_on=0.8",
        "--checkpoint", "smoke", "--nfe", "4", "8", "--seed", "0",
        "--num-samples", "24", "--seq-len", str(L), "--sample-batch-size", "10",
        "--data-dir", str(env / "data"), "--manifest", str(env / "m.json"),
        "--out-dir", str(env / "results"), "--n-boot", "20", "--cost-batch-size", "4",
        "--cost-batches", "1", "--device", "cpu", "--evaluator-ckpt", str(env / "ev.pt"),
        "--bound", "--save-samples"])
    assert len(results) == 2
    out = env / "results" / "remdm-loop" / "smoke"  # default model name is sampler.name
    for nfe in (4, 8):
        r = json.loads((out / f"nfe{nfe:04d}_seed0.json").read_text())
        assert (r["model"], r["nfe"], r["num_samples"], r["seq_len"]) == ("remdm-loop", nfe, 24, L)
        assert r["generation"]["nfe_reported_by_sampler"] == [nfe]
        assert not any("sampler reported NFE" in w for w in r["warnings"])
        assert math.isfinite(r["metrics"]["eval_bpc"]["value"])
        assert 0 < r["bound"]["bound_bpc"]["value"] < 6
        si = r["sampler_info"]
        assert si["kind"] == "remdm" and si["checkpoint"] == str(ckpt.resolve())
        assert si["remdm"] == {"strategy": "loop", "nucleus_p": 1.0, "eta": 0.05, "t_on": 0.6, "t_off": 0.2,
                               "alpha_on": 0.8}
        samples = np.load(out / f"nfe{nfe:04d}_seed0.samples.npy")
        assert samples.shape == (24, L) and samples.min() >= 0 and samples.max() < 27
