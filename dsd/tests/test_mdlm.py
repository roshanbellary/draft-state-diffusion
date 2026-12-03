import math

import numpy as np
import pytest
import torch

from dsd.dit import DiTConfig
from dsd.ema import EMA
from dsd.mdlm import (LN2, MDLM, MDLMConfig, ancestral_sample, estimate_nelbo_bpc, make_generator,
                      nelbo_bpc, sample_categorical)
from dsd.noise import LogLinearNoise

from test_dit import randomize_zero_init

MASK = 27


def make_model(seed=0, randomize=True, out_dim=27, **cfg):
    torch.manual_seed(seed)
    m = MDLM(MDLMConfig(backbone=DiTConfig.tiny(vocab_size=28, out_dim=out_dim), seq_len=32, **cfg))
    if randomize:
        randomize_zero_init(m, seed)
    return m.eval()


def count_calls(model):
    calls = []
    handle = model.backbone.register_forward_hook(lambda mod, args, out: calls.append(args[0].clone()))
    return calls, handle


# ---- noise schedule and time sampling ---------------------------------------
def test_loglinear_schedule_formulas():
    eps = 1e-3
    noise = LogLinearNoise(eps)
    t = torch.linspace(0.001, 1.0, 50, dtype=torch.float64)
    sigma, dsigma = noise(t)
    # upstream: total = -log1p(-(1-eps) t), rate = (1-eps) / (1 - (1-eps) t)
    assert torch.allclose(sigma, -torch.log(1 - (1 - eps) * t))
    assert torch.allclose(dsigma, (1 - eps) / (1 - (1 - eps) * t))
    # masking probability is linear in t and the NELBO weight is 1/t
    assert torch.allclose(noise.move_chance(t), (1 - eps) * t)
    assert torch.allclose(1 - torch.exp(-sigma), (1 - eps) * t)
    assert torch.allclose(dsigma / torch.expm1(sigma), 1 / t)
    assert noise.move_chance(torch.tensor(0.0, dtype=torch.float64)) == 0


def test_sample_t_is_stratified():
    m = make_model()
    n = 64
    t = m.sample_t(n, make_generator(3))
    # upstream _sample_t: u_i = (rand_i / n + i / n) % 1, t = (1 - eps) u + eps
    u = torch.rand(n, generator=make_generator(3))
    assert torch.allclose(t, (1 - 1e-3) * ((u / n + torch.arange(n) / n) % 1) + 1e-3)
    assert t.min() >= 1e-3 and t.max() <= 1
    strata = ((t - 1e-3) / (1 - 1e-3) * n).floor().long()
    assert torch.equal(strata, torch.arange(n))  # exactly one time per stratum

    plain = make_model(antithetic_sampling=False).sample_t(n, make_generator(3))
    assert torch.allclose(plain, (1 - 1e-3) * u + 1e-3)


# ---- forward process ----------------------------------------------------------
def test_q_xt_marginals():
    m = make_model()
    g = make_generator(0)
    x0 = torch.randint(0, 27, (6, 20000), generator=g)
    p = torch.tensor([0.0, 0.1, 0.35, 0.5, 0.9, 1.0])[:, None]
    xt = m.q_xt(x0, p, g)
    masked = xt == MASK
    assert torch.equal(xt[~masked], x0[~masked])  # a position is its clean symbol or the mask
    frac = masked.float().mean(dim=1)
    assert frac[0] == 0 and frac[-1] == 1
    se = torch.sqrt(p[:, 0] * (1 - p[:, 0]) / 20000)
    assert ((frac - p[:, 0]).abs() <= 4 * se + 1e-9).all()
    # masking does not depend on the symbol
    for v in (0, 13, 26):
        assert abs(masked[2][x0[2] == v].float().mean() - 0.35) < 0.08


def test_training_noise_level_matches_schedule():
    m = make_model()
    x0 = torch.randint(0, 27, (8, 20000), generator=make_generator(1))
    t = torch.tensor([0.05, 0.2, 0.4, 0.5, 0.6, 0.8, 0.95, 1.0])
    out = m_nll_no_network(m, x0, t)
    frac = (out == MASK).float().mean(dim=1)
    assert torch.allclose(frac, (1 - 1e-3) * t, atol=0.015)


def m_nll_no_network(m, x0, t):
    return m.q_xt(x0, m.noise.move_chance(t)[:, None], make_generator(2))


# ---- SUBS ---------------------------------------------------------------------
def noisy_batch(m, B=4, L=32, seed=0):
    g = make_generator(seed)
    x0 = torch.randint(0, 27, (B, L), generator=g)
    xt = m.q_xt(x0, torch.full((B, 1), 0.5), g)
    return x0, xt, torch.rand(B, generator=g)


def test_subs_properties():
    m = make_model()
    x0, xt, sigma = noisy_batch(m)
    logp = m.log_p_x0(xt, sigma)
    assert logp.shape == (4, 32, 27)  # the mask is not an output class
    p = logp.exp()
    assert torch.allclose(p.sum(-1), torch.ones(4, 32), atol=1e-5)
    unmasked = xt != MASK
    assert unmasked.any() and (~unmasked).any()
    # unmasked positions copy their input with probability exactly 1
    assert torch.equal(p[unmasked].argmax(-1), xt[unmasked])
    assert (p[unmasked].max(-1).values == 1).all()
    assert (p[unmasked].sum(-1) == 1).all()
    # masked positions carry the network's distribution over the 27 symbols
    raw = torch.log_softmax(m.backbone(xt, torch.zeros(4)), dim=-1)
    assert torch.allclose(logp[~unmasked], raw[~unmasked], atol=1e-6)
    assert (p[~unmasked] > 0).all()


def upstream_subs(logits, xt, mask_index):
    """Upstream _subs_parameterization, re-derived line by line."""
    logits = logits.clone()
    logits[:, :, mask_index] += -1000000.0
    logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    unmasked = xt != mask_index
    logits[unmasked] = -1000000.0
    logits[unmasked, xt[unmasked]] = 0
    return logits


def test_subs_matches_upstream_formula_with_a_mask_logit():
    """With upstream's 28-way output the mask logit is pushed to -1e6; that
    is the same distribution as our 27-way head."""
    m = make_model(out_dim=None)  # upstream layout: output width = vocab_size = 28
    assert m.backbone.output_layer.linear.out_features == 28
    x0, xt, sigma = noisy_batch(m)
    ref = upstream_subs(m.backbone(xt, torch.zeros(4)), xt, MASK)
    assert (ref[..., MASK] <= -1e5).all()  # upstream: the mask is never predicted
    assert torch.allclose(m.log_p_x0(xt, sigma), ref[..., :27], atol=1e-5)


def test_time_conditioning_switch():
    x0, xt, sigma = noisy_batch(make_model())
    off, on = make_model(), make_model(time_conditioning=True)
    assert torch.equal(off.log_p_x0(xt, sigma), off.log_p_x0(xt, sigma + 1.0))  # sigma is zeroed
    assert not torch.allclose(on.log_p_x0(xt, sigma), on.log_p_x0(xt, sigma + 1.0), atol=1e-4)


# ---- loss -----------------------------------------------------------------------
def test_loss_hand_checkable_uniform_model():
    """A fresh model has zero logits, i.e. p(x0_i | x_t) = 1/27 at masked
    positions. The loss is then log(27) / t per masked position."""
    m = make_model(randomize=False)
    x0 = torch.randint(0, 27, (4, 32), generator=make_generator(0))
    t = torch.tensor([0.1, 0.25, 0.5, 1.0])
    out = m.nll(x0, make_generator(5), t=t)
    masked = out["xt"] == MASK
    expected = masked.float() * math.log(27) / t[:, None]
    assert torch.allclose(out["nll"], expected, rtol=1e-5)
    # by hand for row 2 (t = 0.5): every masked position costs 2 ln 27
    assert out["nll"][2][masked[2]].tolist() == pytest.approx([2 * math.log(27)] * int(masked[2].sum()), rel=1e-5)
    assert (out["nll"][~masked] == 0).all()
    assert torch.equal(out["xt"][~masked], x0[~masked])


def test_loss_matches_upstream_formula():
    m = make_model()
    x0 = torch.randint(0, 27, (8, 32), generator=make_generator(0))
    out = m.nll(x0, make_generator(7))
    t, xt = out["t"], out["xt"]
    # upstream continuous-time SUBS loss: -log p_theta(x0) * dsigma / expm1(sigma)
    sigma = -torch.log1p(-(1 - 1e-3) * t)
    dsigma = (1 - 1e-3) / (1 - (1 - 1e-3) * t)
    logits28 = torch.cat([m.backbone(xt, torch.zeros(8)), torch.zeros(8, 32, 1)], dim=-1)
    log_p_theta = upstream_subs(logits28, xt, MASK).gather(-1, x0[..., None]).squeeze(-1)
    ref = -log_p_theta * (dsigma / torch.expm1(sigma))[:, None]
    assert torch.allclose(out["nll"], ref, rtol=1e-4, atol=1e-6)
    assert torch.allclose(m.loss(x0, make_generator(7)), ref.mean(), rtol=1e-4)
    # the same generator state reproduces the draw
    assert torch.equal(m.nll(x0, make_generator(7))["nll"], out["nll"])


def test_loss_gradients_reach_every_parameter():
    m = make_model().train()
    x0 = torch.randint(0, 27, (8, 32), generator=make_generator(0))
    m.loss(x0, make_generator(0)).backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    assert m.backbone.vocab_embed.embedding.grad[MASK].abs().sum() > 0


# ---- held-out NELBO ---------------------------------------------------------------
def test_nelbo_of_uniform_model_is_log2_27():
    """E[nll] for the uniform model: (1/t) * P(masked at t) * ln 27 =
    (1 - eps) ln 27 for every t, so the NELBO is (1 - eps) log2 27 bits."""
    m = make_model(randomize=False)
    blocks = torch.randint(0, 27, (512, 32), generator=make_generator(0)).numpy()
    bpc = estimate_nelbo_bpc(m, blocks, batch_size=128, seed=0, n_mc=16)
    assert bpc.shape == (512,) and bpc.dtype == np.float64
    target = (1 - 1e-3) * math.log2(27)
    # the 1/t weight is heavy-tailed on 32-character blocks, hence the many draws
    assert abs(bpc.mean() - target) < 4 * bpc.std() / math.sqrt(512)
    assert abs(bpc.mean() - target) < 0.05


def test_nelbo_is_seeded_and_per_sequence():
    m = make_model()
    tokens = torch.randint(0, 27, (16, 32), generator=make_generator(0))
    a, b, c = nelbo_bpc(m, tokens, 1), nelbo_bpc(m, tokens, 1), nelbo_bpc(m, tokens, 2)
    assert a.shape == (16,) and a.dtype == torch.float64
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert torch.isfinite(a).all() and (a >= 0).all()
    # more draws per sequence: same target, less spread
    m1 = torch.stack([nelbo_bpc(m, tokens, s, n_mc=1) for s in range(20)])
    m8 = torch.stack([nelbo_bpc(m, tokens, s, n_mc=8) for s in range(20)])
    assert m8.std(dim=0).mean() < m1.std(dim=0).mean()
    assert abs(m1.mean() - m8.mean()) < 0.5
    # estimate_nelbo_bpc leaves the mode as it found it
    m.train()
    estimate_nelbo_bpc(m, tokens.numpy(), batch_size=8)
    assert m.training


# ---- sampler --------------------------------------------------------------------
def test_sample_categorical():
    probs = torch.tensor([0.0, 2.0, 6.0, 0.0]).expand(20000, 4)
    idx = sample_categorical(probs, make_generator(0))
    assert idx.shape == (20000,)
    counts = torch.bincount(idx, minlength=4)
    assert counts[0] == 0 and counts[3] == 0  # zero probability is never drawn
    assert abs(counts[1].item() / 20000 - 0.25) < 0.02
    assert sample_categorical(torch.rand(3, 5, 7), make_generator(0)).shape == (3, 5)


@pytest.mark.parametrize("nfe", [1, 2, 5, 16])
def test_sampler_valid_ids_and_exact_nfe(nfe):
    m = make_model()
    calls, handle = count_calls(m)
    x, reported = ancestral_sample(m, 6, 32, nfe, make_generator(0))
    handle.remove()
    assert x.shape == (6, 32) and x.dtype == torch.int64
    assert int(x.min()) >= 0 and int(x.max()) < 27  # no mask id left
    assert len(calls) == nfe == reported


def test_sampler_rejects_zero_nfe():
    with pytest.raises(ValueError):
        ancestral_sample(make_model(), 2, 8, 0, make_generator(0))


def test_sampler_is_seed_reproducible():
    m = make_model()
    a, _ = ancestral_sample(m, 8, 32, 6, make_generator(11))
    b, _ = ancestral_sample(m, 8, 32, 6, make_generator(11))
    c, _ = ancestral_sample(m, 8, 32, 6, make_generator(12))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_sampler_trajectory():
    """Starts fully masked, never revises an unmasked position, and the
    masked fraction seen by network call i is t_i = 1 - i / nfe."""
    m = make_model()
    nfe = 8
    calls, handle = count_calls(m)
    x, _ = ancestral_sample(m, 64, 128, nfe, make_generator(0))
    handle.remove()
    assert (calls[0] == MASK).all()
    seq = calls + [x]
    for prev, nxt in zip(seq[:-1], seq[1:]):
        keep = prev != MASK
        assert torch.equal(nxt[keep], prev[keep])
    for i, inp in enumerate(calls):
        # P(still masked at t_i) = move_chance(t_i) / move_chance(1) = t_i
        assert abs((inp == MASK).float().mean().item() - (1 - i / nfe)) < 0.03


def test_one_step_sampler_draws_from_the_model_distribution():
    """With nfe = 1 every position is drawn independently from
    p(x0_i | all masks): the empirical frequencies must match the softmax."""
    m = make_model()
    L, N = 4, 20000
    x, _ = ancestral_sample(m, N, L, 1, make_generator(0))
    all_mask = torch.full((1, L), MASK)
    p = m.log_p_x0(all_mask, torch.zeros(1)).exp()[0]  # (L, 27)
    assert p.max() < 0.9  # non-degenerate test
    for i in range(L):
        freq = torch.bincount(x[:, i], minlength=27).double() / N
        assert (freq - p[i].double()).abs().max() < 4 * math.sqrt(0.25 / N)


def test_single_step_transition_probabilities():
    """Re-derive upstream's _ddpm_update: from time t to s a masked position
    stays masked w.p. move_s / move_t and otherwise is drawn from p_x0."""
    m = make_model()
    nfe, N, L = 4, 4000, 16
    calls, handle = count_calls(m)
    ancestral_sample(m, N, L, nfe, make_generator(0))
    handle.remove()
    eps = 1e-3
    t, s = 1.0, 0.75
    move_t, move_s = (1 - eps) * t, (1 - eps) * s
    stay = (calls[1] == MASK).double().mean().item()  # after the first step
    assert abs(stay - move_s / move_t) < 4 * math.sqrt(0.25 / (N * L))
    # those unmasked in the first step follow p(x0 | all masks) at their position
    p = m.log_p_x0(torch.full((1, L), MASK), torch.zeros(1)).exp()[0].double()
    newly = calls[1] != MASK
    for i in (0, 7):
        vals = calls[1][:, i][newly[:, i]]
        freq = torch.bincount(vals, minlength=27).double() / len(vals)
        assert (freq - p[i]).abs().max() < 4 * math.sqrt(0.25 / len(vals))


# ---- EMA ------------------------------------------------------------------------
def test_ema_update_rule_and_swap():
    torch.manual_seed(0)
    lin = torch.nn.Linear(3, 2)
    ema = EMA(lin, decay=0.9)
    shadow = lin.weight.detach().clone()
    for n in range(1, 40):
        with torch.no_grad():
            lin.weight.add_(torch.randn(2, 3))
        ema.update(lin)
        d = min(0.9, (1 + n) / (10 + n))  # upstream's warm-up of the decay
        shadow = d * shadow + (1 - d) * lin.weight.detach()
        assert torch.allclose(ema.shadow["weight"], shadow, atol=1e-5)
    raw = lin.weight.detach().clone()
    with ema.average_parameters(lin):
        assert torch.allclose(lin.weight, shadow, atol=1e-5)
    assert torch.equal(lin.weight, raw)

    other = EMA(torch.nn.Linear(3, 2), decay=0.5)
    other.load_state_dict(ema.state_dict())
    assert other.decay == 0.9 and other.num_updates == 39
    assert torch.equal(other.shadow["weight"], ema.shadow["weight"])
    with pytest.raises(KeyError):
        EMA(torch.nn.Linear(3, 2, bias=False), 0.9).load_state_dict(ema.state_dict())


def test_config_validation_and_round_trip():
    from dataclasses import asdict

    cfg = MDLMConfig(backbone=DiTConfig.tiny(vocab_size=28, out_dim=27), time_conditioning=True)
    assert MDLMConfig.from_dict(asdict(cfg)) == cfg
    assert MDLMConfig.from_dict({}).backbone.out_dim == 27
    with pytest.raises(ValueError):
        MDLMConfig(backbone=DiTConfig.tiny(vocab_size=35))
    with pytest.raises(ValueError):
        MDLMConfig(backbone=DiTConfig.tiny(vocab_size=28, out_dim=5))
    assert LN2 == pytest.approx(math.log(2))
