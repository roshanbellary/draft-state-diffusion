"""Block self-correction (dsd/selfcorr.py, dsd/block_lm.py, dsd/blockdit.py) on a tiny random model.

Exact checks over a 4-token vocabulary:
  * self-consistency of the KV cache (incremental = one-shot); AR mode = block size 1 drafting
    (agreement with upstream's masks is checked by scripts/parity_blockgen.py on released weights);
  * the AR mode is a normalized distribution over blocks (enumeration);
  * the drafter's recorded trajectory log-probabilities equal an independent recomputation;
Monte Carlo checks against the exact p_AR:
  * the trajectory weights are unbiased (weighted frequencies of a hot multi-step drafter);
  * SNIS / IMH / Plackett-Luce selection frequencies converge to p_AR, the plain drafter does not.
"""

import itertools
import math

import pytest
import torch

from dsd.block_lm import BlockLM
from dsd.blockdit import BlockDiT, BlockDiTConfig, CkptSpec
from dsd.selfcorr import SamplerConfig, ar_nll, draft_block, gather, generate, select

V_TOK = 4  # real tokens 0..3, mask id 4


def tiny(x0_causal=True, block_sizes=(1, 2, 3), seed=0, scale=3.0):
    torch.manual_seed(seed)
    cfg = BlockDiTConfig(vocab_size=V_TOK + 1, hidden_size=32, cond_dim=16, n_blocks=2, n_heads=2, max_len=64)
    m = BlockDiT(cfg)
    with torch.no_grad():  # sharper distributions so drafter and AR mode differ visibly
        m.output_layer.linear.weight.mul_(scale)
    spec = CkptSpec("", "", None, "block", x0_causal, block_sizes)
    return m.eval(), spec


def lm_of(m, spec, rows, prefix=None, ctx_block=None):
    lm = BlockLM(m, spec, ctx_block=ctx_block, bos_id=0)
    lm.reset(rows)
    if prefix is not None:
        lm.commit(prefix.expand(rows, -1))
    return lm


def all_blocks(Lb):
    return torch.tensor(list(itertools.product(range(V_TOK), repeat=Lb)))


def exact_ar(m, spec, prefix, Lb):
    xs = all_blocks(Lb)
    lm = lm_of(m, spec, len(xs), prefix)
    return xs, gather(lm.ar_logprobs(xs), xs).double().sum(-1)


PREFIX = torch.tensor([[1, 3, 0, 2]])


@pytest.mark.parametrize("x0_causal", [True, False])
def test_cache_equals_one_shot(x0_causal):
    m, spec = tiny(x0_causal=x0_causal, block_sizes=(2,) if not x0_causal else (1, 2))
    xt = torch.tensor([[4, 2], [1, 4]])
    a = lm_of(m, spec, 2, ctx_block=2)
    a.commit(PREFIX[:, :2].expand(2, -1))
    a.draft_logprobs(torch.full((2, 2), 4))  # caches the first prefix block
    a.commit(PREFIX[:, 2:].expand(2, -1))
    out_inc = a.draft_logprobs(xt)
    b = lm_of(m, spec, 2, PREFIX, ctx_block=2)
    out_one = b.draft_logprobs(xt)
    torch.testing.assert_close(out_inc, out_one, atol=1e-5, rtol=1e-5)
    assert a.cached == 4 and b.cached == 4


def test_ar_mode_equals_block_size_one():
    m, spec = tiny()
    x = torch.tensor([[2, 0, 3]])
    lp_ar = lm_of(m, spec, 1, PREFIX).ar_logprobs(x)
    for i in range(3):
        lm = lm_of(m, spec, 1, torch.cat([PREFIX, x[:, :i]], 1))
        torch.testing.assert_close(lp_ar[:, i], lm.draft_logprobs(torch.full((1, 1), 4))[:, 0],
                                   atol=1e-5, rtol=1e-5)
    # incremental: ar_logprobs after an extra committed chunk equals the one-shot prefix
    lm = lm_of(m, spec, 1, PREFIX[:, :2])
    lm.ar_logprobs(PREFIX[:, 2:])  # caches the first two tokens only
    lm.commit(PREFIX[:, 2:])
    torch.testing.assert_close(lm.ar_logprobs(x), lp_ar, atol=1e-5, rtol=1e-5)


def test_ar_mode_is_normalized_and_excludes_mask():
    m, spec = tiny()
    _, lp = exact_ar(m, spec, PREFIX, 3)
    assert abs(float(lp.exp().sum()) - 1.0) < 1e-5
    lm = lm_of(m, spec, 1, PREFIX)
    assert torch.isinf(lm.ar_logprobs(torch.tensor([[1, 2]]))[..., 4]).all()


def ref_log_q(m, spec, prefix, x, step, steps, cfg):
    """Independent recomputation of the ancestral trajectory probability."""
    from dsd.selfcorr import alpha
    Lb = x.shape[0]
    ts = torch.linspace(1.0, cfg.t_eps, steps + 1, dtype=torch.float64).tolist()
    state = torch.full((1, Lb), 4)
    lq_tok, lq_pos = 0.0, 0.0
    for k in range(steps):
        masked = state[0] == 4
        if not masked.any():
            break
        lp = lm_of(m, spec, 1, prefix).draft_logprobs(state)[0].double()
        a_t = alpha(ts[k], cfg.noise_eps)
        a_s = 1.0 if k == steps - 1 else alpha(ts[k + 1], cfg.noise_eps)
        d = (a_s - a_t) / (1 - a_t)
        for i in range(Lb):
            if not masked[i]:
                continue
            if step[i] == k:
                lq_pos += math.log(d)
                lq_tok += float(lp[i, x[i]])
            else:
                lq_pos += math.log1p(-d)
        state = torch.where(step[None] == k, x[None], state)
    return lq_tok, lq_pos


def test_recorded_trajectory_logprob_matches_reference():
    m, spec = tiny()
    cfg = SamplerConfig(block_size=3, steps=3)
    g = torch.Generator().manual_seed(1)
    d = draft_block(lm_of(m, spec, 6, PREFIX), cfg, g)
    for r in range(6):
        lq_tok, lq_pos = ref_log_q(m, spec, PREFIX, d.tokens[r], d.reveal_step[r], 3, cfg)
        assert abs(lq_tok - float(d.log_q_tok[r])) < 1e-4
        assert abs(lq_pos - float(d.log_q_pos[r])) < 1e-6


@pytest.mark.parametrize("rule,steps", [("ancestral", 2), ("ancestral", 3), ("plackett_luce", 2),
                                        ("plackett_luce", 3)])
def test_trajectory_weights_are_unbiased(rule, steps):
    """Through draft_block + log_weight: (1/N) sum_n w_n 1[x_n = x] -> p_AR(x) for every block x,
    and (1/N) sum_n w_n -> 1, with a hot multi-step drafter far from p_AR."""
    from dsd.selfcorr import log_weight
    m, spec = tiny(seed=3)
    xs, lp_ar = exact_ar(m, spec, PREFIX, 3)
    cfg = SamplerConfig(block_size=3, steps=steps, position_rule=rule, temperature=2.0, pl_tau=0.5)
    N = 40000
    lm = lm_of(m, spec, N, PREFIX)
    d = draft_block(lm, cfg, torch.Generator().manual_seed(steps))
    lp = gather(lm.ar_logprobs(d.tokens), d.tokens).double().sum(-1)
    w = log_weight(d, lp, "trajectory").exp()
    code = lambda t: (t * torch.tensor([16, 4, 1])).sum(-1)
    est = torch.zeros(64, dtype=torch.float64).index_add_(0, code(d.tokens), w) / N
    raw = torch.bincount(code(d.tokens), minlength=64).double() / N
    p = torch.zeros(64, dtype=torch.float64)
    p[code(xs)] = lp_ar.exp()
    assert abs(float(w.mean()) - 1.0) < 0.03
    assert tv(raw, p) > 0.2, "no power: the drafter already matches p_AR"
    assert tv(est, p) < 0.03, f"weighted TV {tv(est, p):.3f}"


def test_fixed_bos_and_exactness_guard():
    m, spec = tiny()
    lm = lm_of(m, spec, 0)
    out, _ = generate(lm, SamplerConfig(method="selfcorr", block_size=2, steps=2, K=2), n=3, seq_len=4,
                      gen=torch.Generator().manual_seed(0))
    assert (out[:, 0] == 0).all()  # bos_id = 0 in these tests
    with pytest.raises(ValueError):
        SamplerConfig(method="selfcorr", select="snis", top_p=0.9).validate()


def block_freqs(m, spec, cfg, n, seed):
    g = torch.Generator().manual_seed(seed)
    lm = lm_of(m, spec, 0)
    lm.reset(0)
    # generate n single blocks after PREFIX: run generate on a prefix-committed state
    from dsd.selfcorr import _selfcorr_block
    K = cfg.K if cfg.method == "selfcorr" else 1
    lm.reset(n * K)
    lm.commit(PREFIX.expand(n * K, -1))
    out, _ = _selfcorr_block(lm, lm, cfg, n, K, g)
    xs = all_blocks(cfg.block_size)
    idx = (out * (V_TOK ** torch.arange(cfg.block_size - 1, -1, -1))).sum(-1)
    xs_idx = (xs * (V_TOK ** torch.arange(cfg.block_size - 1, -1, -1))).sum(-1)
    counts = torch.bincount(idx, minlength=V_TOK ** cfg.block_size).double()
    return counts[xs_idx] / n


def tv(p, q):
    return 0.5 * float((p - q).abs().sum())


@pytest.mark.parametrize("rule,select_how,K", [("ancestral", "snis", 16), ("ancestral", "imh", 32),
                                               ("plackett_luce", "snis", 32)])
def test_selfcorrection_converges_to_ar(rule, select_how, K):
    m, spec = tiny(seed=3)
    _, lp_ar = exact_ar(m, spec, PREFIX, 2)
    p = lp_ar.exp()
    # a hot drafter (temperature 2) is far from p_AR; q(tau) accounts for the temperature exactly
    base = SamplerConfig(method="block", block_size=2, steps=2,
                         K=1, select="none", position_rule=rule, temperature=2.0)
    corr = SamplerConfig(method="selfcorr", block_size=2, steps=base.steps, K=K, select=select_how,
                         position_rule=rule, temperature=2.0)
    f_base = block_freqs(m, spec, base, 8000, 0)
    f_corr = block_freqs(m, spec, corr, 8000, 1)
    tv_base, tv_corr = tv(f_base, p), tv(f_corr, p)
    assert tv_base > 0.2, f"test has no power: drafter already matches p_AR (TV {tv_base:.3f})"
    assert tv_corr < 0.035, f"{rule}/{select_how}: TV to p_AR {tv_corr:.3f} (drafter {tv_base:.3f})"


def test_select_degenerate_and_imh_stats():
    logw = torch.tensor([[0.0, -math.inf, 1.0], [-math.inf, -math.inf, -math.inf]], dtype=torch.float64)
    idx, st = select(logw, "imh", gen=torch.Generator().manual_seed(0))
    assert idx[0] in (0, 2) and float(st["degenerate"][1]) == 1.0
    idx, st = select(logw, "snis", gen=torch.Generator().manual_seed(0))
    assert idx[0] != 1


@pytest.mark.parametrize("method", ["block", "selfcorr", "s2d2", "ar"])
def test_generate_runs(method):
    m, spec = tiny()
    lm = lm_of(m, spec, 0)
    cfg = SamplerConfig(method=method, block_size=2, steps=2, K=3, select="snis",
                        weight="naive" if method == "selfcorr" else "trajectory")
    out, st = generate(lm, cfg, n=3, seq_len=6, gen=torch.Generator().manual_seed(0))
    assert out.shape == (3, 6) and int(out.max()) < V_TOK and st.nfe > 0
    if method != "ar":
        assert len(st.blocks) == 3
    res = ar_nll(lm, out, chunk=2)
    assert math.isfinite(res["nll"])


def test_external_ar_target_with_causal_checkpoint():
    torch.manual_seed(5)
    m, spec = tiny()
    cfg = BlockDiTConfig(vocab_size=V_TOK + 1, hidden_size=32, cond_dim=16, n_blocks=2, n_heads=2,
                         adaLN=False, max_len=64)
    ar = BlockDiT(cfg).eval()
    ar_lm = BlockLM(ar, CkptSpec("", "", None, "ar", adaLN=False), bos_id=0)
    # causal AR scoring with the cache equals scoring the whole sequence at once
    x = torch.tensor([[0, 2, 1, 3, 3, 1]])
    one = ar_nll(ar_lm, x, chunk=6)
    inc = ar_nll(ar_lm, x, chunk=2)
    assert abs(one["nll"] - inc["nll"]) < 1e-5
    out, st = generate(lm_of(m, spec, 0), SamplerConfig(method="selfcorr", block_size=2, steps=2, K=4),
                       n=2, seq_len=4, target=ar_lm, gen=torch.Generator().manual_seed(0))
    assert out.shape == (2, 4)
    out, _ = generate(ar_lm, SamplerConfig(method="ar"), n=2, seq_len=5, gen=torch.Generator().manual_seed(0))
    assert (out[:, 0] == 0).all()
