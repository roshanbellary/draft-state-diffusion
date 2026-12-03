"""Exact self-correction for block diffusion: draft K blocks fast, weight them with the AR mode of
the same network, resample one (SNIS) or run an independent Metropolis-Hastings chain (IMH).

Notation for one block of L' tokens given the clean prefix c:

    q(tau)        probability that the drafter produced trajectory tau (which positions were
                  revealed at which step, and the tokens drawn there), ending in block x.
    p_AR(x | c)   the target: block size 1 of the same network (or an external AR model),
                  a normalized distribution: prod_i p(x_i | c, x_<i) with the mask id excluded.
    r(tau | x)    any normalized distribution over trajectories that end in x.

Extended-space importance weight (exact: E_q[w f(x)] = E_{p_AR}[f(x)] for every f):

    w(tau) = p_AR(x | c) r(tau | x) / q(tau)

q(tau) factorizes into position terms and token terms; both are tracked while drafting:

* ``ancestral`` position rule (MDLM/BlockGen ancestral sampler): every masked position is revealed
  independently with probability (a_s - a_t) / (1 - a_t), a token from p_theta. Choose r = the same
  position process (it does not depend on x), so the position terms cancel and
  log w = log p_AR(x) - sum_i log p_theta(x_i | state when i was revealed).
* ``plackett_luce`` rule: a fixed number n_k of positions per step, chosen in order by
  Gumbel-top-k on the confidence scores (= sequential Plackett-Luce), tokens from p_theta. r = the
  same schedule with a uniformly random order. Neither term cancels.

``naive`` weights (ablation) replace q(tau) by the product of the first-step marginals
prod_i p_theta(x_i | all-mask block), which is not the drafter's distribution; they are biased.

Selection: ``snis`` (sampling-importance-resampling; exact as K grows), ``imh`` (independent MH
chain started at candidate 0, accept k with min(1, w_k / w_cur)), ``argmax_ar`` (best-of-K by
p_AR: a heuristic, biased toward high likelihood), ``none`` (candidate 0: the plain drafter).

Baselines in the same code: plain block drafting (K = 1), AR sampling (block size 1 of the
same network, or the separately trained AR checkpoint), and S2D2 (arXiv 2603.25702) re-implemented
on the same network: at each denoising step, draft all masked positions, verify the first
contiguous mask span with the AR mode, accept left to right with min(1, p_AR / p_draft), residual
resample at the first rejection, then top up to the step's token budget by draft confidence.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import torch

from .block_lm import BlockLM


@dataclass
class SamplerConfig:
    method: str = "selfcorr"  # selfcorr | block | s2d2 | ar
    block_size: int = 16
    steps: int = 16  # denoising steps per block
    K: int = 4  # candidates per block (selfcorr)
    select: str = "snis"  # snis | imh | argmax_ar | none
    weight: str = "trajectory"  # trajectory | naive
    position_rule: str = "ancestral"  # ancestral | plackett_luce
    pl_tau: float = 1.0  # temperature on the Plackett-Luce confidence scores
    temperature: float = 1.0  # drafter (and AR sampler) temperature
    top_p: float = 1.0  # drafter (and AR sampler) nucleus
    target_temperature: float = 1.0
    target_top_p: float = 1.0
    noise_eps: float = 1e-3  # log-linear schedule alpha_t = eps + (1 - eps)(1 - t), as upstream
    t_eps: float = 1e-5  # timesteps linspace(1, t_eps, steps + 1), as upstream
    s2d2_min_span: int = 1  # S2D2: verify only if the first mask span is at least this long

    def validate(self) -> None:
        assert self.method in ("selfcorr", "block", "s2d2", "ar"), self.method
        assert self.select in ("snis", "imh", "argmax_ar", "none"), self.select
        assert self.weight in ("trajectory", "naive"), self.weight
        assert self.position_rule in ("ancestral", "plackett_luce"), self.position_rule
        assert self.K >= 1 and self.steps >= 1 and self.block_size >= 1
        assert 0 < self.top_p <= 1 and 0 < self.target_top_p <= 1
        if self.method == "selfcorr" and self.select in ("snis", "imh") and self.top_p < 1:
            # importance sampling needs the drafter to cover the target's support: put a nucleus on
            # the target (target_top_p) instead; temperature on the drafter is fine
            raise ValueError("exact selection (snis/imh) needs top_p = 1 on the drafter; use target_top_p")


# --------------------------------------------------------------------------
# distributions
# --------------------------------------------------------------------------
def transform(logp: torch.Tensor, temperature: float = 1.0, top_p: float = 1.0) -> torch.Tensor:
    """Temperature then nucleus on normalized log-probs; returns normalized log-probs (the exact
    distribution that is sampled, so q(tau) stays exact)."""
    if temperature != 1.0:
        logp = torch.log_softmax(logp / temperature, dim=-1)
    if top_p < 1.0:
        srt, idx = logp.sort(dim=-1, descending=True)
        cum = srt.exp().cumsum(-1)
        drop = (cum - srt.exp()) >= top_p  # keep the smallest prefix with mass >= top_p
        srt = srt.masked_fill(drop, -math.inf)
        logp = torch.full_like(logp, -math.inf).scatter(-1, idx, srt)
        logp = torch.log_softmax(logp, dim=-1)
    return logp


def sample(logp: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Gumbel-max sample from log-probs (..., V)."""
    u = torch.rand(logp.shape, generator=gen, device=logp.device).clamp_(1e-20, 1.0)
    return (logp - torch.log(-torch.log(u))).argmax(-1)


def gather(logp: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    return logp.gather(-1, tok.unsqueeze(-1)).squeeze(-1)


def num_transfer(n: int, steps: int) -> list[int]:
    """Tokens revealed per step, as LLaDA/SDAR/S2D2's get_num_transfer_tokens."""
    base, rem = divmod(n, steps)
    return [base + (1 if k < rem else 0) for k in range(steps)]


def alpha(t: float, eps: float) -> float:
    return eps + (1.0 - eps) * (1.0 - t)


# --------------------------------------------------------------------------
# drafting with trajectory log-probabilities
# --------------------------------------------------------------------------
@dataclass
class Draft:
    tokens: torch.Tensor  # (R, L')
    log_q_tok: torch.Tensor  # (R,) float64: sum of token log-probs at reveal time
    log_q_pos: torch.Tensor  # (R,) float64: position-choice log-prob under the drafter
    log_r_pos: torch.Tensor  # (R,) float64: position-choice log-prob under r
    log_q_naive: torch.Tensor | None  # (R,) float64: first-step marginals, or None
    reveal_step: torch.Tensor  # (R, L') step at which each position was revealed
    nfe: int


def draft_block(lm: BlockLM, cfg: SamplerConfig, gen=None, want_naive: bool = False,
                x_init: torch.Tensor | None = None) -> Draft:
    """x_init: optional (R, L') start state; non-mask entries are fixed context (e.g. BOS at
    position 0 of the sequence) and contribute nothing to q or r."""
    R, Lb, dev = lm.rows, cfg.block_size, lm.device
    x = torch.full((R, Lb), lm.mask_id, dtype=torch.long, device=dev) if x_init is None else x_init.clone()
    f64 = dict(dtype=torch.float64, device=dev)
    log_q_tok, log_q_pos, log_r_pos = torch.zeros(R, **f64), torch.zeros(R, **f64), torch.zeros(R, **f64)
    reveal_step = torch.full((R, Lb), -1, dtype=torch.long, device=dev)
    log_q_naive, nfe, first = None, 0, None
    S = cfg.steps
    sched = num_transfer(int((x == lm.mask_id).sum(-1).max()), S) if cfg.position_rule == "plackett_luce" else None
    ts = torch.linspace(1.0, cfg.t_eps, S + 1, dtype=torch.float64).tolist()
    for k in range(S):
        masked = x == lm.mask_id
        if not masked.any():
            break
        if sched is not None and sched[k] == 0:
            continue
        logp = transform(lm.draft_logprobs(x), cfg.temperature, cfg.top_p)
        nfe += 1
        if want_naive and first is None:
            first = logp  # all positions masked at the first call
        tok = sample(logp, gen)
        lp_tok = gather(logp, tok).double()
        if sched is None:  # ancestral: independent Bernoulli reveals
            a_t = alpha(ts[k], cfg.noise_eps)
            a_s = 1.0 if k == S - 1 else alpha(ts[k + 1], cfg.noise_eps)
            d = (a_s - a_t) / (1.0 - a_t)
            u = torch.rand(R, Lb, generator=gen, device=dev)
            reveal = masked & (u < d)
            lp_pos = torch.where(reveal, math.log(d) if d > 0 else -math.inf,
                                 math.log1p(-d) if d < 1 else -math.inf)
            lp_pos = torch.where(masked, lp_pos, torch.zeros_like(lp_pos)).double().sum(-1)
            log_q_pos += lp_pos
            log_r_pos += lp_pos  # r = the same position process: cancels in the weight
        else:  # Plackett-Luce: n_k positions in order by Gumbel-top-k on confidence
            n_k = min(sched[k], int(masked.sum(-1).min()))
            score = (logp.max(-1).values / cfg.pl_tau).double().masked_fill(~masked, -math.inf)
            u = torch.rand(R, Lb, generator=gen, device=dev, dtype=torch.float64).clamp_(1e-300, 1.0)
            order = (score - torch.log(-torch.log(u))).topk(n_k, dim=-1).indices  # (R, n_k)
            remaining = score.clone()
            m = masked.sum(-1).double()
            for j in range(n_k):
                sel = order[:, j]
                log_q_pos += remaining.gather(1, sel[:, None])[:, 0] - torch.logsumexp(remaining, dim=-1)
                log_r_pos -= torch.log(m - j)
                remaining.scatter_(1, sel[:, None], -math.inf)
            reveal = torch.zeros_like(masked).scatter_(1, order, True)
        log_q_tok += torch.where(reveal, lp_tok, torch.zeros_like(lp_tok)).sum(-1)
        x = torch.where(reveal, tok, x)
        reveal_step = torch.where(reveal, torch.full_like(reveal_step, k), reveal_step)
    assert not (x == lm.mask_id).any(), "drafting ended with masked positions"
    if want_naive:
        lp_first = gather(first, x).double()
        if x_init is not None:
            lp_first = torch.where(x_init == lm.mask_id, lp_first, torch.zeros_like(lp_first))
        log_q_naive = lp_first.sum(-1)
    return Draft(x, log_q_tok, log_q_pos, log_r_pos, log_q_naive, reveal_step, nfe)


def log_weight(draft: Draft, log_p_target: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "naive":
        return log_p_target - draft.log_q_naive
    return log_p_target + draft.log_r_pos - draft.log_q_pos - draft.log_q_tok


# --------------------------------------------------------------------------
# selection among K candidates
# --------------------------------------------------------------------------
def select(logw: torch.Tensor, how: str, log_p_target: torch.Tensor | None = None, gen=None):
    """logw (N, K) -> chosen index (N,), stats dict of per-row tensors."""
    N, K = logw.shape
    finite = torch.isfinite(logw)
    degenerate = ~finite.any(-1)
    lw = torch.where(degenerate[:, None], torch.zeros_like(logw), logw)
    w = torch.softmax(lw, dim=-1)
    stats = {"ess_frac": (1.0 / (w ** 2).sum(-1)) / K, "max_w": w.max(-1).values,
             "logw_sd": torch.where(finite, lw, torch.nan).std(-1) if K > 1 else torch.zeros(N, device=lw.device),
             "degenerate": degenerate.double()}
    if how == "snis":
        u = torch.rand(N, 1, generator=gen, device=lw.device, dtype=w.dtype)
        idx = (w.cumsum(-1) < u).sum(-1).clamp(max=K - 1)
    elif how == "imh":
        idx = torch.zeros(N, dtype=torch.long, device=lw.device)
        acc = torch.zeros(N, dtype=torch.float64, device=lw.device)
        for k in range(1, K):
            cur = lw.gather(1, idx[:, None])[:, 0]
            log_u = torch.log(torch.rand(N, generator=gen, device=lw.device, dtype=torch.float64))
            ok = log_u < (lw[:, k] - cur)
            idx = torch.where(ok, torch.full_like(idx, k), idx)
            acc += ok.double()
        stats["accept_rate"] = acc / max(K - 1, 1)
    elif how == "argmax_ar":
        idx = log_p_target.argmax(-1)
    elif how == "none":
        idx = torch.zeros(N, dtype=torch.long, device=lw.device)
    else:
        raise ValueError(how)
    return idx, stats


# --------------------------------------------------------------------------
# S2D2 (token-level self-speculation), re-implemented on the same network
# --------------------------------------------------------------------------
def first_mask_span(masked: torch.Tensor) -> torch.Tensor:
    """(R, L) bool -> (R, L) bool marking the first contiguous run of masked positions."""
    started = masked.cumsum(-1) > 0
    broken = (started & ~masked).cumsum(-1) > 0
    return masked & ~broken


def s2d2_block(lm: BlockLM, cfg: SamplerConfig, gen=None, x_init=None) -> tuple[torch.Tensor, dict]:
    """As the reference: the verifier uses the drafter's temperature / top-p."""
    R, Lb, dev = lm.rows, cfg.block_size, lm.device
    x = torch.full((R, Lb), lm.mask_id, dtype=torch.long, device=dev) if x_init is None else x_init.clone()
    sched = num_transfer(int((x == lm.mask_id).sum(-1).max()), cfg.steps)
    nfe, accepted, proposed, verified_steps = 0, 0, 0, 0
    for k in range(Lb):  # at most Lb steps; each step reveals >= 1 token per row
        masked = x == lm.mask_id
        if not masked.any():
            break
        budget = sched[k] if k < len(sched) else 1
        logp = transform(lm.draft_logprobs(x), cfg.temperature, cfg.top_p)
        nfe += 1
        draft = sample(logp, gen)
        lp_draft = gather(logp, draft)
        span = first_mask_span(masked)
        span = span & (span.sum(-1, keepdim=True) >= cfg.s2d2_min_span)  # per-row routing
        reveal = torch.zeros_like(masked)
        new = x.clone()
        if span.any():
            filled = torch.where(masked, draft, x)
            logq = transform(lm.ar_logprobs(filled), cfg.temperature, cfg.top_p)
            nfe += 1
            verified_steps += 1
            ratio = (gather(logq, draft) - lp_draft).exp().clamp(max=1.0)
            ok = torch.rand(R, Lb, generator=gen, device=dev) < ratio
            rej = span & ~ok
            first_rej = rej & (rej.cumsum(-1) == 1)
            acc = span & ((rej.cumsum(-1)) == 0)  # span positions before the first rejection
            reveal |= acc | first_rej
            new = torch.where(acc, draft, new)
            if first_rej.any():  # residual resample from (p_AR - p_draft)+, fallback p_AR
                resid = (logq.exp() - logp.exp()).clamp(min=0)
                z = resid.sum(-1, keepdim=True)
                resid = torch.where(z > 0, resid / z.clamp(min=1e-30), logq.exp())
                res_tok = sample(torch.log(resid), gen)
                new = torch.where(first_rej, res_tok, new)
            accepted += int(acc.sum())
            proposed += int((acc | first_rej).sum())
        # top up to the step budget by draft confidence among the remaining masked positions
        need = (budget - reveal.sum(-1)).clamp(min=0)
        conf = lp_draft.masked_fill(~(masked & ~reveal), -math.inf)
        rank = conf.argsort(-1, descending=True).argsort(-1)
        extra = (rank < need[:, None]) & masked & ~reveal
        new = torch.where(extra, draft, new)
        reveal |= extra
        x = torch.where(reveal, new, x)
    assert not (x == lm.mask_id).any()
    return x, {"nfe": nfe, "accepted": accepted, "proposed": proposed, "verified_steps": verified_steps}


# --------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------
@dataclass
class GenStats:
    nfe: int = 0  # sequential forward calls (all models)
    query_tokens: int = 0  # rows x query tokens over all calls (compute proxy)
    seconds: float = 0.0
    blocks: list = field(default_factory=list)  # per-block diagnostics (means over samples)


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def generate(drafter: BlockLM, cfg: SamplerConfig, n: int, seq_len: int, target: BlockLM | None = None,
             gen=None) -> tuple[torch.Tensor, GenStats]:
    """Generate n sequences of seq_len tokens. ``target`` (selfcorr/s2d2) defaults to the drafter
    (self-correction); pass another BlockLM for an external AR target."""
    cfg.validate()
    dev = drafter.device
    if cfg.method in ("s2d2", "block", "ar") and target is not None and target is not drafter:
        raise ValueError(f"--target is only used by selfcorr, not {cfg.method}")
    lms = [drafter] if target is None or target is drafter else [drafter, target]
    target = target or drafter
    for lm in lms:
        lm.reset_counters()
    stats = GenStats()
    _sync(dev)
    t0 = time.perf_counter()
    if cfg.method == "ar":
        out = _generate_ar(drafter, cfg, n, seq_len, gen)
    else:
        if seq_len % cfg.block_size:
            raise ValueError("seq_len must be a multiple of block_size")
        K = cfg.K if cfg.method == "selfcorr" else 1
        for lm in lms:
            lm.reset(n * K)
        out = torch.empty(n, seq_len, dtype=torch.long, device=dev)
        for b in range(seq_len // cfg.block_size):
            sl = slice(b * cfg.block_size, (b + 1) * cfg.block_size)
            x_init = None
            if b == 0:  # position 0 is BOS (every data block starts with it), as BD3-LM's sampler
                x_init = torch.full((n * K, cfg.block_size), drafter.mask_id, dtype=torch.long, device=dev)
                x_init[:, 0] = drafter.bos_id
            if cfg.method == "s2d2":
                chosen, info = s2d2_block(drafter, cfg, gen, x_init)
            else:
                chosen, info = _selfcorr_block(drafter, target, cfg, n, K, gen, x_init)
            out[:, sl] = chosen
            rep = chosen.repeat_interleave(K, dim=0)
            for lm in lms:
                lm.commit(rep)
            stats.blocks.append(info)
    _sync(dev)
    stats.seconds = time.perf_counter() - t0
    stats.nfe = sum(lm.nfe for lm in lms)
    stats.query_tokens = sum(lm.query_tokens for lm in lms)
    return out, stats


def _selfcorr_block(drafter, target, cfg, n, K, gen, x_init=None):
    want_naive = cfg.weight == "naive"
    d = draft_block(drafter, cfg, gen, want_naive=want_naive, x_init=x_init)
    info = {"draft_nfe": d.nfe, "log_q_tok": float(d.log_q_tok.mean())}
    if cfg.method == "block" or cfg.select == "none":
        return d.tokens.view(n, K, -1)[:, 0], info
    lp_t = gather(transform(target.ar_logprobs(d.tokens), cfg.target_temperature, cfg.target_top_p),
                  d.tokens).double()
    if x_init is not None:  # fixed context tokens are conditioned on, not part of the target block
        lp_t = torch.where(x_init == drafter.mask_id, lp_t, torch.zeros_like(lp_t))
    log_p = lp_t.sum(-1)
    logw = log_weight(d, log_p, cfg.weight).view(n, K)
    idx, st = select(logw, cfg.select, log_p.view(n, K), gen)
    chosen = d.tokens.view(n, K, -1)[torch.arange(n, device=idx.device), idx]
    info.update({k: float(v.double().nanmean()) for k, v in st.items()})
    info["log_p_ar_chosen"] = float(log_p.view(n, K).gather(1, idx[:, None]).mean())
    info["log_p_ar_mean"] = float(log_p.mean())
    return chosen, info


def _generate_ar(lm: BlockLM, cfg: SamplerConfig, n: int, seq_len: int, gen) -> torch.Tensor:
    lm.reset(n)
    out = torch.empty(n, seq_len, dtype=torch.long, device=lm.device)
    out[:, 0] = lm.bos_id  # every method starts from BOS at position 0 (data blocks start with it)
    lm.commit(out[:, :1])
    for i in range(1, seq_len):
        tok = sample(transform(lm.next_logprobs(), cfg.temperature, cfg.top_p), gen)
        out[:, i] = tok
        lm.commit(tok[:, None])
    return out


# --------------------------------------------------------------------------
# scoring sequences with an AR mode (sample NLL, data perplexity)
# --------------------------------------------------------------------------
@torch.no_grad()
def ar_nll(lm: BlockLM, tokens: torch.Tensor, chunk: int = 16, skip_first: bool = True,
           batch: int = 16) -> dict:
    """Per-token NLL (nats) of tokens (N, L) under lm's AR mode, scored chunk by chunk with the KV
    cache, ``batch`` rows at a time. Position 0 (BOS in data) is skipped by default."""
    N, L = tokens.shape
    rows = []
    for r in range(0, N, batch):
        tb = tokens[r:r + batch]
        lm.reset(tb.shape[0])
        lps = []
        for s in range(0, L, chunk):
            x = tb[:, s:s + chunk].to(lm.device)
            lps.append(gather(lm.ar_logprobs(x), x).double().cpu())
            lm.commit(x)
        rows.append(torch.cat(lps, 1))
    lp = torch.cat(rows, 0)
    if skip_first:
        lp = lp[:, 1:]
    nll = -lp.mean()
    return {"nll": float(nll), "ppl": float(nll.exp()), "tokens": int(lp.numel())}


def config_dict(cfg: SamplerConfig) -> dict:
    return asdict(cfg)
