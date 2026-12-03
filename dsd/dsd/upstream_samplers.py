"""Batched ports of the upstream samplers used for the published OpenWebText
numbers: MDLM ancestral sampling and ReMDM (``kuleshov-group/remdm``
``diffusion.py::_sample`` / ``_ddpm_caching_update``) and ProSeCo
(``kuleshov-group/proseco`` ``diffusion.py::_diffusion_sample`` /
``_corrector_denoise`` / ``_ddpm_denoise``). They run on an
``upstream_ckpt.UpstreamDenoiser``.

These exist to reproduce published numbers, so they follow the upstream code,
including its quirks, and not the cleaner conventions of ``dsd.mdlm`` /
``dsd.remdm`` (exact-NFE grids, no caching, float64 throughout):

* Time grid: ``steps`` steps on ``linspace(1, 1e-5, steps + 1)``.
* MDLM / ReMDM: masking probability at time t is ``t`` itself. After the last
  step one more network call replaces every remaining mask by the argmax
  ("noise removal").
* ProSeCo: masking probability is ``(1 - 1e-3) t`` (the log-linear schedule);
  no noise-removal call, so a sample can keep a mask with probability about
  ``1e-5 * L`` (it decodes to ``[PAD]``).
* Nucleus sampling in upstream's precision and tensor shape
  (``precision="upstream"``; the bf16 cumulative sum depends on the number of
  rows in the call, see ``cumsum_upstream_shape``). The
  network runs under bf16 autocast and returns bf16 logits. ReMDM normalises
  them, exponentiates, sorts and takes the cumulative sum **in bf16**; only the
  final categorical draw is in float64. A bf16 cumulative sum cannot resolve
  small increments, so on flat distributions it stalls below p and little or
  nothing is cut: "nucleus p = 0.9" in the published MDLM / ReMDM rows is
  weaker than a true 0.9 nucleus. ProSeCo's denoiser takes the log-softmax in
  bf16 and then converts to float64; its corrector converts the bf16 logits to
  float64 first. ``precision="exact"`` does everything in float64 instead.
* Caching: upstream reuses the network output while a sample is unchanged, so
  the number of network calls is below ``steps``. Here each row of the batch
  keeps its own cache; ``stats["nfe"]`` is the per-sample number of calls
  upstream would make at batch size 1 (its evaluation setting).

Deviations, all in the interest of batching (the per-token distributions are
the ones upstream samples from):

1. Upstream draws every position from the full categorical over
   ``vocabulary + mask`` at each step. Here the stay / unmask / remask
   decision is drawn first and a token is sampled only for positions that
   unmask. The decision uses the nominal probabilities, i.e. it treats the
   nucleus-renormalised token probabilities as summing to exactly one; in
   upstream's low precision they sum to one only within about a percent.
2. ProSeCo: on the rare iteration where a sample does not change at all,
   upstream re-applies the nucleus filter to an already filtered cached
   distribution. Here the filter is applied once.
3. ReMDM-conf and the predictor-corrector baselines (FB, DFM) are not ported.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .upstream_ckpt import NEG_INFINITY, UpstreamDenoiser

METHODS = ("mdlm", "remdm-cap", "remdm-rescale", "remdm-loop", "proseco")
NOISE_EPS = 1e-3  # log-linear schedule (ProSeCo's masking probability)


@dataclass(frozen=True)
class SamplerSpec:
    method: str = "mdlm"
    steps: int = 128
    nucleus_p: float = 0.9
    eta: float = 0.0  # ReMDM remasking strength
    t_on: float = 0.55  # ReMDM-loop
    t_off: float = 0.05
    alpha_on: float = 0.9
    corrector_steps: int = 3  # ProSeCo: S
    corrector_top_k: int = 100
    corrector_every: int = 1
    corrector_start_iter: int = 0
    precision: str = "upstream"  # upstream | exact | upstream-seq (MDLM / ReMDM only)
    eps: float = 1e-5

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.precision not in ("upstream", "exact", "upstream-seq"):
            raise ValueError("precision must be 'upstream', 'exact' or 'upstream-seq'")
        if self.steps < 1:
            raise ValueError("steps must be at least 1")

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# token distributions
# --------------------------------------------------------------------------
def sequential_cumsum(sp: torch.Tensor, block: int = 64) -> torch.Tensor:
    """Running sum along the last dimension accumulated one element at a time
    in the dtype of ``sp`` (rows sorted in descending order). In bf16 the sum
    stops growing once the next element is below half a unit in the last
    place; from there on the row is constant, so the loop ends when a whole
    block of columns changes no row."""
    out = torch.empty_like(sp)
    r = torch.zeros_like(sp[:, 0])
    j, n = 0, sp.shape[-1]
    while j < n:
        start = r
        for c in range(j, min(j + block, n)):
            r = r + sp[:, c]
            out[:, c] = r
        j = min(j + block, n)
        if bool((r == start).all()):
            out[:, j:] = r[:, None]
            break
    return out


UPSTREAM_ROWS = 1024  # upstream filters one whole sequence per call: a (1, 1024, V) tensor


def cumsum_upstream_shape(sp: torch.Tensor, rows: int = UPSTREAM_ROWS) -> torch.Tensor:
    """``torch.cumsum`` over the last dimension, evaluated on a tensor of the
    shape upstream evaluates it on, (1, ``rows``, V).

    In bf16 the result of the CUDA cumulative sum depends on how many rows
    the call has (``scripts/diag_bf16_nucleus.py``: calls of up to 512 rows
    and calls of 1024 or more rows give different sums for the same row), so
    the size of the nucleus depends on it too. Padding to upstream's shape
    makes the filter independent of our batch size and equal to upstream's."""
    out = torch.empty_like(sp)
    for lo in range(0, sp.shape[0], rows):
        part = sp[lo: lo + rows]
        if part.shape[0] < rows:
            pad = part[:1].expand(rows - part.shape[0], -1)
            out[lo: lo + rows] = torch.cumsum(torch.cat([part, pad])[None], dim=-1)[0, : part.shape[0]]
        else:
            out[lo: lo + rows] = torch.cumsum(part[None], dim=-1)[0]
    return out


def nucleus_sorted(p: torch.Tensor, top_p: float, sequential: bool = False,
                   upstream_shape: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream's nucleus filter in the dtype of ``p`` (rows of probabilities).

    Returns (probabilities sorted in descending order with everything outside
    the nucleus zeroed and the rest renormalised, the sort indices).
    ``upstream_shape`` evaluates the cumulative sum on upstream's tensor shape
    (see ``cumsum_upstream_shape``; it matters in bf16 only). ``sequential``
    replaces it by an element-by-element running sum in the same dtype (a
    diagnostic for low-precision behaviour)."""
    sp, idx = torch.sort(p, descending=True, dim=-1)
    if top_p < 1:
        cum = (sequential_cumsum(sp) if sequential else
               cumsum_upstream_shape(sp) if upstream_shape else torch.cumsum(sp, dim=-1))
        keep = cum <= top_p
        keep[..., 0] = True
        sp = sp * keep
        sp = sp / sp.sum(dim=-1, keepdim=True)
    return sp, idx


def token_probs(logits: torch.Tensor, mask_id: int, kind: str) -> torch.Tensor:
    """Rows of raw logits (M, V) -> probabilities, in the precision upstream uses.

    kind  remdm      logits - logsumexp and exp in the logits' dtype (bf16 on GPU)
          proseco    log_softmax in the logits' dtype, then float64 exp
          corrector  float64 log_softmax of the logits (also ``exact``)
    """
    lg = logits.clone()
    lg[:, mask_id] += NEG_INFINITY
    if kind == "remdm":
        return (lg - torch.logsumexp(lg, dim=-1, keepdim=True)).exp()
    if kind == "proseco":
        return torch.log_softmax(lg, dim=-1).to(torch.float64).exp()
    if kind in ("corrector", "exact"):
        return torch.log_softmax(lg.to(torch.float64), dim=-1).exp()
    raise ValueError(kind)


def sample_tokens(logits: torch.Tensor, mask_id: int, top_p: float, kind: str,
                  generator: torch.Generator | None = None, chunk: int = 1024) -> torch.Tensor:
    """One token per row of raw logits, from the nucleus-filtered distribution.
    ``kind="remdm-seq"`` is ``remdm`` with the sequential running sum."""
    out = torch.empty(logits.shape[0], dtype=torch.int64, device=logits.device)
    seq = kind == "remdm-seq"
    kind = "remdm" if seq else kind
    for lo in range(0, logits.shape[0], chunk):
        sp, idx = nucleus_sorted(token_probs(logits[lo: lo + chunk], mask_id, kind), top_p, seq,
                                 upstream_shape=kind == "remdm")
        j = torch.multinomial(sp.to(torch.float64), 1, generator=generator)
        out[lo: lo + chunk] = idx.gather(1, j).squeeze(1)
    return out


def top_prob(logits: torch.Tensor, mask_id: int, top_p: float, kind: str, chunk: int = 1024) -> torch.Tensor:
    """Nucleus-renormalised probability of the argmax token, per row (float64)."""
    out = torch.empty(logits.shape[0], dtype=torch.float64, device=logits.device)
    for lo in range(0, logits.shape[0], chunk):
        sp, _ = nucleus_sorted(token_probs(logits[lo: lo + chunk], mask_id, kind), top_p)
        out[lo: lo + chunk] = sp[:, 0].to(torch.float64)
    return out


def exact_top_prob(logits: torch.Tensor, mask_id: int, top_p: float, chunk: int = 2048, k: int = 64) -> torch.Tensor:
    """``top_prob(..., kind="corrector")`` without a full sort where possible:
    if the ``k`` largest probabilities already exceed ``top_p`` the nucleus
    lies inside them; only the other rows are sorted completely."""
    out = torch.empty(logits.shape[0], dtype=torch.float64, device=logits.device)
    for lo in range(0, logits.shape[0], chunk):
        p = token_probs(logits[lo: lo + chunk], mask_id, "corrector")
        tk = p.topk(min(k, p.shape[-1]), dim=-1).values
        cum = torch.cumsum(tk, dim=-1)
        keep = cum <= top_p
        keep[:, 0] = True
        if top_p >= 1:
            out[lo: lo + chunk] = tk[:, 0]
            continue
        res = tk[:, 0] / (tk * keep).sum(-1)
        rest = (cum[:, -1] <= top_p).nonzero(as_tuple=True)[0]
        if rest.numel():
            res[rest] = nucleus_sorted(p[rest], top_p)[0][:, 0]
        out[lo: lo + chunk] = res
    return out


def select_top_k_changes(logits: torch.Tensor, diff: torch.Tensor, k: int, mask_id: int, top_p: float,
                         chunk: int = 4096) -> torch.Tensor:
    """ProSeCo's ``select_top_k``: of the positions whose corrector argmax
    differs from the current token (``diff``, (R, L)), the ``k`` with the
    largest nucleus-renormalised argmax probability, per sequence.

    ``logits`` (R, L, V) are the corrector's raw logits. The confidence is
    c = p1 / (mass of the nucleus), in float64, which needs a sort of the
    vocabulary. To keep that off the common path: sequences with at most
    ``k`` differing positions take all of them; for the others, bounds
    p1 / top_p <= c <= min(1, p1 / (top_p - p1)) from a float32 softmax decide
    every position that cannot be on the boundary of the top k, and only the
    undecided ones get the exact value. The selected set is the exact one
    (up to ties, which upstream's unstable sort does not define either)."""
    R, L = diff.shape
    dev = diff.device
    n = diff.sum(1)
    take = diff & (n <= k)[:, None]
    hard = diff & (n > k)[:, None]
    if not hard.any():
        return take
    bi, li = hard.nonzero(as_tuple=True)
    p1 = torch.empty(bi.numel(), dtype=torch.float64, device=dev)
    for lo in range(0, bi.numel(), chunk):
        lg = logits[bi[lo: lo + chunk], li[lo: lo + chunk]].float()
        lg[:, mask_id] += NEG_INFINITY
        p1[lo: lo + chunk] = (lg.max(dim=-1).values - torch.logsumexp(lg, dim=-1)).double().exp()
    if top_p < 1:
        c_lo = torch.where(p1 > top_p, torch.ones_like(p1), p1 / top_p) * (1 - 1e-5)
        c_hi = torch.where(p1 >= top_p / 2, torch.ones_like(p1), p1 / (top_p - p1).clamp(min=1e-12))
        c_hi = (c_hi * (1 + 1e-5)).clamp(max=1.0)
        lo_d = torch.full((R, L), -float("inf"), dtype=torch.float64, device=dev)
        hi_d = lo_d.clone()
        lo_d[bi, li], hi_d[bi, li] = c_lo, c_hi
        b_lo = lo_d.topk(k, dim=1).values[:, -1]
        b_hi = hi_d.topk(k, dim=1).values[:, -1]
        amb = (c_hi >= b_lo[bi]) & (c_lo <= b_hi[bi])
        value = torch.where(c_lo > b_hi[bi], c_lo, c_hi)  # decided positions: any value on the right side
        a = amb.nonzero(as_tuple=True)[0]
        if a.numel():
            value[a] = exact_top_prob(_gather_rows(logits, bi[a], li[a], chunk), mask_id, top_p)
    else:
        value = p1
    dense = torch.full((R, L), -float("inf"), dtype=torch.float64, device=dev)
    dense[bi, li] = value
    val, pos = dense.topk(k, dim=1)
    sel = torch.zeros_like(diff)
    sel.scatter_(1, pos, val > -float("inf"))
    return take | (sel & hard)


class _gather_rows:
    """Lazy ``logits[b, l]`` (M, V): sliced by row range, gathered on demand,
    so that a long list of positions is never materialised at once."""

    def __init__(self, logits, b, l, chunk):
        self.logits, self.b, self.l = logits, b, l
        self.shape = (b.numel(), logits.shape[-1])
        self.device = logits.device

    def __getitem__(self, s):
        return self.logits[self.b[s], self.l[s]]


def argmax_token(logits: torch.Tensor, mask_id: int) -> torch.Tensor:
    """argmax over the real tokens (the mask logit is excluded)."""
    if mask_id == logits.shape[-1] - 1:
        return logits[..., :mask_id].argmax(dim=-1)
    lg = logits.clone()
    lg[..., mask_id] = -float("inf")
    return lg.argmax(dim=-1)


class _Cache:
    """Per-row cache of the network output for the current sequence."""

    def __init__(self, model: UpstreamDenoiser, batch: int, seq_len: int, amp: bool, fwd_batch: int):
        self.model, self.amp, self.fwd_batch = model, amp, fwd_batch
        self.logits = None
        self.shape = (batch, seq_len)
        self.calls = torch.zeros(batch, dtype=torch.int64, device=model.device)
        self.row_forwards = 0

    def refresh(self, x: torch.Tensor, rows: torch.Tensor) -> None:
        """Run the network on ``x[rows]`` and store the result."""
        if rows.numel() == 0:
            return
        for lo in range(0, rows.numel(), self.fwd_batch):
            r = rows[lo: lo + self.fwd_batch]
            lg = self.model.logits(x[r], self.amp)
            if self.logits is None:
                self.logits = torch.empty(*self.shape, lg.shape[-1], dtype=lg.dtype, device=lg.device)
            self.logits[r] = lg
        self.calls[rows] += 1
        self.row_forwards += int(rows.numel())


def _rand(shape, generator, device) -> torch.Tensor:
    return torch.rand(shape, generator=generator, device=device, dtype=torch.float64)


# --------------------------------------------------------------------------
# MDLM / ReMDM
# --------------------------------------------------------------------------
def remdm_step_probs(spec: SamplerSpec, t: float, dt: float) -> tuple[float, float]:
    """(probability that a masked position is unmasked, probability that an
    unmasked position is remasked) for the step starting at time ``t``."""
    s = t - dt
    if spec.method == "mdlm":
        return (t - s) / t, 0.0
    if spec.method == "remdm-loop":
        a_on = spec.alpha_on
        if t > spec.t_on:
            m_t = 1 - (1 - t) * a_on / (1 - spec.t_on)
            m_s = 1 - (1 - t + dt) * a_on / (1 - spec.t_on)
            return (m_t - m_s) / m_t, 0.0
        if t <= spec.t_off:
            m_t = t * (1 - a_on) / spec.t_off
            m_s = (t - dt) * (1 - a_on) / spec.t_off
            return (m_t - m_s) / m_t, 0.0
        sigma = spec.eta  # alpha held at alpha_on
        return (a_on - (1 - sigma) * a_on) / (1 - a_on), sigma
    alpha_t, alpha_s = 1 - t, 1 - s
    if spec.method == "remdm-cap":
        sigma = min(spec.eta, (1 - alpha_s) / alpha_t) if alpha_t > 0 else spec.eta
    else:  # remdm-rescale
        sigma = spec.eta * (min(1.0, (1 - alpha_s) / alpha_t) if alpha_t > 0 else 1.0)
    return (alpha_s - (1 - sigma) * alpha_t) / (1 - alpha_t), sigma


@torch.no_grad()
def sample_remdm(model: UpstreamDenoiser, spec: SamplerSpec, batch: int, seq_len: int,
                 generator: torch.Generator | None = None, amp: bool = True,
                 fwd_batch: int = 64) -> tuple[torch.Tensor, dict]:
    dev, mask = model.device, model.mask_id
    kind = {"upstream": "remdm", "upstream-seq": "remdm-seq", "exact": "exact"}[spec.precision]
    x = torch.full((batch, seq_len), mask, dtype=torch.int64, device=dev)
    timesteps = torch.linspace(1, spec.eps, spec.steps + 1)  # float32, as upstream
    dt = (1 - spec.eps) / spec.steps
    cache = _Cache(model, batch, seq_len, amp, fwd_batch)
    stale = torch.ones(batch, dtype=torch.bool, device=dev)
    remasked = torch.zeros(batch, dtype=torch.int64, device=dev)
    for i in range(spec.steps):
        t = float(timesteps[i])
        cache.refresh(x, stale.nonzero(as_tuple=True)[0])
        p_unmask, p_remask = remdm_step_probs(spec, t, dt)
        is_mask = x == mask
        u = _rand(x.shape, generator, dev)
        unmask = is_mask & (u < p_unmask)
        new = x.clone()
        b, l = unmask.nonzero(as_tuple=True)
        if b.numel():
            new[b, l] = sample_tokens(cache.logits[b, l], mask, spec.nucleus_p, kind, generator)
        if p_remask > 0:
            remask = ~is_mask & (u < p_remask)
            new[remask] = mask
            remasked += remask.sum(1)
        stale = (new != x).any(dim=1)
        x = new
    # noise removal: one more call, argmax at the remaining masks
    cache.refresh(x, stale.nonzero(as_tuple=True)[0])
    nfe = cache.calls.clone()
    nfe[~stale] += 1  # upstream calls the network here even when the sample is unchanged
    left = x == mask
    b, l = left.nonzero(as_tuple=True)
    if b.numel():
        x[b, l] = argmax_token(cache.logits[b, l], mask)
    stats = {"nfe": nfe.cpu(), "remasked": remasked.cpu(), "noise_removal_tokens": left.sum(1).cpu(),
             "row_forwards": cache.row_forwards}
    return x, stats


# --------------------------------------------------------------------------
# ProSeCo
# --------------------------------------------------------------------------
@torch.no_grad()
def sample_proseco(model: UpstreamDenoiser, spec: SamplerSpec, batch: int, seq_len: int,
                   generator: torch.Generator | None = None, amp: bool = True,
                   fwd_batch: int = 64) -> tuple[torch.Tensor, dict]:
    dev, mask = model.device, model.mask_id
    exact = spec.precision == "exact"
    x = torch.full((batch, seq_len), mask, dtype=torch.int64, device=dev)
    timesteps = torch.linspace(1, spec.eps, spec.steps + 1)
    dt = (1 - spec.eps) / spec.steps
    den = _Cache(model, batch, seq_len, amp, fwd_batch)  # what upstream calls ``cache``
    cor = _Cache(model, batch, seq_len, amp, fwd_batch)
    den_is_denoiser = torch.ones(batch, dtype=torch.bool, device=dev)  # False: holds corrector logits
    stale = torch.ones(batch, dtype=torch.bool, device=dev)
    corrected = torch.zeros(batch, dtype=torch.int64, device=dev)
    rows_all = torch.arange(batch, device=dev)
    for i in range(spec.steps):
        t = float(timesteps[i])
        m_t, m_s = (1 - NOISE_EPS) * t, (1 - NOISE_EPS) * (t - dt)
        r = stale.nonzero(as_tuple=True)[0]
        den.refresh(x, r)
        den_is_denoiser[r] = True
        run_corrector = (spec.corrector_steps > 0 and (i + 1) % spec.corrector_every == 0
                         and (i + 1) >= spec.corrector_start_iter)
        if run_corrector:
            # corrector input: the denoiser's argmax everywhere (SUBS copies unmasked tokens)
            am = argmax_token(den.logits, mask)
            cx = torch.where(den_is_denoiser[:, None] & (x != mask), x, am)
            cstale = torch.ones(batch, dtype=torch.bool, device=dev)
            for _ in range(spec.corrector_steps):
                r = cstale.nonzero(as_tuple=True)[0]
                if r.numel() == 0:
                    break
                cor.refresh(cx, r)
                clog = cor.logits if r.numel() == batch else cor.logits[r]
                am_c = argmax_token(clog, mask)
                cur = cx[r]
                take = select_top_k_changes(clog, am_c != cur, min(spec.corrector_top_k, seq_len), mask,
                                            spec.nucleus_p)
                new = torch.where(take, am_c, cur)
                cstale[r] = (new != cur).any(dim=1)
                corrected[r] += take.sum(1)
                cx[r] = new
            x = torch.where(x != mask, cx, x)
            src, kind = cor.logits, "corrector"
        else:
            src, kind = den.logits, ("exact" if exact else "proseco")
        is_mask = x == mask
        unmask = is_mask & (_rand(x.shape, generator, dev) < (m_t - m_s) / m_t)
        new = x.clone()
        b, l = unmask.nonzero(as_tuple=True)
        if b.numel():
            new[b, l] = sample_tokens(src[b, l], mask, spec.nucleus_p, kind, generator)
        stale = (new != x).any(dim=1)
        if run_corrector:
            keep = rows_all[~stale]  # upstream keeps the corrector's output as the cache
            if keep.numel():
                den.logits[keep] = cor.logits[keep]
                den_is_denoiser[keep] = False
        x = new
    stats = {"nfe": (den.calls + cor.calls).cpu(), "denoiser_nfe": den.calls.cpu(),
             "corrector_nfe": cor.calls.cpu(), "corrected": corrected.cpu(),
             "masks_left": (x == mask).sum(1).cpu(), "row_forwards": den.row_forwards + cor.row_forwards}
    return x, stats


def sample(model: UpstreamDenoiser, spec: SamplerSpec, batch: int, seq_len: int,
           generator: torch.Generator | None = None, amp: bool = True, fwd_batch: int = 64):
    fn = sample_proseco if spec.method == "proseco" else sample_remdm
    return fn(model, spec, batch, seq_len, generator, amp, fwd_batch)
