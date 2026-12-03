"""Sampling the teacher-draft arms (``dsd.teacher_draft``) under the published
OpenWebText protocol, so their rows sit beside the released checkpoints'
(``dsd.upstream_samplers``, ``scripts/eval_owt.py``; notes in
``docs/owt_arm_eval.md``).

Arms
----
``mdlm`` (the matched control) is not sampled here: ``as_upstream`` wraps its
backbone in an ``UpstreamDenoiser`` and it goes through the very functions
that sample the released MDLM checkpoint (``upstream_samplers.sample``).

``visible`` / ``hidden`` use ``sample_draft``, which keeps upstream's
conventions wherever the draft process has a counterpart:

* Time grid: ``steps`` steps on ``linspace(1, eps, steps + 1)``, eps = 1e-5.
* In the step t -> s = t - dt, from one network call, in parallel:
  a mask becomes a draft with probability ``1 - (s/t)^2`` (its value drawn
  from the proposal read at the mask; the two-jump mask -> final mass is
  folded in, so every token is reviewed), and a draft becomes final with
  probability ``dt / t`` (its value drawn from the review read at the draft).
* After the last step one more call finishes the sample, as upstream's noise
  removal does: every remaining draft is reviewed and takes the argmax; a
  mask that is still left (probability about (eps / dt)^2 per position) takes
  the proposal's argmax and is not reviewed.
* A step budget T therefore costs at most T + 1 network calls, the same as
  MDLM's T steps plus noise removal.
* Caching and call counting as upstream: the network is re-run only for the
  sequences that changed (stage or value), and ``stats["nfe"]`` is the
  per-sample number of calls. One call = one forward pass of the backbone on
  one sequence; the proposals and the reviews of a step read the same call.
* Token draws use ``upstream_samplers.sample_tokens`` itself, for proposals
  and reviews alike: ``precision="upstream"`` normalises, exponentiates,
  sorts and accumulates in the dtype of the logits (bf16 on GPU) on
  upstream's (1, 1024, V) tensor shape, and draws in float64;
  ``precision="exact"`` does it in float64. A review adds the learned
  ``copy_logit`` to the logit of the draft's own value before that filter
  (added in float32, then cast back to the logits' dtype).

Options that are not part of the protocol
-----------------------------------------
``ablation`` (diagnostics; the extra forward passes are reported in
``stats["ablation_forwards"]`` and are not part of ``nfe``):

    hide_others   each review is read from a forward pass in which the other
                  positions' drafts are shown as masks
    random_self   each review is read from a forward pass in which the
                  reviewed draft's own value is replaced by a uniformly
                  random token (the copy logit follows the replaced value)

The reviews of one sequence in one step are split into ``ablation_groups``
groups, one extra forward pass per group; within a group the reviewed drafts
see each other (``hide_others``) or each other's replaced values
(``random_self``). ``ablation_groups = 0`` gives every review its own pass
(exact, and as expensive as that sounds).

``redraft_eta > 0`` is a remasking analogue (ReMDM-cap style): in each step a
final token returns to the draft stage with probability
``sigma = min(eta, 2 s / (1 - t))``, keeping its value, and the draft -> final
probability becomes ``dt / t + sigma * alpha(t) / beta(t)``, which leaves the
sampler's stage marginals unchanged. A re-drafted token is reviewed again
later. Untuned and not used for any headline number.

Copy-process checkpoints (``model.cfg.process == "copy"``)
----------------------------------------------------------
``sample_draft`` dispatches to ``sample_copy``, which runs the reverse chain of
that process with the model's rates frozen at the start of each step, on the
same grid, with the same call counting, caching and finishing call:

* mask -> draft with probability ``1 - (s/t)^2``; the value is drawn from the
  proposal with probability ``c(t)`` and is a uniformly random token otherwise
  (the reverse of a re-noised draft; ``c`` and ``u = (1 - c) / V`` as in
  ``teacher_draft.copy_rows_loss``).
* a draft showing v, with p_v the probability the review (copy logit added,
  plain float32 softmax, no nucleus filter) gives to v: it is confirmed
  (final, same value) at rate ``p_v / (t (c + u))`` and re-drawn to another
  token at total rate ``(g / V) [ (V - 1) a + (1 - p_v) (k - 1) ]``,
  ``a = p_v / k + 1 - p_v``, ``k = 1 + c / u``: a uniformly random other token
  with weight ``(V - 1) a``, a token from the review without v (the protocol's
  nucleus draw) with weight ``(1 - p_v) (k - 1)``. Within a step each draft's
  own chain is simulated with the network output frozen: waiting times in
  log time are exponential with rate ``lambda t`` (exact when the rates scale
  as 1/t, which they do to first order), so a draft can be re-drawn and then
  confirmed in one step, up to ``copy_max_jumps`` jumps; a re-drawn draft's
  p_v is read from the same logits with the copy logit moved to its new
  value. Every draft needs p_v in every step it is a draft, so this sampler
  does more work per network call than ``sample_draft`` (p_v is cached with
  the network output).
* finishing call: a remaining draft runs its chain at t = eps until it is
  confirmed (or the jump limit; at g = 0 it keeps its value), a remaining
  mask takes the argmax of its proposal.

Statistics keep their names: ``reviews`` counts finalisations, ``changed`` counts re-draws (those of the
finishing call included), so ``changed / reviews`` is re-draws per finalised
token. ``redraft_eta`` returns final tokens to the draft stage as above and
multiplies the confirmation rate by ``(dt/t + sigma alpha/beta) / (dt/t)``
(a heuristic, untuned). ``review_temperature`` applies to p (0 = one-hot on
the argmax). Ablations are not implemented for this process.

``review_temperature`` (default 1 = the protocol) divides the review logits,
copy logit included, before the nucleus filter; 0 takes the argmax. It applies
to reviews only: proposals are always drawn at temperature 1.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .draft_state import DRAFT, FINAL, MASK, _one_minus_clean, self_renoise_rates
from .teacher_draft import TeacherDraft, TeacherDraftConfig, load_teacher_draft
from .upstream_ckpt import UpstreamDenoiser, load_upstream
from .upstream_samplers import _rand, argmax_token, sample_tokens

ABLATIONS = ("none", "hide_others", "random_self")


@dataclass(frozen=True)
class DraftSpec:
    steps: int = 128
    nucleus_p: float = 0.9
    precision: str = "upstream"  # upstream | exact
    eps: float = 1e-5
    ablation: str = "none"
    ablation_groups: int = 1  # extra forward passes per step and sequence; 0 = one per review
    redraft_eta: float = 0.0
    review_temperature: float = 1.0  # 0 = greedy review
    copy_max_jumps: int = 8  # copy process: jumps a draft may make within one step
    method: str = "draft"

    def __post_init__(self):
        if self.precision not in ("upstream", "exact"):
            raise ValueError("precision must be 'upstream' or 'exact'")
        if self.ablation not in ABLATIONS:
            raise ValueError(f"ablation must be one of {ABLATIONS}")
        if self.steps < 1:
            raise ValueError("steps must be at least 1")
        if self.ablation_groups < 0 or self.redraft_eta < 0:
            raise ValueError("ablation_groups and redraft_eta must be non-negative")
        if self.copy_max_jumps < 1:
            raise ValueError("copy_max_jumps must be at least 1")
        if self.review_temperature < 0:
            raise ValueError("review_temperature must be non-negative")

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def is_arm_checkpoint(path: str | Path) -> bool:
    """True for a checkpoint written by ``dsd.train_teacher_draft`` (a
    ``torch.save`` file whose ``model_cfg`` names an arm)."""
    path = Path(path)
    if not path.is_file() or path.suffix == ".safetensors":
        return False
    try:
        raw = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        return False
    return isinstance(raw, dict) and isinstance(raw.get("model_cfg"), dict) and "arm" in raw["model_cfg"]


def step0_arm(denoiser: UpstreamDenoiser, arm: str, seq_len: int = 1024, **overrides) -> TeacherDraft:
    """The arm as it is before any fine-tuning: the source MDLM's backbone
    with the new parameters at their initial values. ``overrides`` are extra
    TeacherDraftConfig fields (e.g. draft_source="copy", renoise_rate=2.0)."""
    cfg = TeacherDraftConfig(backbone=denoiser.backbone.cfg, mask_id=denoiser.mask_id, arm=arm, seq_len=seq_len,
                             **overrides)
    model = TeacherDraft(cfg)
    model.backbone = denoiser.backbone
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(denoiser.device)


def load_arm(ckpt: str | Path, device="cpu", step0: str | None = None, use_ema: bool = True,
             step0_overrides: dict | None = None) -> tuple[TeacherDraft | UpstreamDenoiser, dict]:
    """Load what ``ckpt`` holds for evaluation.

    * a training checkpoint of ``dsd.train_teacher_draft`` (``final.pt`` /
      ``last.pt``): the arm, EMA weights unless ``use_ema`` is false;
    * anything ``load_upstream`` reads (a released checkpoint): the
      ``UpstreamDenoiser``, or with ``step0="visible" | "hidden"`` that arm
      at step 0 built on it.

    Returns (model, info); ``info["arm"]`` is the arm name or None for a
    released checkpoint.
    """
    if is_arm_checkpoint(ckpt):
        if step0:
            raise ValueError("step0 applies to a released checkpoint, not to a trained arm")
        model, meta = load_teacher_draft(ckpt, device, use_ema)
        c = model.cfg
        info = {"path": str(ckpt), "arm": c.arm, "draft_source": None if c.arm == "mdlm" else c.draft_source,
                "rho": None if c.arm == "mdlm" else c.rho, "rho_dist": None if c.arm == "mdlm" else c.rho_dist,
                "renoise_rate": c.renoise_rate if c.is_copy else None,
                "renoise_source": c.renoise_source if c.is_copy else None, "step": meta.get("step"), "ema": bool(use_ema),
                "process": None if c.arm == "mdlm" else c.process, "renoise_g": c.renoise_g if c.process == "copy" else None,
                "params": model.num_params(), "mask_id": c.mask_id,
                "copy_logit": float(model.copy_logit) if hasattr(model, "copy_logit") else None,
                "gate_mean": float(model.gate.mean()) if hasattr(model, "gate") else None,
                "init_from": (meta.get("train_cfg") or {}).get("init_from")}
        return model, info
    den, info = load_upstream(ckpt, device)
    info["arm"] = None
    if step0:
        ov = step0_overrides or {}
        model = step0_arm(den, step0, **ov)
        info.update(arm=step0, step=0, draft_source=ov.get("draft_source"), rho=None, params=model.num_params(),
                    renoise_rate=ov.get("renoise_rate"), renoise_source=ov.get("renoise_source"))
        return model, info
    return den, info


def as_upstream(model: TeacherDraft) -> UpstreamDenoiser:
    """The ``mdlm`` arm as an ``UpstreamDenoiser`` (shared weights), so the
    control is sampled and scored by the code that handles the released MDLM."""
    if model.cfg.arm != "mdlm":
        raise ValueError("only the mdlm arm is an MDLM denoiser; use sample_draft for the draft arms")
    if model.cfg.time_conditioning:
        raise ValueError("time-conditioned backbones are not supported by the upstream samplers")
    den = UpstreamDenoiser.__new__(UpstreamDenoiser)
    torch.nn.Module.__init__(den)
    den.backbone = model.backbone
    den.mask_id = int(model.mask_id)
    den.num_logits = model.cfg.out_width
    return den.eval()


# --------------------------------------------------------------------------
# network calls
# --------------------------------------------------------------------------
def arm_logits(model: TeacherDraft, values: torch.Tensor, stage: torch.Tensor, amp: bool = True) -> torch.Tensor:
    """Raw logits of one network call, (B, L, W): the dense output layer on
    the arm's trunk, under bf16 autocast on CUDA, i.e. the computation of
    ``UpstreamDenoiser.logits`` with the arm's input embedding of drafts."""
    on = bool(amp) and values.device.type == "cuda"
    with torch.autocast(device_type=values.device.type, dtype=torch.bfloat16, enabled=on):
        hidden, c = model.trunk(values, stage, torch.zeros(values.shape[0], device=values.device))
        return model.backbone.output_layer(hidden, c)


class _ArmCache:
    """Per-row cache of the network output for the current (values, stage)."""

    def __init__(self, model: TeacherDraft, batch: int, seq_len: int, amp: bool, fwd_batch: int):
        self.model, self.amp, self.fwd_batch = model, amp, fwd_batch
        self.logits = None
        self.shape = (batch, seq_len)
        self.calls = torch.zeros(batch, dtype=torch.int64, device=model.device)
        self.row_forwards = 0

    def refresh(self, values: torch.Tensor, stage: torch.Tensor, rows: torch.Tensor) -> None:
        if rows.numel() == 0:
            return
        for lo in range(0, rows.numel(), self.fwd_batch):
            r = rows[lo: lo + self.fwd_batch]
            lg = arm_logits(self.model, values[r], stage[r], self.amp)
            if self.logits is None:
                self.logits = torch.empty(*self.shape, lg.shape[-1], dtype=lg.dtype, device=lg.device)
            self.logits[r] = lg
        self.calls[rows] += 1
        self.row_forwards += int(rows.numel())


def with_copy_logit(model: TeacherDraft, rows: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    """Review logits: ``rows`` (n, W) with the learned copy logit added to
    each row's own draft value. The sum is formed in float32 and cast back,
    so the nucleus filter sees logits of the dtype the network returned."""
    if not hasattr(model, "copy_logit") or rows.shape[0] == 0:
        return rows
    lg = rows.detach().to(torch.float32, copy=True)  # never in place: ``rows`` may be a view of the cache
    lg[torch.arange(lg.shape[0], device=lg.device), own] += model.copy_logit.detach().float()
    return lg.to(rows.dtype)


def group_index(b: torch.Tensor, groups: int) -> torch.Tensor:
    """For positions listed row by row (``b`` sorted), the group of each: its
    rank within its row, modulo ``groups`` (``groups = 0``: the rank)."""
    if b.numel() == 0:
        return b.clone()
    _, counts = torch.unique_consecutive(b, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(b.numel(), device=b.device) - torch.repeat_interleave(starts, counts)
    return rank % groups if groups > 0 else rank


def ablated_inputs(values: torch.Tensor, stage: torch.Tensor, b: torch.Tensor, l: torch.Tensor, mode: str,
                   mask_id: int, replacement: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Network input for reviewing the drafts at (b, l) under an ablation.

    hide_others   every draft that is not at one of (b, l) is shown as a mask
    random_self   the drafts at (b, l) take the values ``replacement``
    """
    v, st = values.clone(), stage.clone()
    if mode == "hide_others":
        keep = torch.zeros_like(stage, dtype=torch.bool)
        keep[b, l] = True
        hide = (stage == DRAFT) & ~keep
        st[hide] = MASK
        v[hide] = mask_id
    elif mode == "random_self":
        v[b, l] = replacement
    else:
        raise ValueError(mode)
    return v, st


def random_tokens(n: int, model: TeacherDraft, generator, device) -> torch.Tensor:
    """n tokens uniform over the vocabulary without the mask."""
    c = model.cfg
    j = torch.randint(0, c.num_tokens, (n,), generator=generator, device=device)
    return j + (j >= c.mask_id).long() if c.mask_in_output else j


def _ablated_reviews(model, values, stage, b, l, spec: DraftSpec, generator, amp, fwd_batch, counter):
    """(logits (n, W), own values (n,)) for the reviews at (b, l), each read
    from an extra forward pass under ``spec.ablation``."""
    own = values[b, l]
    if spec.ablation == "random_self":
        own = random_tokens(b.numel(), model, generator, values.device)
    grp = group_index(b, spec.ablation_groups)
    out = None
    for g in range(int(grp.max()) + 1):
        sel = (grp == g).nonzero(as_tuple=True)[0]
        bg, lg_pos = b[sel], l[sel]
        v, st = ablated_inputs(values, stage, bg, lg_pos, spec.ablation, model.mask_id, own[sel])
        rows = torch.unique_consecutive(bg)
        local = torch.searchsorted(rows, bg)
        for lo in range(0, rows.numel(), fwd_batch):
            r = rows[lo: lo + fwd_batch]
            lg = arm_logits(model, v[r], st[r], amp)
            inside = (local >= lo) & (local < lo + fwd_batch)
            got = lg[local[inside] - lo, lg_pos[inside]]
            if out is None:
                out = torch.empty(b.numel(), got.shape[-1], dtype=got.dtype, device=got.device)
            out[sel[inside]] = got
        counter[rows] += 1
    return out, own


# --------------------------------------------------------------------------
# the sampler
# --------------------------------------------------------------------------
def draft_step_probs(spec: DraftSpec, t: float, dt: float) -> tuple[float, float, float]:
    """(mask -> draft, draft -> final, final -> draft) probabilities of the
    step starting at time ``t``."""
    s = t - dt
    p_md = 1.0 - (s / t) ** 2
    p_df = dt / t
    sigma = 0.0
    if spec.redraft_eta > 0 and t < 1.0:
        sigma = min(spec.redraft_eta, 2.0 * s / (1.0 - t))
        alpha_t, beta_t = (1.0 - t) ** 2, 2.0 * t * (1.0 - t)
        p_df = min(1.0, p_df + sigma * alpha_t / beta_t)
    return p_md, p_df, sigma


@torch.no_grad()
def sample_draft(model: TeacherDraft, spec: DraftSpec, batch: int, seq_len: int,
                 generator: torch.Generator | None = None, amp: bool = True,
                 fwd_batch: int = 64) -> tuple[torch.Tensor, dict]:
    """``batch`` sequences from a visible or hidden arm. Returns (tokens,
    stats); stats are per-sample tensors on the CPU, plus ``row_forwards``
    and ``aux_first_draft`` (the value every position held when it was first
    proposed, (batch, seq_len))."""
    cfg = model.cfg
    if cfg.arm == "mdlm":
        raise ValueError("the mdlm arm is sampled by upstream_samplers.sample(as_upstream(model), ...)")
    if cfg.time_conditioning or not cfg.mask_in_output:
        raise ValueError("this sampler needs a time-unconditional backbone whose output includes the mask logit")
    if cfg.is_copy:
        if spec.ablation != "none" or spec.redraft_eta > 0:
            raise ValueError("ablations and redraft_eta are not defined for the copy process")
        return sample_copy_draft(model, spec, batch, seq_len, generator, amp, fwd_batch)
    if cfg.process == "copy":
        return sample_copy(model, spec, batch, seq_len, generator, amp, fwd_batch)
    dev, mask = model.device, model.mask_id
    kind = "remdm" if spec.precision == "upstream" else "exact"
    values = torch.full((batch, seq_len), mask, dtype=torch.int64, device=dev)
    stage = torch.full_like(values, MASK)
    first_draft = torch.full_like(values, mask)
    timesteps = torch.linspace(1, spec.eps, spec.steps + 1)  # float32, as upstream
    dt = (1 - spec.eps) / spec.steps
    cache = _ArmCache(model, batch, seq_len, amp, fwd_batch)
    stale = torch.ones(batch, dtype=torch.bool, device=dev)

    def zeros(dtype=torch.int64):
        return torch.zeros(batch, dtype=dtype, device=dev)

    reviews, changed, redrafted, abl = zeros(), zeros(), zeros(), zeros()
    occ_draft, occ_mask = zeros(torch.float64), zeros(torch.float64)

    def review(b, l):
        """Review logits (copy logit included) at the drafts (b, l)."""
        if spec.ablation == "none":
            rows, own = cache.logits[b, l], values[b, l]
        else:
            rows, own = _ablated_reviews(model, values, stage, b, l, spec, generator, amp, fwd_batch, abl)
        return with_copy_logit(model, rows, own)

    def draw_review(lg):
        """One token per review row, at ``spec.review_temperature``."""
        if spec.review_temperature == 0:
            return argmax_token(lg, mask)
        if spec.review_temperature != 1:
            lg = (lg.float() / spec.review_temperature).to(lg.dtype)
        return sample_tokens(lg, mask, spec.nucleus_p, kind, generator)

    def record(b, l, tok):
        reviews.scatter_add_(0, b, torch.ones_like(b))
        changed.scatter_add_(0, b, (tok != values[b, l]).long())

    for i in range(spec.steps):
        t = float(timesteps[i])
        cache.refresh(values, stage, stale.nonzero(as_tuple=True)[0])
        p_md, p_df, sigma = draft_step_probs(spec, t, dt)
        is_m, is_d = stage == MASK, stage == DRAFT
        occ_draft += is_d.double().mean(1)
        occ_mask += is_m.double().mean(1)
        u = _rand(values.shape, generator, dev)
        go_d, go_f = is_m & (u < p_md), is_d & (u < p_df)
        new_values, new_stage = values.clone(), stage.clone()
        b, l = go_d.nonzero(as_tuple=True)
        if b.numel():
            tok = sample_tokens(cache.logits[b, l], mask, spec.nucleus_p, kind, generator)
            new_values[b, l], new_stage[b, l], first_draft[b, l] = tok, DRAFT, tok
        b, l = go_f.nonzero(as_tuple=True)
        if b.numel():
            tok = draw_review(review(b, l))
            record(b, l, tok)
            new_values[b, l], new_stage[b, l] = tok, FINAL
        if sigma > 0:
            back = (stage == FINAL) & (u < sigma)
            new_stage[back] = DRAFT
            redrafted += back.sum(1)
        stale = (new_values != values).any(dim=1) | (new_stage != stage).any(dim=1)
        values, stage = new_values, new_stage

    # the finishing call: review what is still a draft, fill what is still a mask (argmax, as noise removal)
    cache.refresh(values, stage, stale.nonzero(as_tuple=True)[0])
    nfe = cache.calls.clone()
    nfe[~stale] += 1  # upstream makes this call even when the sample is unchanged
    left_d, left_m = stage == DRAFT, stage == MASK
    b, l = left_m.nonzero(as_tuple=True)
    if b.numel():
        tok = argmax_token(cache.logits[b, l], mask)
        values[b, l], first_draft[b, l] = tok, tok
    b, l = left_d.nonzero(as_tuple=True)
    if b.numel():
        tok = argmax_token(review(b, l), mask)
        record(b, l, tok)
        values[b, l] = tok
    stats = {"nfe": nfe.cpu(), "reviews": reviews.cpu(), "changed": changed.cpu(),
             "final_call_reviews": left_d.sum(1).cpu(), "unreviewed": left_m.sum(1).cpu(),
             "draft_occupancy": (occ_draft / spec.steps).cpu(), "mask_occupancy": (occ_mask / spec.steps).cpu(),
             "redrafted": redrafted.cpu(), "ablation_forwards": abl.cpu(),
             "row_forwards": cache.row_forwards, "aux_first_draft": first_draft.cpu()}
    return values, stats


def _own_prob(model: TeacherDraft, logits: torch.Tensor, own: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """p(own | z) per row of review logits (n, W), float32 softmax over the tokens."""
    out = torch.empty(logits.shape[0], dtype=torch.float32, device=logits.device)
    for lo in range(0, logits.shape[0], chunk):
        lg = model.token_logits(logits[lo: lo + chunk].float())
        col = model.token_columns(own[lo: lo + chunk])
        out[lo: lo + chunk] = (lg.gather(1, col[:, None])[:, 0] - torch.logsumexp(lg, dim=-1)).exp()
    return out


@torch.no_grad()
def sample_copy_draft(model: TeacherDraft, spec: DraftSpec, batch: int, seq_len: int,
                      generator: torch.Generator | None = None, amp: bool = True,
                      fwd_batch: int = 64) -> tuple[torch.Tensor, dict]:
    """Sampler of the copy process (``draft_source: copy``), upstream protocol.

    Grid, caching, call counting, nucleus draws and the finishing argmax call
    as ``sample_draft``. In the step t -> s = t - dt, from one network call:

    * a mask becomes a draft w.p. 1 - (s/t)^2; its value is a nucleus draw
      from the proposal w.p. c(t), else a uniform token (the M -> D target
      c p + (1 - c)/V of the copy ELBO);
    * a draft D(v) jumps once w.p. 1 - exp(-lambda t log(t/s)) with the model
      rates of ``dsd.draft_state.copy_token_loss``: to F(v) at p_v rho, and to
      D(v') (v' != v) at (g/V) [p_v B/A + 1 - p_v + p_v' (A/B - 1)], i.e. a
      uniform part and a part proportional to the proposal. The rates use the
      unfiltered p; a redraw from the proposal part is a nucleus draw with v
      excluded.
    """
    cfg = model.cfg
    dev, mask, V, g = model.device, model.mask_id, cfg.num_tokens, float(cfg.renoise_rate)
    kind = "remdm" if spec.precision == "upstream" else "exact"
    self_src = cfg.renoise_source == "self"
    values = torch.full((batch, seq_len), mask, dtype=torch.int64, device=dev)
    stage = torch.full_like(values, MASK)
    first_draft = torch.full_like(values, mask)
    timesteps = torch.linspace(1, spec.eps, spec.steps + 1)
    dt = (1 - spec.eps) / spec.steps
    cache = _ArmCache(model, batch, seq_len, amp, fwd_batch)
    stale = torch.ones(batch, dtype=torch.bool, device=dev)
    zeros = lambda dtype=torch.int64: torch.zeros(batch, dtype=dtype, device=dev)  # noqa: E731
    reviews, changed = zeros(), zeros()
    occ_draft, occ_mask = zeros(torch.float64), zeros(torch.float64)

    def omc(t: float) -> float:
        return float(_one_minus_clean(torch.tensor([t], dtype=torch.float64), g)[0])

    for i in range(spec.steps):
        t = float(timesteps[i])
        s = t - dt
        cache.refresh(values, stage, stale.nonzero(as_tuple=True)[0])
        is_m, is_d = stage == MASK, stage == DRAFT
        occ_draft += is_d.double().mean(1)
        occ_mask += is_m.double().mean(1)
        u = _rand(values.shape, generator, dev)
        new_values, new_stage = values.clone(), stage.clone()
        # masks -> drafts
        b, l = (is_m & (u < 1.0 - (s / t) ** 2)).nonzero(as_tuple=True)
        if b.numel():
            tok = sample_tokens(cache.logits[b, l], mask, spec.nucleus_p, kind, generator)
            noisy = _rand(b.shape, generator, dev) < (0.0 if self_src else omc(t))
            tok = torch.where(noisy, model.random_tokens(b.shape, generator, dev), tok)
            new_values[b, l], new_stage[b, l], first_draft[b, l] = tok, DRAFT, tok
        # drafts: finalize or redraw
        b, l = is_d.nonzero(as_tuple=True)
        if b.numel() and t < 1.0:
            own = values[b, l]
            rev = with_copy_logit(model, cache.logits[b, l], own)
            pv = _own_prob(model, rev, own).double()
            bt = 2 * t * (1 - t)
            bn = bt * omc(t)
            A, B = bt - bn + bn / V, bn / V
            rate_f = pv * 2 * (1 - t) / A
            if self_src:  # switch target: the proposal without v (see self_renoise_rates)
                rate_f, rate_prop = self_renoise_rates(pv, t, g)
                rate_unif = torch.zeros_like(pv)
            elif g > 0:
                k, kinv = A / B, B / A
                rate_unif = (g / V) * (V - 1) * (pv * kinv + 1 - pv)
                rate_prop = (g / V) * (k - 1) * (1 - pv)
            else:
                rate_unif = rate_prop = torch.zeros_like(pv)
            lam = rate_f + rate_unif + rate_prop
            jump = _rand(pv.shape, generator, dev) < -torch.expm1(-lam * t * math.log(t / s))
            pick = _rand(pv.shape, generator, dev) * lam
            to_f = jump & (pick < rate_f)
            to_u = jump & ~to_f & (pick < rate_f + rate_unif)
            to_p = jump & ~to_f & ~to_u
            new_stage[b[to_f], l[to_f]] = FINAL
            reviews.scatter_add_(0, b[to_f], torch.ones_like(b[to_f]))
            if to_u.any():
                col = model.token_columns(own[to_u])
                j = torch.randint(0, V - 1, col.shape, generator=generator, device=dev)
                j = j + (j >= col).long()
                ids = j + (j >= mask).long() if cfg.mask_in_output else j
                new_values[b[to_u], l[to_u]] = ids
            if to_p.any():
                lg = rev[to_p].clone()
                lg[torch.arange(lg.shape[0], device=dev), own[to_p]] = float("-inf")
                new_values[b[to_p], l[to_p]] = sample_tokens(lg, mask, spec.nucleus_p, kind, generator)
            redraw = to_u | to_p
            changed.scatter_add_(0, b[redraw], torch.ones_like(b[redraw]))
        stale = (new_values != values).any(dim=1) | (new_stage != stage).any(dim=1)
        values, stage = new_values, new_stage

    cache.refresh(values, stage, stale.nonzero(as_tuple=True)[0])
    nfe = cache.calls.clone()
    nfe[~stale] += 1
    left_d, left_m = stage == DRAFT, stage == MASK
    b, l = left_m.nonzero(as_tuple=True)
    if b.numel():
        tok = argmax_token(cache.logits[b, l], mask)
        values[b, l], first_draft[b, l] = tok, tok
    b, l = left_d.nonzero(as_tuple=True)
    if b.numel():
        tok = argmax_token(with_copy_logit(model, cache.logits[b, l], values[b, l]), mask)
        reviews.scatter_add_(0, b, torch.ones_like(b))
        changed.scatter_add_(0, b, (tok != values[b, l]).long())
        values[b, l] = tok
    stats = {"nfe": nfe.cpu(), "reviews": reviews.cpu(), "changed": changed.cpu(),
             "final_call_reviews": left_d.sum(1).cpu(), "unreviewed": left_m.sum(1).cpu(),
             "draft_occupancy": (occ_draft / spec.steps).cpu(), "mask_occupancy": (occ_mask / spec.steps).cpu(),
             "redrafted": zeros().cpu(), "ablation_forwards": zeros().cpu(),
             "row_forwards": cache.row_forwards, "aux_first_draft": first_draft.cpu()}
    return values, stats


# --------------------------------------------------------------------------
# the sampler of the copy process
# --------------------------------------------------------------------------
def copy_constants(t: float, g: float, V: int) -> tuple[float, float, float]:
    """(c, u, k) at time t: clean share of the drafts, u = (1 - c) / V and
    k = 1 + c / u (infinite at g = 0)."""
    omc = float(_one_minus_clean(torch.tensor([t], dtype=torch.float64), g)[0])
    c, u = 1.0 - omc, omc / V
    return c, u, (1.0 + c / u if u > 0 else math.inf)


def own_probability(model: TeacherDraft, rows: torch.Tensor, own: torch.Tensor, temperature: float,
                    chunk: int = 4096) -> torch.Tensor:
    """p_v of n drafts (float64): the probability the review gives to each
    draft's own value. rows (n, W) raw logits, own (n,). Plain softmax over the
    tokens of the logits with the copy logit added, in float32 (no nucleus
    filter); ``temperature`` divides the logits, 0 gives 1[v is the argmax]."""
    out = torch.empty(rows.shape[0], dtype=torch.float64, device=rows.device)
    mask = model.mask_id
    for lo in range(0, rows.shape[0], chunk):
        lg, o = with_copy_logit(model, rows[lo: lo + chunk], own[lo: lo + chunk]), own[lo: lo + chunk]
        if temperature == 0:
            out[lo: lo + chunk] = (argmax_token(lg, mask) == o).double()
            continue
        lg = lg.float() / temperature
        lg[:, mask] = -float("inf")
        out[lo: lo + chunk] = (lg.gather(1, o[:, None])[:, 0] - torch.logsumexp(lg, dim=-1)).double().exp()
    return out


def redraw_tokens(model: TeacherDraft, rows: torch.Tensor, own: torch.Tensor, spec: DraftSpec, kind: str,
                  generator) -> torch.Tensor:
    """A new value for n drafts from the review distribution without each
    draft's own value: the protocol's nucleus draw (``sample_tokens``) on the
    review logits with the own value's logit at -inf; argmax at temperature 0."""
    lg = with_copy_logit(model, rows, own).float()
    lg[torch.arange(lg.shape[0], device=lg.device), own] = -float("inf")
    if spec.review_temperature == 0:
        return argmax_token(lg, model.mask_id)
    if spec.review_temperature != 1:
        lg = lg / spec.review_temperature
    return sample_tokens(lg.to(rows.dtype), model.mask_id, spec.nucleus_p, kind, generator)


def other_uniform_tokens(own: torch.Tensor, model: TeacherDraft, generator) -> torch.Tensor:
    """For each row a token uniform over the tokens other than ``own`` (and the mask)."""
    c = model.cfg
    own_rank = own - (own > c.mask_id).long() if c.mask_in_output else own
    j = torch.randint(0, c.num_tokens - 1, own.shape, generator=generator, device=own.device)
    j = j + (j >= own_rank).long()
    return j + (j >= c.mask_id).long() if c.mask_in_output else j


@torch.no_grad()
def sample_copy(model: TeacherDraft, spec: DraftSpec, batch: int, seq_len: int,
                generator: torch.Generator | None = None, amp: bool = True,
                fwd_batch: int = 64) -> tuple[torch.Tensor, dict]:
    """``sample_draft`` for a copy-process checkpoint (see the module docstring)."""
    cfg = model.cfg
    if spec.ablation != "none":
        raise ValueError("review ablations are not implemented for the copy process")
    dev, mask = model.device, model.mask_id
    V, g = cfg.num_tokens, float(cfg.renoise_g)
    kind = "remdm" if spec.precision == "upstream" else "exact"
    values = torch.full((batch, seq_len), mask, dtype=torch.int64, device=dev)
    stage = torch.full_like(values, MASK)
    first_draft = torch.full_like(values, mask)
    timesteps = torch.linspace(1, spec.eps, spec.steps + 1)  # float32, as upstream
    dt = (1 - spec.eps) / spec.steps
    cache = _ArmCache(model, batch, seq_len, amp, fwd_batch)
    stale = torch.ones(batch, dtype=torch.bool, device=dev)

    def zeros(dtype=torch.int64):
        return torch.zeros(batch, dtype=dtype, device=dev)

    reviews, changed, redrafted, noise_drafts = zeros(), zeros(), zeros(), zeros()
    pv_cache = torch.zeros((batch, seq_len), dtype=torch.float64, device=dev)  # valid at the drafts of unchanged rows
    occ_draft, occ_mask = zeros(torch.float64), zeros(torch.float64)

    def count(counter, b, flag=None):
        counter.scatter_add_(0, b, torch.ones_like(b) if flag is None else flag.long())

    def refresh():
        fresh = stale.nonzero(as_tuple=True)[0]
        cache.refresh(values, stage, fresh)
        b, l = (stage[fresh] == DRAFT).nonzero(as_tuple=True)
        if b.numel():
            b = fresh[b]
            pv_cache[b, l] = own_probability(model, cache.logits[b, l], values[b, l], spec.review_temperature)

    def draft_chain(b, l, t, boost, budget):
        """Run the chain of each draft at (b, l) for ``budget`` units of log
        time (log(t/s) for the step t -> s) with the network output frozen:
        waiting times are exponential with rate lambda t (the rates of the
        process scale as 1/t to first order), a jump confirms the draft or
        re-draws it by rate, and a re-drawn draft continues from its new value
        (its p_v read from the same logits). At most ``spec.copy_max_jumps``
        jumps. Returns (value, confirmed, number of re-draws)."""
        c, u, k = copy_constants(t, g, V)
        cur, pv = values[b, l].clone(), pv_cache[b, l].clone()
        left = torch.full(b.shape, float(budget), dtype=torch.float64, device=dev)
        done = torch.zeros_like(b, dtype=torch.bool)
        redraws = torch.zeros_like(b)
        active = torch.ones_like(done)
        for _ in range(spec.copy_max_jumps):
            j = active.nonzero(as_tuple=True)[0]
            if j.numel() == 0:
                break
            p = pv[j]
            lam_f = boost * p / (c + u)  # times t
            if g > 0:
                w_unif, w_model = (V - 1) * (p / k + (1 - p)), (1 - p) * (k - 1)
                lam_d = (g * t / V) * (w_unif + w_model)
            else:
                w_unif = w_model = lam_d = torch.zeros_like(p)
            lam = lam_f + lam_d
            wait = -torch.log1p(-_rand(j.shape, generator, dev)) / lam.clamp_min(1e-300)
            jumped = wait < left[j]
            left[j] = left[j] - wait
            active[j[~jumped]] = False
            confirm = jumped & (_rand(j.shape, generator, dev) * lam < lam_f)
            done[j[confirm]] = True
            active[j[confirm]] = False
            r = (jumped & ~confirm).nonzero(as_tuple=True)[0]
            if r.numel():
                jr = j[r]
                new = other_uniform_tokens(cur[jr], model, generator)
                from_model = _rand(jr.shape, generator, dev) * (w_unif[r] + w_model[r]) >= w_unif[r]
                rows = cache.logits[b[jr], l[jr]]
                if from_model.any():
                    new[from_model] = redraw_tokens(model, rows[from_model], cur[jr][from_model], spec, kind, generator)
                cur[jr] = new
                pv[jr] = own_probability(model, rows, new, spec.review_temperature)
                redraws[jr] += 1
        return cur, done, redraws

    for i in range(spec.steps):
        t = float(timesteps[i])
        refresh()
        p_md, p_df, sigma = draft_step_probs(spec, t, dt)
        boost = p_df / (dt / t)  # 1 without re-drafting
        c = copy_constants(t, g, V)[0]
        is_m, is_d = stage == MASK, stage == DRAFT
        occ_draft += is_d.double().mean(1)
        occ_mask += is_m.double().mean(1)
        rnd = _rand(values.shape, generator, dev)
        new_values, new_stage = values.clone(), stage.clone()
        # masks: propose, or (re-noised drafts in reverse) a uniformly random token
        b, l = (is_m & (rnd < p_md)).nonzero(as_tuple=True)
        if b.numel():
            tok = sample_tokens(cache.logits[b, l], mask, spec.nucleus_p, kind, generator)
            if c < 1:
                noise = _rand(b.shape, generator, dev) >= c
                tok = torch.where(noise, model.uniform_tokens(b.shape, generator, dev), tok)
                count(noise_drafts, b, noise)
            new_values[b, l], new_stage[b, l], first_draft[b, l] = tok, DRAFT, tok
        # drafts: confirm or re-draw
        b, l = is_d.nonzero(as_tuple=True)
        if b.numel():
            tok, done, redraws = draft_chain(b, l, t, boost, math.log(t / (t - dt)))
            new_values[b, l] = tok
            new_stage[b[done], l[done]] = FINAL
            count(changed, b, redraws)
            count(reviews, b[done])
        if sigma > 0:
            back = (stage == FINAL) & (rnd < sigma)
            new_stage[back] = DRAFT
            redrafted += back.sum(1)
        stale = (new_values != values).any(dim=1) | (new_stage != stage).any(dim=1)
        values, stage = new_values, new_stage

    # the finishing call: every draft left makes its jump at t = eps (confirmed at its value, or
    # re-drawn and then final); a mask left takes the argmax of its proposal, as in sample_draft
    refresh()
    nfe = cache.calls.clone()
    nfe[~stale] += 1
    left_d, left_m = stage == DRAFT, stage == MASK
    b, l = left_m.nonzero(as_tuple=True)
    if b.numel():
        tok = argmax_token(cache.logits[b, l], mask)
        values[b, l], first_draft[b, l] = tok, tok
    b, l = left_d.nonzero(as_tuple=True)
    if b.numel():
        tok, _, redraws = draft_chain(b, l, spec.eps, 1.0, math.inf)  # until confirmed (or the jump limit)
        count(reviews, b)
        count(changed, b, redraws)
        values[b, l] = tok
    stats = {"nfe": nfe.cpu(), "reviews": reviews.cpu(), "changed": changed.cpu(),
             "final_call_reviews": left_d.sum(1).cpu(), "unreviewed": left_m.sum(1).cpu(),
             "draft_occupancy": (occ_draft / spec.steps).cpu(), "mask_occupancy": (occ_mask / spec.steps).cpu(),
             "redrafted": redrafted.cpu(), "ablation_forwards": zeros().cpu(),
             "noise_drafts": noise_drafts.cpu(),
             "row_forwards": cache.row_forwards, "aux_first_draft": first_draft.cpu()}
    return values, stats


__all__ = ["ABLATIONS", "DraftSpec", "sample_draft", "sample_copy_draft", "sample_copy", "own_probability", "redraw_tokens", "draft_step_probs", "load_arm", "as_upstream", "step0_arm",
           "is_arm_checkpoint", "arm_logits", "with_copy_logit", "ablated_inputs", "group_index"]
