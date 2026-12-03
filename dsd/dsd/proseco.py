"""ProSeCo (Schiff et al., arXiv 2602.11590, "Learn from Your Mistakes:
Self-Correcting Masked Diffusion Models") on the dsd backbone, for text8.

A reimplementation that follows the upstream code (kuleshov-group/proseco,
``diffusion.py``) where the paper and the code differ; every difference from
either is listed in ``dsd/docs/proseco.md``. Upstream function names are in
brackets.

One network with tied weights is used in two modes. Nothing tells the
network which mode it is in except its input: an unmasking input contains
mask ids, a corrector input never does (time conditioning is off in the
upstream recipe).

  unmasking  the MDLM masked pass. Training [_forward_pass_diffusion] takes
             the plain log-softmax over the 27 symbols at every position
             (upstream recipe: ``parameterization=d3pm subs_masking=True``,
             i.e. no "copy over") and applies the MDLM loss
             -log p(x0_i | x_t) / t at masked positions only, which is the
             same number as the SUBS loss. Sampling [_ddpm_denoise] uses SUBS
             with copy-over (upstream evaluation: ``parameterization=subs``).
  corrector  a second pass on a mask-free sequence y. Training: y is the
             stop-gradient argmax of the first pass at EVERY position
             (``use_model_outputs_as_corrector_input``; unmasked positions can
             therefore also hold errors), and the loss is the cross-entropy
             to x0 over all positions, weighted by the same 1/t. With
             ``corrector_loss_errors_upweighted`` (paper Eq. 11) positions
             where y is already right use -p(x0_i | y) instead of
             -log p(x0_i | y). The corrector output has no copy-over, so it
             can change any token.

Sampling [_diffusion_sample, _corrector_denoise] interleaves corrector loops
with ancestral unmasking steps; see ``proseco_sample`` and ``plan_nfe`` for
the exact procedure and for how a total NFE budget is split.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from . import _paths  # noqa: F401  (puts text8/ on sys.path)
from .dit import DiTConfig
from .ema import EMA
from .mdlm import (LN2, MDLM, MDLMConfig, _text8_backbone, autocast, make_generator,
                   sample_categorical)

from text8_pipeline.data import sha256_file  # noqa: E402

CORRECTOR_SAMPLING = ("argmax", "sample", "select_top_k")


# --------------------------------------------------------------------------
# model and objective
# --------------------------------------------------------------------------
@dataclass
class ProSeCoConfig(MDLMConfig):
    """MDLMConfig plus the ProSeCo training options (upstream names).

    Defaults are the upstream OpenWebText recipe
    (``scripts/train_owt_mdlm_corrector.sh``). ``sampling_eps`` (inherited,
    1e-3) is the smallest time in eval mode, as upstream.
    """

    sampling_eps_training: float = 1e-1  # smallest TRAINING time ("min_t")
    mdlm_loss_weight: float = 1.0
    corrector_loss_weight: float = 1.0  # 0 disables the second pass entirely
    use_weighted_corrector_loss: bool = True  # 1/t on the corrector term
    corrector_loss_errors_upweighted: bool = True  # paper Eq. 11
    use_argmax_for_corrector: bool = True  # False: sample the draft from the first pass
    # True: the draft is the first pass's output at every position.
    # False: only masked positions are drafted, unmasked ones keep x0.
    use_model_outputs_as_corrector_input: bool = True
    corrector_training_start_step: int = 0  # corrector term is off before this step

    def __post_init__(self):
        super().__post_init__()
        if not 0.0 < self.sampling_eps_training < 1.0:
            raise ValueError("sampling_eps_training must be in (0, 1)")

    @staticmethod
    def from_dict(d: dict) -> "ProSeCoConfig":
        d = dict(d)
        backbone = {**asdict(_text8_backbone()), **(d.pop("backbone", None) or {})}
        return ProSeCoConfig(backbone=DiTConfig(**backbone), **d)


# A draft source replaces the model's own draft as the corrector input:
#   draft_source(x0=, xt=, t=, sigma=, model_draft=, generator=) -> (B, L) int64 ids in [0, 27)
DraftSource = Callable[..., torch.Tensor]


class ProSeCo(MDLM):
    """MDLM whose network is also trained as a corrector (tied weights)."""

    def __init__(self, cfg: ProSeCoConfig):
        super().__init__(cfg)

    def sample_t(self, n: int, generator: torch.Generator | None = None,
                 device: str | torch.device | None = None, eps: float | None = None) -> torch.Tensor:
        """n times in [eps, 1], stratified. As upstream [_sample_t], eps is
        ``sampling_eps_training`` in train mode and ``sampling_eps`` in eval
        mode unless given."""
        if eps is None:
            eps = self.cfg.sampling_eps_training if self.training else self.cfg.sampling_eps
        device = self.device if device is None else device
        u = torch.rand(n, generator=generator, device=device)
        if self.cfg.antithetic_sampling:
            u = (u / n + torch.arange(n, device=device) / n) % 1
        return (1 - eps) * u + eps

    def log_p_full(self, x: torch.Tensor, sigma: torch.Tensor,
                   dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Log-softmax over the 27 symbols at EVERY position, no copy-over
        (upstream ``d3pm`` + ``subs_masking``: only the mask class is
        excluded). One backbone call. Used for the training passes and for
        corrector steps; ``log_p_x0`` (inherited) is the SUBS version."""
        cond = sigma if self.cfg.time_conditioning else torch.zeros_like(sigma)
        logits = self.backbone(x, cond)[..., : self.num_classes].to(dtype)
        return torch.log_softmax(logits, dim=-1)

    def corrector_active(self, step: int | None) -> bool:
        """Whether the second pass runs at update ``step`` (None = yes)."""
        if self.cfg.corrector_loss_weight == 0:
            return False
        return step is None or step >= self.cfg.corrector_training_start_step

    def losses(self, x0: torch.Tensor, generator: torch.Generator | None = None,
               t: torch.Tensor | None = None, xt: torch.Tensor | None = None,
               step: int | None = None, draft_source: DraftSource | None = None) -> dict:
        """Both loss terms for a batch, per position (B, L), in nats.

        mdlm_loss       -log p(x0_i | x_t) / t at masked positions, 0 elsewhere
        corrector_loss  the corrector term (zeros when the corrector is inactive)
        loss            mdlm_loss_weight * mdlm_loss + corrector_loss_weight * corrector_loss
        corrector_xt    the corrector input (None when inactive)
        model_draft     the model's own draft (None when inactive)
        t, xt           the time and masked input of the first pass

        ``draft_source`` is the injection point for the common-frozen-draft
        control: when given, its return value is the corrector input instead
        of the model's own draft. Two network calls when the corrector is
        active, one otherwise. No gradient flows from the corrector term into
        the first pass: the corrector input is a tensor of token ids built
        under ``no_grad``.
        """
        cfg = self.cfg
        if t is None:
            t = self.sample_t(x0.shape[0], generator, x0.device)
        sigma, dsigma = self.noise(t)
        if xt is None:
            xt = self.q_xt(x0, self.noise.move_chance(t)[:, None], generator)
        weight = (dsigma / torch.expm1(sigma))[:, None]  # = 1 / t
        masked = xt == self.mask_id

        logp = self.log_p_full(xt, sigma)
        log_p_theta = torch.gather(logp, -1, x0[..., None]).squeeze(-1)
        mdlm_loss = torch.where(masked, -log_p_theta * weight, 0.0)

        out = {"mdlm_loss": mdlm_loss, "t": t, "xt": xt, "corrector_xt": None, "model_draft": None}
        if not self.corrector_active(step):
            out["corrector_loss"] = torch.zeros_like(mdlm_loss)
            out["loss"] = cfg.mdlm_loss_weight * mdlm_loss
            return out

        # ---- corrector input (no gradient) --------------------------------
        with torch.no_grad():
            if cfg.use_argmax_for_corrector:
                pred = logp.argmax(dim=-1)
            else:
                pred = sample_categorical(logp.exp(), generator)
            model_draft = pred if cfg.use_model_outputs_as_corrector_input else torch.where(masked, pred, x0)
            corrector_xt = model_draft
            if draft_source is not None:  # common-frozen-draft control
                corrector_xt = draft_source(x0=x0, xt=xt, t=t, sigma=sigma,
                                            model_draft=model_draft, generator=generator)
                if (corrector_xt.shape != x0.shape or corrector_xt.dtype != torch.int64
                        or int(corrector_xt.min()) < 0 or int(corrector_xt.max()) >= self.num_classes):
                    raise ValueError("draft_source must return (B, L) int64 ids in [0, num_classes)")
            corrector_xt = corrector_xt.detach()

        # ---- corrector pass -------------------------------------------------
        clogp = self.log_p_full(corrector_xt, sigma)
        c_log_p = torch.gather(clogp, -1, x0[..., None]).squeeze(-1)
        c_weight = weight if cfg.use_weighted_corrector_loss else 1.0
        if cfg.corrector_loss_errors_upweighted:
            corrector_loss = -c_weight * torch.where(corrector_xt != x0, c_log_p, c_log_p.exp())
        else:
            corrector_loss = -c_weight * c_log_p
        out.update(corrector_loss=corrector_loss, corrector_xt=corrector_xt, model_draft=model_draft,
                   corrector_logp=clogp,
                   loss=cfg.mdlm_loss_weight * mdlm_loss + cfg.corrector_loss_weight * corrector_loss)
        return out

    def loss(self, x0: torch.Tensor, generator: torch.Generator | None = None,
             step: int | None = None, draft_source: DraftSource | None = None) -> torch.Tensor:
        return self.losses(x0, generator, step=step, draft_source=draft_source)["loss"].mean()


class FrozenMDLMDraft:
    """Draft source for the common-frozen-draft control: masked positions are
    filled by a frozen MDLM's prediction, unmasked positions keep x0.

    The frozen model is held outside the trained module (it is not a
    submodule, so it never enters the state dict, the optimizer or the EMA).
    It costs one extra no-grad forward pass per training step. Unlike
    ProSeCo's own drafts, unmasked positions are never wrong here: an MDLM
    trained with SUBS has no meaningful output at unmasked positions.
    """

    def __init__(self, teacher: MDLM, argmax: bool = True):
        self.teacher = teacher.eval()
        self.argmax = argmax

    @torch.no_grad()
    def __call__(self, *, x0, xt, sigma, generator=None, **_) -> torch.Tensor:
        logp = self.teacher.log_p_x0(xt, sigma)  # SUBS: point mass on x_t at unmasked positions
        return logp.argmax(dim=-1) if self.argmax else sample_categorical(logp.exp(), generator)


# --------------------------------------------------------------------------
# held-out quantities
# --------------------------------------------------------------------------
@torch.no_grad()
def mdlm_term_nelbo_bpc(model: ProSeCo, tokens: torch.Tensor, seed: int, n_mc: int = 1,
                        amp: bool = False) -> dict:
    """MDLM-term NELBO of the tied network, bits per character, per sequence.

    This is the continuous-time MDLM NELBO (SUBS, t in [sampling_eps, 1]) of
    the network used as a plain masked-diffusion denoiser, the same estimator
    and random draws as ``dsd.mdlm.nelbo_bpc``. It bounds the likelihood of the
    corrector-free ancestral sampler's model; it is NOT a bound for samples
    produced with corrector steps (the paper reports no such bound).

    Returns float64 arrays of shape (B,):
      bound_bpc              the estimate
      untrained_t_part_bpc   the part of it contributed by draws with
                             t < sampling_eps_training, a range the network was
                             never trained on; its mean over sequences is the
                             share of the bound that rests on extrapolation
    The caller is responsible for ``model.eval()``.
    """
    device = model.device
    x0 = tokens.to(device).long()
    B = x0.shape[0]
    g = make_generator(seed, device)
    t_all = model.sample_t(B * n_mc, g, device, eps=model.cfg.sampling_eps)
    t_all = t_all[torch.randperm(B * n_mc, generator=g, device=device)].view(n_mc, B)
    total = torch.zeros(B, dtype=torch.float64, device=device)
    low = torch.zeros(B, dtype=torch.float64, device=device)
    for j in range(n_mc):
        with autocast(device, amp):
            nll = MDLM.nll(model, x0, g, t=t_all[j])["nll"].double().mean(dim=1)
        total += nll
        low += torch.where(t_all[j] < model.cfg.sampling_eps_training, nll, 0.0)
    return {"bound_bpc": (total / n_mc / LN2).cpu().numpy(),
            "untrained_t_part_bpc": (low / n_mc / LN2).cpu().numpy()}


@torch.no_grad()
def corrector_val_metrics(model: ProSeCo, blocks, batch_size: int = 500, seed: int = 0,
                          amp: bool = False) -> dict:
    """Corrector diagnostics on held-out blocks, with the model's own drafts.

    Times are stratified over the TRAINING range [sampling_eps_training, 1]
    (the corrector term has weight 1/t on every position, so smaller times
    would dominate). One (t, mask) draw per block, deterministic given
    ``seed``. Puts the model in eval mode for the duration. Returns means:

      val_mdlm_loss_bpc        MDLM term on the training range, bits
      val_corrector_loss       corrector term as trained, nats (negative values
                               are normal with errors_upweighted)
      val_total_loss           the weighted training objective, nats
      val_corrector_ce_bpc     plain cross-entropy of the corrector output, bits
      val_draft_error          fraction of positions where the draft != x0
      val_corrected_error      fraction where the corrector's argmax != x0
      val_draft_error_masked / val_draft_error_unmasked, and the same two for
      val_corrected_error      the two error rates over masked / unmasked
                               positions of the first-pass input only.
                               ``val_draft_error_unmasked`` near 1 while
                               ``val_corrected_error_unmasked`` is small means
                               the network has learned a substitution cipher
                               at visible positions instead of copying them
                               (docs/proseco.md, "Cold-start cipher")
    """
    blocks = torch.as_tensor(np.asarray(blocks).astype(np.int64))
    was_training = model.training
    model.eval()
    device = model.device
    sums = dict.fromkeys(("val_mdlm_loss_bpc", "val_corrector_loss", "val_total_loss",
                          "val_corrector_ce_bpc", "val_draft_error", "val_corrected_error"), 0.0)
    split = dict.fromkeys(("draft_masked", "draft_unmasked", "corrected_masked", "corrected_unmasked",
                           "n_masked", "n_unmasked"), 0.0)
    for i, start in enumerate(range(0, len(blocks), batch_size)):
        x0 = blocks[start : start + batch_size].to(device)
        g = make_generator(int(np.random.SeedSequence([int(seed), 7, i]).generate_state(1)[0]), device)
        t = model.sample_t(len(x0), g, device, eps=model.cfg.sampling_eps_training)
        with autocast(device, amp):
            out = model.losses(x0, g, t=t)
        sums["val_mdlm_loss_bpc"] += out["mdlm_loss"].double().sum().item() / LN2
        sums["val_total_loss"] += out["loss"].double().sum().item()
        if out["corrector_xt"] is not None:
            clogp = out["corrector_logp"].double()
            sums["val_corrector_loss"] += out["corrector_loss"].double().sum().item()
            sums["val_corrector_ce_bpc"] += -torch.gather(clogp, -1, x0[..., None]).sum().item() / LN2
            sums["val_draft_error"] += (out["corrector_xt"] != x0).sum().item()
            sums["val_corrected_error"] += (clogp.argmax(-1) != x0).sum().item()
            masked = out["xt"] == model.mask_id
            for tag, sel in (("masked", masked), ("unmasked", ~masked)):
                split[f"n_{tag}"] += sel.sum().item()
                split[f"draft_{tag}"] += ((out["corrector_xt"] != x0) & sel).sum().item()
                split[f"corrected_{tag}"] += ((clogp.argmax(-1) != x0) & sel).sum().item()
    model.train(was_training)
    total = max(1, blocks.numel())
    res = {k: v / total for k, v in sums.items()}
    for tag in ("masked", "unmasked"):
        n = max(1.0, split[f"n_{tag}"])
        res[f"val_draft_error_{tag}"] = split[f"draft_{tag}"] / n
        res[f"val_corrected_error_{tag}"] = split[f"corrected_{tag}"] / n
    return res


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------
@dataclass
class ProSeCoSamplerConfig:
    """Sampling options, upstream names (``config.sampling.*``).

    Defaults: the paper's OpenWebText setting (3 corrector steps after every
    unmasking step, top-k selection), with k scaled from 100 of 1024 tokens to
    25 of 256. ``corrector_steps=0`` gives the MDLM ancestral sampler.
    """

    corrector_steps: int = 3  # S: network calls per corrector loop
    corrector_every_n_steps: int = 1  # omega: a loop at unmasking steps i with i % omega == 0 (1-based)
    corrector_start_iter: int = 0  # ... and i >= corrector_start_iter
    corrector_sampling: str = "select_top_k"  # argmax | sample | select_top_k
    corrector_top_k: int = 25  # positions changed per corrector step (select_top_k)
    corrector_prior_is_argmax: bool = True  # loop starts from the argmax (else a sample) of the unmasking output
    nucleus_p: float = 1.0  # upstream evaluates with 0.9; 1.0 matches our MDLM sampler

    def __post_init__(self):
        if self.corrector_steps < 0 or self.corrector_every_n_steps < 1:
            raise ValueError("corrector_steps must be >= 0 and corrector_every_n_steps >= 1")
        if self.corrector_sampling not in CORRECTOR_SAMPLING:
            raise ValueError(f"corrector_sampling must be one of {CORRECTOR_SAMPLING}")
        if self.corrector_sampling == "select_top_k" and self.corrector_steps > 0 and self.corrector_top_k < 1:
            raise ValueError("select_top_k needs corrector_top_k >= 1")
        if not 0.0 < self.nucleus_p <= 1.0:
            raise ValueError("nucleus_p must be in (0, 1]")


NFE_RULE = (
    "Every network call counts as 1 NFE. With S = corrector_steps, a corrector loop costs S calls and "
    "an unmasking step 1. Use the largest number of loops K such that U = nfe - S*K >= 1 unmasking "
    "steps still have at least K eligible steps (i % corrector_every_n_steps == 0 and "
    "i >= corrector_start_iter, i = 1..U); the loops run at the LAST K eligible steps. "
    "Total calls = U + S*K = nfe exactly. Loops are never stopped early."
)


def plan_nfe(nfe: int, scfg: ProSeCoSamplerConfig) -> dict:
    """Split a total budget of ``nfe`` network calls (rule: ``NFE_RULE``).

    With a loop at every step this gives K = nfe // (1 + S) loops and
    U = K + nfe % (1 + S) unmasking steps: the paper's "T / 4 unmasking steps
    with S = 3" when nfe is a multiple of 1 + S, and otherwise the leftover
    calls become extra unmasking steps at the start, without a loop.
    """
    if nfe < 1:
        raise ValueError("nfe must be at least 1")
    S, n, start = scfg.corrector_steps, scfg.corrector_every_n_steps, scfg.corrector_start_iter

    def eligible(U):
        return [i for i in range(1, U + 1) if i % n == 0 and i >= start]

    K, U = 0, nfe
    if S > 0:
        for k in range(nfe // S, 0, -1):
            u = nfe - S * k
            if u >= 1 and len(eligible(u)) >= k:
                K, U = k, u
                break
    el = eligible(U) if S > 0 else []
    loop_steps = el[len(el) - K:]
    return {"nfe": nfe, "unmask_nfe": U, "corrector_nfe": S * K, "corrector_loops": K,
            "corrector_steps_per_loop": S, "loop_steps": loop_steps,
            "eligible_steps_without_loop": len(el) - K}


def nucleus(probs: torch.Tensor, p: float) -> torch.Tensor:
    """Upstream's nucleus filter: keep the tokens whose cumulative probability
    (in descending order) is <= p, always the top one, and renormalize."""
    if p >= 1.0:
        return probs
    sp, si = torch.sort(probs, descending=True, dim=-1)
    keep = torch.cumsum(sp, dim=-1) <= p
    keep[..., 0] = True
    sp = sp * keep
    sp = sp / sp.sum(dim=-1, keepdim=True)
    return torch.zeros_like(probs).scatter_(-1, si, sp)


def corrector_update(y: torch.Tensor, probs: torch.Tensor, scfg: ProSeCoSamplerConfig,
                     generator: torch.Generator | None = None) -> torch.Tensor:
    """Next corrector sequence from the corrector output [_corrector_denoise].

    argmax        every position takes its most likely symbol
    sample        every position is sampled
    select_top_k  (paper Algorithm 4) among positions whose most likely symbol
                  differs from the current one, the ``corrector_top_k`` with
                  the highest probability of that symbol take it; the rest
                  stay unchanged
    """
    mode = scfg.corrector_sampling
    if mode == "sample":
        return sample_categorical(probs, generator)
    conf, best = probs.max(dim=-1)
    if mode == "argmax":
        return best
    conf = torch.where(best == y, -torch.inf, conf)
    k = min(scfg.corrector_top_k, y.shape[1])
    idx = conf.topk(k, dim=1).indices  # may include -inf positions, where best == y (no change)
    return y.scatter(1, idx, best.gather(1, idx))


@torch.no_grad()
def proseco_sample(model: ProSeCo, num_samples: int, seq_len: int, nfe: int,
                   generator: torch.Generator | None = None,
                   scfg: ProSeCoSamplerConfig | None = None,
                   amp: bool = False) -> tuple[torch.Tensor, dict]:
    """ProSeCo sampling with exactly ``nfe`` network calls in total.

    ``plan_nfe`` fixes U unmasking steps on the uniform grid
    1 = t_0 > ... > t_U = 0 and the steps that get a corrector loop. At each
    unmasking step i (1-based), as upstream [_diffusion_sample]:

      1. one call: SUBS probabilities p(x0 | x) for the current x (masked
         positions predicted, unmasked ones copied);
      2. if step i has a loop: y = argmax of those probabilities (a mask-free
         sequence: decoded tokens plus greedy guesses), then S times
         { one call: corrector probabilities for y; y = corrector_update(y) };
         afterwards the UNMASKED positions of x take their value from y, and
         the last corrector probabilities replace those of 1.;
      3. the MDLM ancestral step t_{i-1} -> t_i with the probabilities in
         hand: a masked position stays masked with probability
         move_chance(t_i) / move_chance(t_{i-1}), else takes a sampled symbol.

    The last step has move_chance = 0, so no mask id survives. Tokens unmasked
    in step 3 of the final step are not revisited (as upstream). Probabilities
    and draws are float64. With ``corrector_steps = 0`` this is exactly
    ``dsd.mdlm.ancestral_sample``.

    Returns (ids (num_samples, seq_len) int64 on the model device, stats) where
    stats is the plan plus the calls actually made (``unmask_calls``,
    ``corrector_calls``, ``calls``) and ``corrector_changed_tokens``, the
    number of already-decoded tokens the loops changed, per sequence on average.
    The caller is responsible for ``model.eval()``.
    """
    scfg = ProSeCoSamplerConfig() if scfg is None else scfg
    plan = plan_nfe(nfe, scfg)
    U, S, loop_steps = plan["unmask_nfe"], scfg.corrector_steps, set(plan["loop_steps"])
    device = model.device
    x = torch.full((num_samples, seq_len), model.mask_id, dtype=torch.int64, device=device)
    ts = torch.linspace(1.0, 0.0, U + 1, dtype=torch.float64, device=device)
    # corrector "times" as upstream: a grid from 1 downwards inside each loop.
    # They only reach the network when time_conditioning is on.
    taus = torch.linspace(1.0, 0.0, S + 1, dtype=torch.float64, device=device) if S else None
    unmask_calls = corrector_calls = changed = 0
    for i in range(U):
        t, s = ts[i], ts[i + 1]
        move_t, move_s = model.noise.move_chance(t), model.noise.move_chance(s)
        sigma_t = model.noise.total_noise(t).float().expand(num_samples)
        with autocast(device, amp):
            logp = model.log_p_x0(x, sigma_t, dtype=torch.float64)
        unmask_calls += 1
        probs = nucleus(logp.exp(), scfg.nucleus_p)
        if (i + 1) in loop_steps:
            y = probs.argmax(dim=-1) if scfg.corrector_prior_is_argmax else sample_categorical(probs, generator)
            for j in range(S):
                sigma_tau = model.noise.total_noise(taus[j]).float().expand(num_samples)
                with autocast(device, amp):
                    clogp = model.log_p_full(y, sigma_tau, dtype=torch.float64)
                corrector_calls += 1
                y = corrector_update(y, nucleus(clogp.exp(), scfg.nucleus_p), scfg, generator)
            unmasked = x != model.mask_id
            changed += int((unmasked & (x != y)).sum())
            x = torch.where(unmasked, y, x)
            probs = nucleus(clogp.exp(), scfg.nucleus_p)  # last corrector output drives the unmasking
        q = torch.cat([probs * (move_t - move_s), move_s.expand(num_samples, seq_len, 1)], dim=-1)
        new = sample_categorical(q, generator)
        x = torch.where(x == model.mask_id, new, x)
    if (x == model.mask_id).any():  # unreachable: the last step has move_s == 0
        raise RuntimeError("mask ids left after the final sampling step")
    stats = {**plan, "unmask_calls": unmask_calls, "corrector_calls": corrector_calls,
             "calls": unmask_calls + corrector_calls,
             "corrector_changed_tokens": changed / max(1, num_samples)}
    return x, stats


# --------------------------------------------------------------------------
# checkpoints and the eval-harness adapter
# --------------------------------------------------------------------------
def load_proseco(path: str | Path, device: str | torch.device = "cpu",
                 use_ema: bool = True) -> tuple[ProSeCo, dict]:
    """Load a frozen ProSeCo checkpoint written by ``dsd.train_proseco``
    (eval mode, requires_grad off). Refuses plain MDLM checkpoints, whose
    network was never trained as a corrector."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "corrector_loss_weight" not in ckpt["model_cfg"]:
        raise ValueError(f"{path} is not a ProSeCo checkpoint (no ProSeCo options in model_cfg)")
    model = ProSeCo(ProSeCoConfig.from_dict(ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    if use_ema:
        if ckpt.get("ema") is None:
            raise ValueError(f"{path} has no EMA weights; pass use_ema=False")
        ema = EMA(model, ckpt["ema"]["decay"])
        ema.load_state_dict(ckpt["ema"])
        ema.copy_to(model)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    meta = {k: v for k, v in ckpt.items() if k not in ("model", "ema", "optimizer", "rng")}
    return model, meta


class ProSeCoSampler:
    """A frozen ProSeCo checkpoint behind the common sampler interface.

    sample     ``proseco_sample``: exactly ``nfe`` network calls per batch,
               unmasking and corrector calls together; ids in [0, 27). The
               split used by the last call is in ``last_split`` and ``info()``.
    bound_bpc  the MDLM-term NELBO of the tied network (see
               ``mdlm_term_nelbo_bpc``): not a bound for corrector sampling.
               ``bound=none`` removes the hook, so the harness records "n/c".

    ckpt       path to a ``best.pt`` / ``last.pt`` written by ``dsd.train_proseco``
    device     auto | cpu | cuda
    use_ema    load the EMA weights (default) or the raw ones
    amp        bf16 autocast for the network on CUDA (ignored on CPU)
    bound      mdlm_term | none
    bound_mc   (t, mask) draws per test sequence in ``bound_bpc``
    others     the fields of ``ProSeCoSamplerConfig``
    """

    name = "proseco"

    def __init__(self, ckpt: str, device: str = "auto", use_ema: bool = True, amp: bool = True,
                 bound: str = "mdlm_term", bound_mc: int = 1, **sampler_options):
        if bound not in ("mdlm_term", "none"):
            raise ValueError("bound must be 'mdlm_term' or 'none'")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.ckpt_path = Path(ckpt).resolve()
        self.scfg = ProSeCoSamplerConfig(**sampler_options)
        self.model, self.meta = load_proseco(self.ckpt_path, self.device, use_ema=use_ema)
        self.use_ema = use_ema
        self.amp = bool(amp)
        self.bound = bound
        self.bound_mc = int(bound_mc)
        self.last_nfe = None
        self.last_split = None
        self._sha256 = None
        if bound == "none":
            self.bound_bpc = None  # the harness treats a None hook as "no comparable bound"

    def sample(self, num_samples: int, seq_len: int, nfe: int, seed: int) -> torch.Tensor:
        g = make_generator(seed, self.device)
        x, stats = proseco_sample(self.model, num_samples, seq_len, nfe, g, self.scfg, amp=self.amp)
        self.last_nfe = stats["calls"]
        self.last_split = stats
        return x.cpu()

    def bound_bpc(self, tokens: torch.Tensor, seed: int) -> dict:
        return mdlm_term_nelbo_bpc(self.model, tokens, seed, n_mc=self.bound_mc, amp=self.amp)

    def info(self) -> dict:
        if self._sha256 is None:
            self._sha256 = sha256_file(self.ckpt_path)
        train_cfg = self.meta.get("train_cfg") or {}
        eps_tr = self.model.cfg.sampling_eps_training
        return {
            "kind": "proseco",
            "implementation": "reimplemented (dsd.proseco) after kuleshov-group/proseco; "
                              "DiT backbone ported from kuleshov-group/mdlm",
            "checkpoint": str(self.ckpt_path),
            "checkpoint_sha256": self._sha256,
            "weights": "ema" if self.use_ema else "raw",
            "step": self.meta.get("step"),
            "val_select_value": self.meta.get("val_bpc"),
            "select_metric": train_cfg.get("select_metric"),
            "train_seed": train_cfg.get("seed"),
            "smoke": bool(train_cfg.get("smoke", False)),
            "num_params": self.model.num_params(),
            "model_cfg": self.meta.get("model_cfg"),
            "sampler": "ProSeCo: ancestral unmasking (uniform time grid 1 -> 0, last step unmasks by "
                       "sampling) interleaved with corrector loops; float64 categorical",
            "sampler_cfg": asdict(self.scfg),
            "nfe_rule": NFE_RULE,
            "nfe_split": self.last_split,
            "bound": None if self.bound == "none" else (
                f"MDLM-term NELBO of the tied network (SUBS, t in [{self.model.cfg.sampling_eps}, 1], "
                f"{self.bound_mc} (t, mask) draw(s) per sequence). NOT a bound for sampling with corrector "
                f"steps; the paper reports none. The network was trained only for t >= {eps_tr}; "
                "'untrained_t_part_bpc' is the part of the estimate from t below that."),
            "amp_bf16": self.amp and self.device.type == "cuda",
        }


def make_proseco(ckpt: str, **kwargs) -> ProSeCoSampler:
    """Factory for ``--sampler dsd.proseco:make_proseco --sampler-arg ckpt=...``."""
    return ProSeCoSampler(ckpt, **kwargs)
