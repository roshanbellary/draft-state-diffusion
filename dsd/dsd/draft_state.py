"""Draft-state diffusion with teacher-free draft kernels (uniform / spiked).

Every position moves final -> draft -> mask in the forward process:

    (x_i, F)  --draft-->  (d_i, D)  --mask-->  M

The draft value ``d_i`` is drawn once per sequence from

    K(d | x) = p * 1[d = x] + (1 - p) / (V - 1) * 1[d != x]

``p = 1/V`` is the uniform kernel (d ~ Uniform(V)); ``p = 0.5`` is the spiked
kernel. No teacher is involved, so the partition gap I(A; d | x) of the outline
is zero and the corrected bound below is the fully marginal NELBO.

Continuous time, t in [0, 1], with stage marginals

    alpha(t) = (1 - t)^2      P(final)
    beta(t)  = 2 t (1 - t)    P(draft)
    m(t)     = t^2            P(mask)

(forward hazards 2/(1-t) for F->D and 1/(1-t) for D->M, exact endpoints).
The exact reverse rates are M->D at 2/t (target d_i) and D->F at 1/t
(target x_i), and the stage terms cancel (outline Eq. 10), leaving

    L(x, d) = E_t E_{z_t} sum_i [ 1[M] (2/t) (-log p(d_i | z_t))
                                 + 1[D] (1/t) (-log p(x_i | z_t)) ]

Reported bound (outline Eq. 12-13 with a uniform pi~):

    B(x) = E_d L(x, d) - H(d | x),   H(d | x) = n * [h(1 - p) + (1 - p) log(V - 1)]

with h the binary entropy (H = n log V for the uniform kernel). Every token
passes through the draft stage once (E int 1[M] 2/t dt = 1), so in the uniform
arm the optimal mask term equals the credit exactly.

Network: the MDLM DiT, unchanged except that the input embedding has 2V + 1
rows: ids 0..V-1 are finals, V..2V-1 drafts (draft of v is V + v), 2V is the
mask. One V-way output head is shared: at a mask it is read as the proposal
p(d_i | z_t), at a draft as the review p(x_i | z_t). Finals are never scored.

Padding (LM1B, MDLM ``data=lm1b``): pad positions are noised and fed to the
network like any token but carry no loss and no credit; the loss is averaged
over non-pad tokens of the batch, as upstream.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dit import DiT, DiTConfig
from .ema import EMA
from .mdlm import LN2, autocast, make_generator, sample_categorical, save_checkpoint  # noqa: F401

FINAL, DRAFT, MASK = 0, 1, 2
RENOISE_SOURCES = ("uniform", "self")
LM1B_VOCAB = 30522


def backbone_for(num_classes: int) -> DiTConfig:
    return DiTConfig(vocab_size=2 * num_classes + 1, out_dim=num_classes)


@dataclass
class DraftStateConfig:
    backbone: DiTConfig = field(default_factory=lambda: backbone_for(LM1B_VOCAB))
    num_classes: int = LM1B_VOCAB  # V; final ids [0, V), draft ids [V, 2V), mask 2V
    draft_correct_prob: float | None = None  # p = P(d = x); None = uniform kernel (p = 1/V)
    seq_len: int = 128
    pad_id: int | None = 0  # positions with x == pad_id carry no loss (None: every position counts)
    time_conditioning: bool = False  # MDLM default; True feeds t to the network
    # "kernel": draft value d ~ K(.|x) fixed per sequence, bound with credit H(d|x) (above).
    # "copy": F->D copies x, then the draft re-noises to Uniform(V) at rate ``renoise_rate``
    #         while in D (see "copy process" below and enumeration/copy_enum.py); no credit.
    process: str = "kernel"
    renoise_rate: float = 0.0  # g, copy process only; g = 0 is MDLM with a confirm step
    # copy process, what a re-noised draft shows: "uniform" (exact ELBO) or "self": a draw
    # from the model's own proposal at that position (no grad), the noisy drafts and masks
    # hidden from it. "self" trains a time-weighted denoising objective, not a bound.
    renoise_source: str = "uniform"
    sampling_eps: float = 1e-3  # smallest training time, as MDLM
    antithetic_sampling: bool = True

    def __post_init__(self):
        if isinstance(self.backbone, dict):
            self.backbone = DiTConfig(**self.backbone)
        V = self.num_classes
        if self.backbone.vocab_size != 2 * V + 1:
            raise ValueError("backbone.vocab_size must be 2 * num_classes + 1 (finals, drafts, mask)")
        if self.backbone.out_dim != V:
            raise ValueError("backbone.out_dim must be num_classes")
        if self.draft_correct_prob is not None and not 0.0 <= self.draft_correct_prob <= 1.0:
            raise ValueError("draft_correct_prob must be in [0, 1]")
        if self.process not in ("kernel", "copy"):
            raise ValueError("process must be 'kernel' or 'copy'")
        if self.renoise_rate < 0 or (self.renoise_rate > 0 and self.process != "copy"):
            raise ValueError("renoise_rate must be >= 0 and needs process: copy")
        if self.renoise_source not in RENOISE_SOURCES:
            raise ValueError(f"renoise_source must be one of {RENOISE_SOURCES}")

    @property
    def p_correct(self) -> float:
        return 1.0 / self.num_classes if self.draft_correct_prob is None else float(self.draft_correct_prob)

    @staticmethod
    def from_dict(d: dict) -> "DraftStateConfig":
        d = dict(d)
        V = int(d.get("num_classes", LM1B_VOCAB))
        backbone = {**asdict(backbone_for(V)), **(d.pop("backbone", None) or {})}
        return DraftStateConfig(backbone=DiTConfig(**backbone), **d)


# --------------------------------------------------------------------------
# schedule and kernel
# --------------------------------------------------------------------------
def alpha(t):
    return (1 - t) ** 2


def beta(t):
    return 2 * t * (1 - t)


def mask_prob(t):
    return t ** 2


def binary_entropy(q: float) -> float:
    if q <= 0.0 or q >= 1.0:
        return 0.0
    return -q * math.log(q) - (1 - q) * math.log(1 - q)


def draft_entropy(p: float, V: int) -> float:
    """H(d | x) per token in nats for K(d|x) = p 1[d=x] + (1-p)/(V-1) 1[d!=x]."""
    return binary_entropy(1 - p) + (1 - p) * math.log(V - 1)


# --------------------------------------------------------------------------
# copy process (process: copy)
#
#   F(x) --2/(1-t)--> D(x) --g (to Uniform(V))--> D(v') ... --1/(1-t)--> M
#
# Stage marginals alpha, beta, m as above. The share of D still showing x is
# c(t) = (1 - e^{-gt}) / (gt), so q_t(D(v) | x) = beta c 1[v=x] + beta (1-c)/V.
# The bound is the continuous-time ELBO with model reverse rates averaged over
# the network's p(x_i | z_t) (the head means "posterior of x" at every
# position); per token it is copy_token_loss. No credit is subtracted.
# Exact checks: enumeration/copy_checks.py.
# --------------------------------------------------------------------------
def _one_minus_clean(t: torch.Tensor, g: float) -> torch.Tensor:
    """1 - c(t) = (gt - 1 + e^{-gt}) / (gt), float64, series for small gt."""
    t = t.double()
    if g == 0:
        return torch.zeros_like(t)
    gt = g * t
    series = gt / 2 - gt ** 2 / 6 + gt ** 3 / 24
    exact = (gt + torch.expm1(-gt)) / gt.clamp_min(1e-300)
    return torch.where(gt < 1e-4, series, exact)


def self_renoise_rates(pv: torch.Tensor, t: float, g: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Model reverse rates of a draft D(v) under self re-noise (renoise_source: self).

    Forward: re-noise at rate g to a draw from a kernel pi (the model's own
    proposal). Exact conditional reverse rates by Bayes on q_t(D(v)|x) =
    beta_c 1[v=x] + beta_n pi(v), averaged over p(x | z_t) with pi ~ p:

      D(v) -> F(v):   p_v 2(1-t) / (beta_c + beta_n p_v)
      D(v) -> D(v'):  g p_v' K_v,   K_v = p_v^2 beta_n/(beta_c + beta_n p_v) + beta_c/beta_n + 1 - p_v

    (the p_v'^2 terms cancel), so a switch draws v' from p without v at total
    rate g K_v (1 - p_v). Returns (finalize rate, total switch rate), float64.
    """
    pv = pv.double()
    if g == 0:
        b = 2 * t * (1 - t)
        return pv * 2 * (1 - t) / b, torch.zeros_like(pv)
    bt = 2 * t * (1 - t)
    omc = float(_one_minus_clean(torch.tensor([t], dtype=torch.float64), g)[0])
    bc, bn = bt * (1 - omc), bt * omc
    rate_f = pv * 2 * (1 - t) / (bc + bn * pv)
    K = pv ** 2 * bn / (bc + bn * pv) + bc / bn + 1 - pv
    return rate_f, g * K * (1 - pv)


def copy_token_loss(logp: torch.Tensor, x: torch.Tensor, shown: torch.Tensor, is_mask: torch.Tensor,
                    t: torch.Tensor, g: float, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Per-token ELBO integrand (nats per unit time) of the copy process.

    logp (N, V) network log-probabilities of x_i; x (N,) data; shown (N,) the
    draft value (ignored at masks); is_mask (N,) bool (False = draft); t (N,).
    ``dtype``: float64 (default) or float32 for large vocabularies; the
    formulas avoid cancellation, so float32 is accurate to ~1e-6 relative.
    """
    N, V = logp.shape
    lp = logp.to(dtype)
    omc = _one_minus_clean(t, g).to(dtype)
    t = t.to(dtype)
    c = 1 - omc
    out = torch.zeros(N, dtype=dtype, device=logp.device)
    m = is_mask
    if m.any():  # M -> D(v) at total rate 2/t, value distribution c p + (1-c)/V
        lpm, cm, xm, tm = lp[m], c[m], x[m], t[m]
        u = omc[m] / V
        pos = u > 0
        log_u = torch.where(pos, torch.log(u.clamp_min(1e-300)), torch.full_like(u, -math.inf))
        logw = torch.logaddexp(torch.log(cm)[:, None] + lpm, log_u[:, None])
        logw_x = logw.gather(1, xm[:, None])[:, 0]
        neg_ent = (cm + u) * torch.log(cm + u) + torch.where(pos, (V - 1) * u * log_u, 0.0)
        cross = cm * logw_x + torch.where(pos, u * logw.sum(1), 0.0)
        out[m] = 2.0 / tm * (neg_ent - cross)
    d = ~m
    if d.any():  # D(v) -> F(v) (only if v = x), and D(v) -> D(v') (undo a re-noise)
        lpd, xd, vd, td = lp[d], x[d], shown[d], t[d]
        b = 2 * td * (1 - td)
        bn = b * omc[d]
        A, B = b - bn + bn / V, bn / V
        rho = 2 * (1 - td) / A
        lpv = lpd.gather(1, vd[:, None])[:, 0]
        pv = lpv.exp()
        hit = vd == xd
        o = pv * rho - torch.where(hit, rho * (1 + lpv), 0.0)
        if g > 0:
            r, k, kinv = g / V, A / B, B / A
            K = (V - 1) * (1 - kinv) + (k - 1)
            s = (pv * kinv - torch.expm1(lpv))[:, None] + lpd.exp() * (k - 1)[:, None]
            logs = torch.log(s)
            sum_log_others = logs.sum(1) - logs.gather(1, vd[:, None])[:, 0]
            hit_term = -torch.expm1(lpv) * K + kinv * ((V - 1) * torch.log(kinv) - sum_log_others)
            logs_x = logs.gather(1, xd[:, None])[:, 0]
            miss_term = -pv * K + k * (torch.log(k) - logs_x) - (sum_log_others - logs_x)
            o = o + r * torch.where(hit, hit_term, miss_term)
        out[d] = o
    return out


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class DraftState(nn.Module):
    def __init__(self, cfg: DraftStateConfig):
        super().__init__()
        self.cfg = cfg
        self.num_classes = cfg.num_classes
        self.mask_id = 2 * cfg.num_classes
        self.backbone = DiT(cfg.backbone)

    @property
    def device(self) -> torch.device:
        return self.backbone.vocab_embed.embedding.device

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def credit_per_token(self) -> float:
        if self.cfg.process == "copy":
            return 0.0
        return draft_entropy(self.cfg.p_correct, self.num_classes)

    # ---- forward process -------------------------------------------------
    def sample_t(self, n: int, generator=None, device=None) -> torch.Tensor:
        device = self.device if device is None else device
        u = torch.rand(n, generator=generator, device=device)
        if self.cfg.antithetic_sampling:
            u = (u / n + torch.arange(n, device=device) / n) % 1
        return (1 - self.cfg.sampling_eps) * u + self.cfg.sampling_eps

    def sample_eval_t(self, n: int, generator=None, device=None) -> torch.Tensor:
        """Stratified times on (0, 1] for held-out bounds: t = 1 - u, no eps
        truncation. Both integrands (2t CE and 2(1-t) CE in expectation) are
        bounded, so this estimates the full integral; truncating at eps would
        add about eps * mask term (+1% PPL in the uniform arm)."""
        device = self.device if device is None else device
        u = (torch.rand(n, generator=generator, device=device) + torch.arange(n, device=device)) / n
        return (1.0 - u).clamp(min=1e-12, max=1.0)

    def sample_drafts(self, x0: torch.Tensor, generator=None) -> torch.Tensor:
        """d ~ K(. | x0) per position: x0 w.p. p, else uniform over V \\ {x0}."""
        V = self.num_classes
        if self.cfg.draft_correct_prob is None:  # uniform kernel, exactly 1/V on every value
            return torch.randint(0, V, x0.shape, generator=generator, device=x0.device)
        keep = torch.rand(x0.shape, generator=generator, device=x0.device) < self.cfg.p_correct
        r = torch.randint(0, V - 1, x0.shape, generator=generator, device=x0.device)
        other = r + (r >= x0).long()
        return torch.where(keep, x0, other)

    def q_zt(self, x0: torch.Tensor, d: torch.Tensor, t: torch.Tensor, generator=None):
        """Sample z_t given x0, drafts d and times t (B,). Returns (ids, stage).

        Kernel process: a draft shows the kernel draw ``d``. Copy process: it
        shows x0 with probability c(t), else a Uniform(V) value (``d`` unused)."""
        u = torch.rand(x0.shape, generator=generator, device=x0.device)
        a, b = alpha(t)[:, None], beta(t)[:, None]
        stage = torch.where(u < a, FINAL, torch.where(u < a + b, DRAFT, MASK))
        if self.cfg.process == "copy":
            omc = _one_minus_clean(t, self.cfg.renoise_rate)[:, None]
            noisy = torch.rand(x0.shape, generator=generator, device=x0.device, dtype=torch.float64) < omc
            rnd = torch.randint(0, self.num_classes, x0.shape, generator=generator, device=x0.device)
            draft_ids = torch.where(noisy, rnd, x0) + self.num_classes
        else:
            draft_ids = d + self.num_classes
        ids = torch.where(stage == FINAL, x0, torch.where(stage == DRAFT, draft_ids, self.mask_id))
        return ids, stage

    # ---- network -----------------------------------------------------------
    def logits(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """(B, L, V): proposal at masks, review at drafts. One backbone call."""
        cond = t.float() if self.cfg.time_conditioning else torch.zeros_like(t, dtype=torch.float32)
        return self.backbone(z, cond)

    def valid_mask(self, x0: torch.Tensor) -> torch.Tensor:
        if self.cfg.pad_id is None:
            return torch.ones_like(x0, dtype=torch.bool)
        return x0 != self.cfg.pad_id

    # ---- objective ---------------------------------------------------------
    def nll(self, x0: torch.Tensor, generator=None, t: torch.Tensor | None = None) -> dict:
        """One Monte-Carlo sample of the (uncorrected) continuous-time NELBO.

        Returns per-position nats (B, L): ``mask_term`` = (2/t)(-log p(d_i))
        at masks, ``draft_term`` = (1/t)(-log p(x_i)) at drafts, zero
        elsewhere and at pad positions; ``valid`` (B, L) bool; ``t``; ``z``;
        ``stage``.
        """
        B = x0.shape[0]
        if t is None:
            t = self.sample_t(B, generator, x0.device)
        if self.cfg.process == "copy" and self.cfg.renoise_source == "self":
            return self._nll_self(x0, t, generator)
        d = self.sample_drafts(x0, generator)
        z, stage = self.q_zt(x0, d, t, generator)
        logits = self.logits(z, t)
        valid = self.valid_mask(x0)
        sel = (stage != FINAL) & valid
        if self.cfg.process == "copy":
            V = self.num_classes
            tt = t[:, None].expand_as(x0)
            per = torch.zeros(x0.shape, dtype=torch.float32, device=x0.device)
            per[sel] = copy_token_loss(F.log_softmax(logits[sel].float(), -1), x0[sel],
                                       (z[sel] - V).clamp(0, V - 1), stage[sel] == MASK,
                                       tt[sel], self.cfg.renoise_rate).float()
            return {"mask_term": torch.where(stage == MASK, per, 0.0),
                    "draft_term": torch.where(stage == DRAFT, per, 0.0),
                    "valid": valid, "t": t, "z": z, "stage": stage}
        target = torch.where(stage == MASK, d, x0)
        ce = torch.zeros(x0.shape, dtype=torch.float32, device=x0.device)
        ce[sel] = F.cross_entropy(logits[sel].float(), target[sel], reduction="none")
        inv_t = (1.0 / t.float())[:, None]
        mask_term = torch.where(stage == MASK, 2.0 * inv_t * ce, 0.0)
        draft_term = torch.where(stage == DRAFT, inv_t * ce, 0.0)
        return {"mask_term": mask_term, "draft_term": draft_term, "valid": valid,
                "t": t, "z": z, "stage": stage}

    def self_noised(self, x0: torch.Tensor, t: torch.Tensor, generator=None):
        """z_t of the copy process with self re-noise: stages as usual; a draft
        shows x w.p. c(t), else a draw from the model's own proposal (one
        no-grad pass with the noisy drafts and the masks hidden). Returns (z, stage)."""
        V = self.num_classes
        u = torch.rand(x0.shape, generator=generator, device=x0.device)
        a, b = alpha(t)[:, None], beta(t)[:, None]
        stage = torch.where(u < a, FINAL, torch.where(u < a + b, DRAFT, MASK))
        omc = _one_minus_clean(t, self.cfg.renoise_rate)[:, None]
        noisy = (stage == DRAFT) & (torch.rand(x0.shape, generator=generator, device=x0.device,
                                                dtype=torch.float64) < omc)
        z = torch.where(stage == FINAL, x0, torch.where(stage == DRAFT, x0 + V, self.mask_id))
        if noisy.any():
            ctx = torch.where(noisy, self.mask_id, z)
            with torch.no_grad():
                probs = torch.softmax(self.logits(ctx, t)[noisy].float(), -1)
            z = z.clone()
            z[noisy] = sample_categorical(probs, generator) + V
        return z, stage

    def _nll_self(self, x0: torch.Tensor, t: torch.Tensor, generator=None) -> dict:
        """Self re-noise objective: cross-entropy toward x at masks (weight 2/t)
        and drafts (weight 1/t). Its optimum is p(x_i | z_t) under this
        corruption, which the sampler's rates use; it is not a bound."""
        z, stage = self.self_noised(x0, t, generator)
        logits = self.logits(z, t)
        valid = self.valid_mask(x0)
        sel = (stage != FINAL) & valid
        ce = torch.zeros(x0.shape, dtype=torch.float32, device=x0.device)
        ce[sel] = F.cross_entropy(logits[sel].float(), x0[sel], reduction="none")
        inv_t = (1.0 / t.float())[:, None]
        return {"mask_term": torch.where(stage == MASK, 2.0 * inv_t * ce, 0.0),
                "draft_term": torch.where(stage == DRAFT, inv_t * ce, 0.0),
                "valid": valid, "t": t, "z": z, "stage": stage}

    def loss(self, x0: torch.Tensor, generator=None) -> tuple[torch.Tensor, dict]:
        """Training loss: uncorrected NELBO in nats per non-pad token of the
        batch (the credit is a constant and does not change gradients)."""
        out = self.nll(x0, generator)
        n = out["valid"].sum().clamp(min=1)
        mask_t = out["mask_term"].sum() / n
        draft_t = out["draft_term"].sum() / n
        loss = mask_t + draft_t
        credit = self.credit_per_token()
        return loss, {"mask_term": mask_t.detach(), "draft_term": draft_t.detach(),
                      "bound_bits": (loss.detach() - credit) / LN2}


# --------------------------------------------------------------------------
# held-out bound
# --------------------------------------------------------------------------
@torch.no_grad()
def nelbo_terms(model: DraftState, tokens: torch.Tensor, seed: int, n_mc: int = 1,
                amp: bool = False) -> dict:
    """Per-sequence sums (float64, CPU): ``mask``, ``draft`` (nats, averaged
    over ``n_mc`` draws) and ``count`` (non-pad tokens). Times are stratified
    over the batch and assigned in random order, as ``dsd.mdlm.nelbo_bpc``."""
    device = model.device
    x0 = tokens.to(device).long()
    B = x0.shape[0]
    g = make_generator(seed, device)
    t_all = model.sample_eval_t(B * n_mc, g, device)
    t_all = t_all[torch.randperm(B * n_mc, generator=g, device=device)].view(n_mc, B)
    mask = torch.zeros(B, dtype=torch.float64, device=device)
    draft = torch.zeros_like(mask)
    count = model.valid_mask(x0).double().sum(1)
    for j in range(n_mc):
        with autocast(device, amp):
            out = model.nll(x0, g, t=t_all[j])
        mask += out["mask_term"].double().sum(1)
        draft += out["draft_term"].double().sum(1)
    return {"mask": (mask / n_mc).cpu(), "draft": (draft / n_mc).cpu(), "count": count.cpu()}


def estimate_nelbo(model: DraftState, blocks, batch_size: int = 512, seed: int = 0,
                   n_mc: int = 1, amp: bool = False) -> dict:
    """Token-weighted held-out bound over an (N, L) array (as MDLM's val/test
    metric: total nats / total non-pad tokens). Puts the model in eval mode
    for the duration."""
    blocks = np.asarray(blocks)
    was_training = model.training
    model.eval()
    tot = {"mask": 0.0, "draft": 0.0, "count": 0.0}
    for i, start in enumerate(range(0, len(blocks), batch_size)):
        batch = torch.from_numpy(blocks[start: start + batch_size].astype(np.int64))
        batch_seed = int(np.random.SeedSequence([int(seed), i]).generate_state(1)[0])
        r = nelbo_terms(model, batch, batch_seed, n_mc, amp)
        for k in tot:
            tot[k] += float(r[k].sum())
    model.train(was_training)
    n = max(tot["count"], 1.0)
    credit = model.credit_per_token()
    unc = (tot["mask"] + tot["draft"]) / n
    bound = unc - credit
    return {
        "tokens": int(tot["count"]), "sequences": int(len(blocks)),
        "mask_term_nats": tot["mask"] / n, "draft_term_nats": tot["draft"] / n,
        "uncorrected_nats": unc, "credit_nats": credit,
        "nelbo_nats": bound, "nelbo_bits": bound / LN2,
        "ppl": math.exp(bound) if bound < 700 else None,
    }


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------
@torch.no_grad()
def sample(model: DraftState, num_samples: int, seq_len: int, nfe: int, generator=None,
           amp: bool = False, temperature: float = 1.0) -> tuple[torch.Tensor, int, dict]:
    """Reverse sampler with exactly ``nfe`` network calls (nfe >= 2).

    Uniform grid 1 = t_0 > ... > t_nfe = 0. Between t and s the exact
    per-position stage posterior of the forward chain is

        from M:  stay s^2/t^2,  -> D 2s(t-s)/t^2,  -> F (t-s)^2/t^2
        from D:  stay s/t,      -> F (t-s)/t

    Each position makes at most one transition per step: M->F mass is folded
    into M->D (a token is always reviewed before it is final), and in the
    second-to-last step every remaining mask becomes a draft, so the last
    step (s = 0, D->F with probability 1) leaves only finals. Drafts are drawn
    from the network output at masks, finals from the output at drafts;
    finals never change. Float64 probabilities.

    Returns (ids (num_samples, seq_len) in [0, V), calls, stats) where stats
    counts reviews and how many changed the draft value.
    """
    if nfe < 2:
        raise ValueError("the draft-state sampler needs nfe >= 2 (propose, then review)")
    if model.cfg.process == "copy":
        return sample_copy(model, num_samples, seq_len, nfe, generator, amp, temperature)
    device = model.device
    V = model.num_classes
    z = torch.full((num_samples, seq_len), model.mask_id, dtype=torch.int64, device=device)
    stage = torch.full_like(z, MASK)
    draft_val = torch.zeros_like(z)
    ts = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64, device=device)
    calls, reviewed, changed = 0, 0, 0
    for i in range(nfe):
        t, s = ts[i], ts[i + 1]
        with autocast(device, amp):
            logits = model.logits(z, t.float().expand(num_samples))
        calls += 1
        probs = torch.softmax(logits.double() / temperature, dim=-1)
        tok = sample_categorical(probs, generator)
        u = torch.rand(z.shape, generator=generator, device=device, dtype=torch.float64)
        p_md = 1.0 if i >= nfe - 2 else float(1 - (s / t) ** 2)
        p_df = float((t - s) / t)
        go_d = (stage == MASK) & (u < p_md)
        go_f = (stage == DRAFT) & (u < p_df)
        reviewed += int(go_f.sum())
        changed += int((go_f & (tok != draft_val)).sum())
        z = torch.where(go_d, tok + V, torch.where(go_f, tok, z))
        draft_val = torch.where(go_d, tok, draft_val)
        stage = torch.where(go_d, DRAFT, torch.where(go_f, FINAL, stage))
    if (stage != FINAL).any():  # unreachable by construction
        raise RuntimeError("non-final positions left after the last step")
    return z, calls, {"reviewed": reviewed, "changed": changed,
                      "changed_frac": changed / max(reviewed, 1)}


@torch.no_grad()
def sample_copy(model: DraftState, num_samples: int, seq_len: int, nfe: int, generator=None,
                amp: bool = False, temperature: float = 1.0) -> tuple[torch.Tensor, int, dict]:
    """Reverse sampler of the copy process with exactly ``nfe`` network calls.

    Uniform grid 1 = t_0 > ... > t_nfe = 0, model rates of ``copy_token_loss``
    frozen at the start of each step:

      M -> D(v): stage move w.p. 1 - s^2/t^2 (exact), v ~ c(t) p + (1 - c(t))/V
      D(v):      F(v) at rate p_v rho, D(v') at rate (g/V) s_v' (v' != v);
                 one jump w.p. 1 - exp(-lambda t log(t/s)) (exact when the
                 rates scale as 1/t, as at g = 0), destination by rate.

    As in ``sample``: masks left before the last step all become drafts, and
    in the last step every draft jumps once and is finalized at its value.
    Stats: ``reviewed`` (D -> F moves), ``changed`` (D -> D re-draws).
    """
    device = model.device
    V, g = model.num_classes, model.cfg.renoise_rate
    z = torch.full((num_samples, seq_len), model.mask_id, dtype=torch.int64, device=device)
    stage = torch.full_like(z, MASK)
    ts = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64, device=device)
    calls, reviewed, changed = 0, 0, 0
    for i in range(nfe):
        t, s = float(ts[i]), float(ts[i + 1])
        with autocast(device, amp):
            logits = model.logits(z, torch.full((num_samples,), t, device=device))
        calls += 1
        logp = torch.log_softmax(logits.double() / temperature, dim=-1)
        p = logp.exp()
        last = i == nfe - 1
        u = torch.rand(z.shape, generator=generator, device=device, dtype=torch.float64)
        new_z, new_stage = z.clone(), stage.clone()
        # drafts
        dm = stage == DRAFT
        if dm.any():
            pd, lpd = p[dm], logp[dm]
            v = z[dm] - V
            tt = torch.full((pd.shape[0],), t, dtype=torch.float64, device=device)
            b = 2 * tt * (1 - tt)
            bn = b * _one_minus_clean(tt, g)
            A, B = b - bn + bn / V, bn / V
            pv = pd.gather(1, v[:, None])[:, 0]
            rates = torch.zeros(pd.shape[0], V + 1, dtype=torch.float64, device=device)
            rates[:, V] = pv * 2 * (1 - tt) / A  # -> F(v)
            if model.cfg.renoise_source == "self":  # switch target: p without v
                rate_f, rate_s = self_renoise_rates(pv, t, g)
                rates[:, V] = rate_f
                rates[:, :V] = pd * (rate_s / (1 - pv).clamp_min(1e-300))[:, None]
                rates.scatter_(1, v[:, None], 0.0)
            elif g > 0:
                k, kinv = A / B, B / A
                sv = (pv * kinv - torch.expm1(lpd.gather(1, v[:, None])[:, 0]))[:, None] + pd * (k - 1)[:, None]
                rates[:, :V] = (g / V) * sv
                rates.scatter_(1, v[:, None], 0.0)
            lam = rates.sum(1)
            jump = torch.ones_like(lam, dtype=torch.bool) if last else \
                u[dm] < -torch.expm1(-lam * t * math.log(t / s))
            dest = sample_categorical(rates / lam.clamp_min(1e-300)[:, None], generator)
            to_f = jump & ((dest == V) | torch.tensor(last, device=device))
            to_d = jump & (dest < V) & ~to_f
            val = torch.where(dest < V, dest, v)
            zd = torch.where(to_f, val, torch.where(to_d, val + V, z[dm]))
            new_z[dm] = zd
            new_stage[dm] = torch.where(to_f, FINAL, DRAFT)
            reviewed += int(to_f.sum())
            changed += int((jump & (dest < V)).sum())
        # masks
        mm = stage == MASK
        if mm.any():
            c = 1 - float(_one_minus_clean(torch.tensor([t], dtype=torch.float64), g)[0])
            if model.cfg.renoise_source == "self":
                c = 1.0  # target c p + (1 - c) pi with pi ~ p is p itself
            prop = c * p[mm] + (1 - c) / V
            tok = sample_categorical(prop, generator)
            p_md = 1.0 if i >= nfe - 2 else 1 - (s / t) ** 2
            go = u[mm] < p_md
            new_z[mm] = torch.where(go, tok + V, z[mm])
            new_stage[mm] = torch.where(go, DRAFT, MASK)
        z, stage = new_z, new_stage
    if (stage != FINAL).any():
        raise RuntimeError("non-final positions left after the last step")
    return z, calls, {"reviewed": reviewed, "changed": changed,
                      "changed_frac": changed / max(reviewed, 1)}


# --------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------
def load_draft_state(path: str | Path, device="cpu", use_ema: bool = True) -> tuple[DraftState, dict]:
    """Frozen model (eval mode, no grad) and the checkpoint's metadata."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = DraftState(DraftStateConfig.from_dict(ckpt["model_cfg"]))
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


__all__ = ["DraftState", "DraftStateConfig", "estimate_nelbo", "nelbo_terms", "sample",
           "load_draft_state", "save_checkpoint", "draft_entropy", "alpha", "beta", "mask_prob"]
