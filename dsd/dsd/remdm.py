"""ReMDM remasking samplers (Wang et al. 2025, "Remasking Discrete Diffusion
Models with Inference-Time Scaling") on top of a frozen ``dsd.mdlm.MDLM``.

ReMDM is a sampler only: it runs on an MDLM checkpoint without retraining and
lets already-unmasked tokens be masked again. This is a **reimplementation**
of the update rules in upstream ``kuleshov-group/remdm``
(``diffusion.py::_ddpm_caching_update`` and ``_dfm_caching_update``); nothing
is imported from there. Deviations are listed in ``dsd/docs/remdm.md``.

One reverse step t -> s, with m_t the probability that a token is masked at
time t, alpha_t = 1 - m_t, x_theta = p(x0_i | z_t) and remasking probability
sigma (paper eq. 6):

    z_t unmasked:  stays with 1 - sigma, is masked with sigma
    z_t masked:    takes a symbol from x_theta with
                       (alpha_s - (1 - sigma) alpha_t) / (1 - alpha_t)
                   stays masked with
                       (1 - alpha_s - sigma alpha_t) / (1 - alpha_t)

    0 <= sigma <= sigma_max = min(1, (1 - alpha_s) / alpha_t)

sigma = 0 is the MDLM ancestral step. Strategies (``ReMDMConfig.strategy``):

    mdlm     sigma = 0
    cap      sigma = min(eta, sigma_max)
    rescale  sigma = eta * sigma_max
    conf     sigma_i = eta * softmax_i(-confidence) * sigma_max at unmasked
             positions (confidence = model probability of the token when it
             was unmasked), 0 at masked ones; eta = 1 is upstream
    loop     three phases on a piecewise-linear schedule: MDLM steps up to
             alpha_on while t > t_on, then alpha held at alpha_on with
             sigma = eta while t_off <= s < t <= t_on, then MDLM steps to
             alpha = 1
    fb       forward-backward corrector, sigma = (alpha_s - alpha_t) / alpha_t
    dfm      discrete-flow-matching corrector,
             sigma = beta_t (alpha_s - alpha_t) / alpha_t,
             beta_t = dfm_scale * (t (1 - t)) ** dfm_power

Every sigma is clamped to [0, sigma_max]. The time grid is the one of
``dsd.mdlm.ancestral_sample``: ``nfe`` uniform steps from t = 1 to t = 0, one
network call per step, no caching. On the last step alpha_s = 1, so
sigma_max = 0 (no remasking) and every masked position is unmasked by
*sampling* from x_theta: the output never contains the mask id and no
clean-up call is spent.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .adapters import MDLMSampler
from .mdlm import MDLM, autocast, make_generator, sample_categorical
from .noise import LogLinearNoise

STRATEGIES = ("mdlm", "cap", "rescale", "conf", "loop", "fb", "dfm")
_ALIASES = {"forward-backward": "fb", "forward_backward": "fb"}

# eta from upstream's scripts/remdm-*.sh, which sample OpenWebText at length
# 1024 with 1024 steps. They are placeholders here, not tuned values: at
# NFE 8-64 they remask almost nothing (see docs/remdm.md).
UPSTREAM_ETA = {"cap": 0.008, "rescale": 0.015, "conf": 1.0, "loop": 0.02}

_TOL = 1e-9  # slack when comparing grid times with t_on / t_off


@dataclass(frozen=True)
class ReMDMConfig:
    strategy: str = "cap"
    eta: float | None = None  # None -> UPSTREAM_ETA[strategy]; unused by mdlm, fb, dfm
    t_on: float = 0.55  # loop: remasking phase is t_off <= s < t <= t_on
    t_off: float = 0.05
    alpha_on: float = 0.9  # loop: fraction unmasked during the remasking phase
    nucleus_p: float = 1.0  # < 1 turns on upstream's nucleus filter (it uses 0.9)
    dfm_scale: float = 10.0  # dfm: beta_t = dfm_scale * (t (1 - t)) ** dfm_power
    dfm_power: float = 0.25

    def __post_init__(self):
        s = str(self.strategy).lower()
        s = _ALIASES.get(s, s)
        if s.startswith("remdm-"):
            s = s[len("remdm-"):]
        if s not in STRATEGIES:
            raise ValueError(f"unknown ReMDM strategy {self.strategy!r}; choose from {STRATEGIES}")
        object.__setattr__(self, "strategy", s)
        eta = UPSTREAM_ETA.get(s) if self.eta is None else float(self.eta)
        object.__setattr__(self, "eta", eta)
        # float(): '--sampler-arg eta=4e-2' reaches us as a YAML string
        for k in ("t_on", "t_off", "alpha_on", "nucleus_p", "dfm_scale", "dfm_power"):
            object.__setattr__(self, k, float(getattr(self, k)))
        if not 0.0 < self.nucleus_p <= 1.0:
            raise ValueError("nucleus_p must be in (0, 1]")
        if s in ("cap", "rescale") and not 0.0 <= eta <= 1.0:
            raise ValueError(f"eta must be in [0, 1] for {s}")
        if s == "conf" and eta < 0.0:
            raise ValueError("eta must be >= 0 for conf")
        if s == "loop":
            if not (0.0 <= self.t_off <= self.t_on < 1.0):
                raise ValueError("loop needs 0 <= t_off <= t_on < 1")
            if not 0.0 < self.alpha_on < 1.0:
                raise ValueError("loop needs 0 < alpha_on < 1")
            bound = min(1.0, (1.0 - self.alpha_on) / self.alpha_on)
            if not 0.0 <= eta <= bound + 1e-12:
                raise ValueError(f"loop needs 0 <= eta <= min(1, (1 - alpha_on) / alpha_on) = {bound:.6g}")
        if s == "dfm" and (self.dfm_scale < 0.0 or self.dfm_power <= 0.0):
            raise ValueError("dfm needs dfm_scale >= 0 and dfm_power > 0")


# --------------------------------------------------------------------------
# schedule
# --------------------------------------------------------------------------
def loop_mask_chance(t: float, t_on: float, t_off: float, alpha_on: float) -> float:
    """Masking probability 1 - alpha(t) of the ReMDM-loop schedule.

    alpha rises linearly from 0 at t = 1 to alpha_on at t = t_on, stays there
    down to t_off, then rises linearly to 1 at t = 0. Continuous in t.
    """
    if t > t_on + _TOL:
        return 1.0 - alpha_on * (1.0 - t) / (1.0 - t_on)
    if t >= t_off - _TOL and t > 0.0:
        return 1.0 - alpha_on
    return (1.0 - alpha_on) * t / t_off if t > 0.0 else 0.0


def _in_loop_plateau(t: float, cfg: ReMDMConfig) -> bool:
    return cfg.t_off - _TOL <= t <= cfg.t_on + _TOL and t > 0.0


def mask_chance(noise: LogLinearNoise, cfg: ReMDMConfig, t: torch.Tensor) -> torch.Tensor:
    """m_t for a 0-dim float64 time: the MDLM schedule (1 - eps) t, or the loop schedule."""
    if cfg.strategy == "loop":
        return torch.tensor(loop_mask_chance(float(t), cfg.t_on, cfg.t_off, cfg.alpha_on),
                            dtype=torch.float64, device=t.device)
    return noise.move_chance(t)


def sigma_max(m_t: torch.Tensor, m_s: torch.Tensor) -> torch.Tensor:
    """Largest valid remasking probability, min(1, (1 - alpha_s) / alpha_t); 1 if alpha_t = 0."""
    alpha_t = 1.0 - m_t
    safe = torch.where(alpha_t > 0, alpha_t, torch.ones_like(alpha_t))
    return torch.where(alpha_t > 0, (m_s / safe).clamp(max=1.0), torch.ones_like(alpha_t))


def step_sigma(cfg: ReMDMConfig, t: torch.Tensor, s: torch.Tensor,
               m_t: torch.Tensor, m_s: torch.Tensor) -> torch.Tensor:
    """Remasking probability of the step t -> s (0-dim float64), already
    clamped to [0, sigma_max]. For ``conf`` this is the per-sequence budget
    that ``confidence_weights`` distributes over the unmasked positions."""
    smax = sigma_max(m_t, m_s)
    alpha_t = 1.0 - m_t
    k = cfg.strategy
    if k == "mdlm":
        sig = torch.zeros_like(smax)
    elif k == "cap":
        sig = torch.full_like(smax, cfg.eta)
    elif k == "rescale":
        sig = cfg.eta * smax
    elif k == "conf":
        sig = smax
    elif k == "loop":
        on = _in_loop_plateau(float(t), cfg) and _in_loop_plateau(float(s), cfg)
        sig = torch.full_like(smax, cfg.eta if on else 0.0)
    else:  # fb, dfm: sigma = beta (alpha_s - alpha_t) / alpha_t
        beta = 1.0 if k == "fb" else cfg.dfm_scale * (t * (1.0 - t)).clamp(min=0.0) ** cfg.dfm_power
        safe = torch.where(alpha_t > 0, alpha_t, torch.ones_like(alpha_t))
        sig = torch.where(alpha_t > 0, beta * (m_t - m_s) / safe, torch.ones_like(alpha_t))
    return torch.minimum(sig.clamp(min=0.0), smax)


def step_plan(noise: LogLinearNoise, cfg: ReMDMConfig, nfe: int,
              device: str | torch.device = "cpu") -> list[dict]:
    """The ``nfe`` steps of the sampler: dicts with 0-dim float64 tensors
    ``t``, ``s``, ``m_t``, ``m_s``, ``sigma`` (see ``step_sigma``) and
    ``sigma_max``. Useful for inspecting a hyperparameter setting."""
    if nfe < 1:
        raise ValueError("nfe must be at least 1")
    ts = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64, device=device)
    plan = []
    for i in range(nfe):
        t, s = ts[i], ts[i + 1]
        m_t, m_s = mask_chance(noise, cfg, t), mask_chance(noise, cfg, s)
        plan.append({"t": t, "s": s, "m_t": m_t, "m_s": m_s,
                     "sigma": step_sigma(cfg, t, s, m_t, m_s), "sigma_max": sigma_max(m_t, m_s)})
    return plan


# --------------------------------------------------------------------------
# one step
# --------------------------------------------------------------------------
def nucleus_filter(p: torch.Tensor, top_p: float) -> torch.Tensor:
    """Upstream's nucleus rule: keep the most likely classes whose cumulative
    probability is <= top_p (always at least the first), renormalize.
    Note that the class that crosses top_p is dropped."""
    if top_p >= 1.0:
        return p
    sorted_p, idx = torch.sort(p, descending=True, dim=-1)
    keep = sorted_p.cumsum(dim=-1) <= top_p
    keep[..., 0] = True
    kept = sorted_p * keep
    kept = kept / kept.sum(dim=-1, keepdim=True)
    return torch.zeros_like(p).scatter_(-1, idx, kept)


def confidence_weights(conf: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
    """ReMDM-conf: softmax of ``conf`` (= minus the decoding confidence) over
    the unmasked positions of each sequence; 0 at masked positions."""
    w = torch.where(masked, torch.zeros_like(conf), conf.exp())
    return w / w.sum(dim=-1, keepdim=True).clamp(min=torch.finfo(w.dtype).tiny)


def transition_weights(p_x0: torch.Tensor, x: torch.Tensor, mask_id: int,
                       m_t: torch.Tensor, m_s: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Unnormalized ReMDM transition, shape (B, L, K + 1); the last class is the mask.

    p_x0   (B, L, K) float64 SUBS probabilities (one-hot at unmasked positions)
    sigma  0-dim or (B, L); callers pass values in [0, sigma_max]

    Rows at masked positions sum to m_t (they are the paper's probabilities
    times 1 - alpha_t), rows at unmasked positions sum to 1. With sigma = 0
    the masked rows are bit-identical to those of ``ancestral_sample``.
    """
    masked = x == mask_id
    sig = torch.as_tensor(sigma, dtype=p_x0.dtype, device=p_x0.device).expand(x.shape)
    back = sig * (1.0 - m_t)  # sigma alpha_t
    sym = torch.where(masked, (m_t - m_s) + back, 1.0 - sig)
    msk = torch.where(masked, m_s - back, sig)
    return torch.cat([p_x0 * sym[..., None], msk[..., None]], dim=-1).clamp(min=0.0)


def transition_probs(p_x0, x, mask_id, m_t, m_s, sigma) -> torch.Tensor:
    w = transition_weights(p_x0, x, mask_id, m_t, m_s, sigma)
    return w / w.sum(dim=-1, keepdim=True)


def _cond_sigma(model: MDLM, cfg: ReMDMConfig, t: torch.Tensor, m_t: torch.Tensor) -> torch.Tensor:
    """Total noise fed to a time-conditioned network (ignored otherwise)."""
    if cfg.strategy == "loop":  # the noise level that has masking probability m_t
        return -torch.log((1.0 - m_t).clamp(min=model.noise.eps))
    return model.noise.total_noise(t)


# --------------------------------------------------------------------------
# sampling loop
# --------------------------------------------------------------------------
@torch.no_grad()
def remdm_sample(model: MDLM, num_samples: int, seq_len: int, nfe: int,
                 cfg: ReMDMConfig | None = None, generator: torch.Generator | None = None,
                 amp: bool = False, stats: dict | None = None) -> tuple[torch.Tensor, int]:
    """ReMDM sampling with exactly ``nfe`` network calls.

    Same contract as ``dsd.mdlm.ancestral_sample``: starts from all masks,
    ``nfe`` uniform steps from t = 1 to t = 0, float64 probabilities and
    categorical draw, one ``torch.multinomial`` call per step. With
    ``strategy="mdlm"`` or eta = 0 (cap, rescale, conf) it returns the same
    ids as ``ancestral_sample`` for the same generator state.

    Returns (ids (num_samples, seq_len) int64 in [0, num_classes), calls).
    If ``stats`` is a dict it receives ``remasked`` (number of unmasked ->
    masked events) and ``remasked_per_token``. The caller is responsible for
    ``model.eval()``.
    """
    cfg = ReMDMConfig() if cfg is None else cfg
    device = model.device
    mask_id = model.mask_id
    x = torch.full((num_samples, seq_len), mask_id, dtype=torch.int64, device=device)
    conf = torch.full((num_samples, seq_len), -math.inf, dtype=torch.float64, device=device)
    calls = remasked = 0
    for step in step_plan(model.noise, cfg, nfe, device):
        m_t, m_s, sigma = step["m_t"], step["m_s"], step["sigma"]
        cond = _cond_sigma(model, cfg, step["t"], m_t).float().expand(num_samples)
        with autocast(device, amp):
            logp = model.log_p_x0(x, cond, dtype=torch.float64)
        calls += 1
        p = nucleus_filter(logp.exp(), cfg.nucleus_p)
        was_masked = x == mask_id
        if cfg.strategy == "conf":
            sigma = torch.minimum(cfg.eta * confidence_weights(conf, was_masked) * sigma, sigma)
        new = sample_categorical(transition_weights(p, x, mask_id, m_t, m_s, sigma), generator)
        now_masked = new == mask_id
        if cfg.strategy == "conf":
            picked = torch.gather(p, -1, new.clamp(max=model.num_classes - 1)[..., None]).squeeze(-1)
            conf = torch.where(was_masked & ~now_masked, -picked, conf)
            conf = torch.where(now_masked, torch.full_like(conf, -math.inf), conf)
        remasked += int((~was_masked & now_masked).sum())
        x = new
    if (x == mask_id).any():  # unreachable: the last step has m_s = 0, hence sigma = 0
        raise RuntimeError("mask ids left after the final sampling step")
    if stats is not None:
        stats["remasked"] = remasked
        stats["remasked_per_token"] = remasked / max(1, num_samples * seq_len)
    return x, calls


# --------------------------------------------------------------------------
# eval adapter
# --------------------------------------------------------------------------
class ReMDMSampler(MDLMSampler):
    """A frozen MDLM checkpoint sampled with ReMDM, behind the interface of
    ``text8_pipeline/samplers.py``.

        python -m dsd.evaluate --sampler dsd.remdm:make_remdm \\
            --sampler-arg ckpt=checkpoints/mdlm_text8/best.pt \\
            --sampler-arg strategy=cap --sampler-arg eta=0.04 \\
            --model remdm-cap --checkpoint seed0 --nfe 8 16 32 64 --seed 0 ...

    Sampler arguments: ``strategy`` (mdlm | cap | rescale | conf | loop | fb |
    dfm), ``eta``, ``t_on``, ``t_off``, ``alpha_on``, ``nucleus_p``,
    ``dfm_scale``, ``dfm_power`` (see ``ReMDMConfig``), plus those of
    ``dsd.adapters.MDLMSampler``: ``device``, ``use_ema``, ``amp``,
    ``bound_mc``. ``bound_bpc`` is inherited: it is the MDLM NELBO of the
    checkpoint and does not depend on the sampler.
    """

    def __init__(self, ckpt: str, strategy: str = "cap", eta: float | None = None,
                 t_on: float = 0.55, t_off: float = 0.05, alpha_on: float = 0.9,
                 nucleus_p: float = 1.0, dfm_scale: float = 10.0, dfm_power: float = 0.25,
                 device: str = "auto", use_ema: bool = True, amp: bool = True, bound_mc: int = 1):
        self.cfg = ReMDMConfig(strategy=strategy, eta=eta, t_on=t_on, t_off=t_off, alpha_on=alpha_on,
                               nucleus_p=nucleus_p, dfm_scale=dfm_scale, dfm_power=dfm_power)
        super().__init__(ckpt, device=device, use_ema=use_ema, amp=amp, bound_mc=bound_mc)
        self.name = f"remdm-{self.cfg.strategy}"
        self.last_stats: dict = {}

    def sample(self, num_samples: int, seq_len: int, nfe: int, seed: int) -> torch.Tensor:
        g = make_generator(seed, self.device)
        self.last_stats = {}
        x, calls = remdm_sample(self.model, num_samples, seq_len, nfe, self.cfg, g,
                                amp=self.amp, stats=self.last_stats)
        self.last_nfe = calls
        return x.cpu()

    def info(self) -> dict:
        c = self.cfg
        used = {"strategy": c.strategy, "nucleus_p": c.nucleus_p}
        if c.strategy in UPSTREAM_ETA:
            used["eta"] = c.eta
        if c.strategy == "loop":
            used.update(t_on=c.t_on, t_off=c.t_off, alpha_on=c.alpha_on)
        if c.strategy == "dfm":
            used.update(dfm_scale=c.dfm_scale, dfm_power=c.dfm_power)
        info = super().info()
        info.update({
            "kind": "remdm",
            "implementation": "reimplemented (dsd.remdm) on a reimplemented MDLM (dsd.mdlm); "
                              "DiT backbone ported from kuleshov-group/mdlm",
            "sampler": f"ReMDM-{c.strategy}, uniform time grid 1 -> 0, sigma clamped to "
                       "[0, min(1, (1 - alpha_s) / alpha_t)], last step unmasks by sampling "
                       "without remasking, float64 categorical, one network call per step",
            "remdm": used,
            "remdm_config": asdict(c),
            "bound": info["bound"] + " (MDLM NELBO of the checkpoint; independent of the sampler)",
        })
        return info


def make_remdm(ckpt: str, **kwargs) -> ReMDMSampler:
    """Factory for ``--sampler dsd.remdm:make_remdm --sampler-arg ckpt=... --sampler-arg strategy=...``."""
    return ReMDMSampler(ckpt, **kwargs)


def describe_plan(nfe: int, cfg: ReMDMConfig | None = None, noise_eps: float = 1e-3) -> np.ndarray:
    """(nfe, 5) float64 array of t, s, alpha_t, alpha_s, sigma per step, for sweeps and docs."""
    cfg = ReMDMConfig() if cfg is None else cfg
    rows = [[float(p["t"]), float(p["s"]), 1 - float(p["m_t"]), 1 - float(p["m_s"]), float(p["sigma"])]
            for p in step_plan(LogLinearNoise(noise_eps), cfg, nfe)]
    return np.asarray(rows)
