"""MDLM (Sahoo et al. 2024) for text8: absorbing-state masked diffusion with
the SUBS parameterization and the continuous-time NELBO.

Vocabulary: ids 0..26 are the text8 symbols (see ``text8_pipeline.data``),
id 27 is the mask. There is no BOS/EOS; a training example is 256 raw
characters. The network reads 28 ids and predicts 27 classes, so the mask can
never be predicted.

Formulas follow upstream ``diffusion.py`` (function names in brackets):

  forward process [q_xt]          each position is masked independently with
                                  probability move_chance(t) = (1 - eps) t
  SUBS [_subs_parameterization]   log p(x0_i | x_t): log-softmax over the 27
                                  symbols at masked positions; a point mass on
                                  x_t,i at unmasked positions
  loss [_forward_pass_diffusion]  -log p(x0_i | x_t) * sigma'(t) / expm1(sigma(t))
                                  = -log p(x0_i | x_t) / t at masked positions,
                                  0 elsewhere, averaged over positions
  time sampling [_sample_t]       stratified ("antithetic") uniform over the
                                  batch, mapped to [sampling_eps, 1]
  ancestral step [_ddpm_update]   a masked position at time t moves to time s
                                  by staying masked with probability
                                  move_chance(s) / move_chance(t), otherwise
                                  taking a symbol drawn from p(x0_i | x_t)

Deliberate differences from upstream are listed in ``dsd/README.md``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .dit import DiT, DiTConfig
from .ema import EMA
from .noise import LogLinearNoise

LN2 = math.log(2.0)
NEG_INF = -1_000_000.0  # upstream's stand-in for log(0)
NUM_SYMBOLS = 27


def _text8_backbone() -> DiTConfig:
    return DiTConfig(vocab_size=NUM_SYMBOLS + 1, out_dim=NUM_SYMBOLS)


@dataclass
class MDLMConfig:
    backbone: DiTConfig = field(default_factory=_text8_backbone)
    num_classes: int = NUM_SYMBOLS  # data symbols; the mask id is num_classes
    seq_len: int = 256  # training block length (the backbone itself is length-agnostic)
    time_conditioning: bool = False  # upstream default: the network is not told sigma
    noise_eps: float = 1e-3  # eps of the log-linear schedule
    sampling_eps: float = 1e-3  # smallest training time
    antithetic_sampling: bool = True

    def __post_init__(self):
        if isinstance(self.backbone, dict):
            self.backbone = DiTConfig(**self.backbone)
        b = self.backbone
        if b.vocab_size != self.num_classes + 1:
            raise ValueError("backbone.vocab_size must be num_classes + 1 (the mask id)")
        out = b.vocab_size if b.out_dim is None else b.out_dim
        if out not in (self.num_classes, self.num_classes + 1):
            raise ValueError("backbone.out_dim must be num_classes, or num_classes + 1 (upstream layout)")

    @staticmethod
    def from_dict(d: dict) -> "MDLMConfig":
        d = dict(d)
        backbone = {**asdict(_text8_backbone()), **(d.pop("backbone", None) or {})}
        return MDLMConfig(backbone=DiTConfig(**backbone), **d)


def make_generator(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    return torch.Generator(device=torch.device(device)).manual_seed(int(seed))


def autocast(device: torch.device, enabled: bool):
    """bf16 autocast on CUDA, a no-op elsewhere."""
    device = torch.device(device)
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=bool(enabled) and device.type == "cuda")


class MDLM(nn.Module):
    def __init__(self, cfg: MDLMConfig):
        super().__init__()
        self.cfg = cfg
        self.num_classes = cfg.num_classes
        self.mask_id = cfg.num_classes
        self.backbone = DiT(cfg.backbone)
        self.noise = LogLinearNoise(cfg.noise_eps)

    @property
    def device(self) -> torch.device:
        return self.backbone.vocab_embed.embedding.device

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ---- forward process -------------------------------------------------
    def sample_t(self, n: int, generator: torch.Generator | None = None,
                 device: str | torch.device | None = None) -> torch.Tensor:
        """n training times in [sampling_eps, 1]; one per stratum if antithetic."""
        device = self.device if device is None else device
        u = torch.rand(n, generator=generator, device=device)
        if self.cfg.antithetic_sampling:
            u = (u / n + torch.arange(n, device=device) / n) % 1
        return (1 - self.cfg.sampling_eps) * u + self.cfg.sampling_eps

    def q_xt(self, x0: torch.Tensor, move_chance: torch.Tensor,
             generator: torch.Generator | None = None) -> torch.Tensor:
        """Mask each position of x0 independently with probability move_chance
        (broadcastable to x0, e.g. shape (B, 1))."""
        move = torch.rand(x0.shape, generator=generator, device=x0.device) < move_chance
        return torch.where(move, self.mask_id, x0)

    # ---- denoiser ----------------------------------------------------------
    def log_p_x0(self, xt: torch.Tensor, sigma: torch.Tensor,
                 dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """SUBS log-probabilities log p(x0_i = v | x_t), shape (B, L, num_classes).

        One backbone call. ``sigma`` (B,) is the total noise; it is replaced
        by zeros unless ``cfg.time_conditioning``. Masked positions get the
        normalized network distribution over the symbols; unmasked positions
        get 0 at their own symbol and NEG_INF elsewhere.
        """
        cond = sigma if self.cfg.time_conditioning else torch.zeros_like(sigma)
        logits = self.backbone(xt, cond)[..., : self.num_classes].to(dtype)
        logp = torch.log_softmax(logits, dim=-1)
        unmasked = xt != self.mask_id
        copy = torch.full_like(logp, NEG_INF)
        copy.scatter_(-1, xt.clamp(max=self.num_classes - 1)[..., None], 0.0)
        return torch.where(unmasked[..., None], copy, logp)

    # ---- objective ---------------------------------------------------------
    def nll(self, x0: torch.Tensor, generator: torch.Generator | None = None,
            t: torch.Tensor | None = None) -> dict:
        """One Monte-Carlo sample of the continuous-time NELBO integrand.

        Returns ``nll`` (B, L) in nats: -log p(x0_i | x_t) / t at masked
        positions and 0 at unmasked ones, so ``nll.mean()`` is the training
        loss and an estimate of the NELBO per character. Also returns ``t``
        and ``xt``.
        """
        if t is None:
            t = self.sample_t(x0.shape[0], generator, x0.device)
        sigma, dsigma = self.noise(t)
        xt = self.q_xt(x0, self.noise.move_chance(t)[:, None], generator)
        logp = self.log_p_x0(xt, sigma)
        log_p_theta = torch.gather(logp, -1, x0[..., None]).squeeze(-1)
        nll = -log_p_theta * (dsigma / torch.expm1(sigma))[:, None]
        return {"nll": nll, "t": t, "xt": xt}

    def loss(self, x0: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.nll(x0, generator)["nll"].mean()


# --------------------------------------------------------------------------
# NELBO on held-out blocks
# --------------------------------------------------------------------------
@torch.no_grad()
def nelbo_bpc(model: MDLM, tokens: torch.Tensor, seed: int, n_mc: int = 1,
              amp: bool = False) -> torch.Tensor:
    """NELBO estimate in bits per character, one value per sequence.

    tokens: (B, L) int64 ids in [0, 27). Returns float64 (B,) on the CPU.
    Each sequence gets ``n_mc`` (t, mask) draws; the B * n_mc times are
    stratified over [sampling_eps, 1] and assigned to sequences in a random
    order, so every per-sequence value is an unbiased estimate and their mean
    has low variance. Deterministic given ``seed``. The caller is responsible
    for ``model.eval()``.
    """
    device = model.device
    x0 = tokens.to(device).long()
    B = x0.shape[0]
    g = make_generator(seed, device)
    t_all = model.sample_t(B * n_mc, g, device)
    t_all = t_all[torch.randperm(B * n_mc, generator=g, device=device)].view(n_mc, B)
    total = torch.zeros(B, dtype=torch.float64, device=device)
    for j in range(n_mc):
        with autocast(device, amp):
            out = model.nll(x0, g, t=t_all[j])
        total += out["nll"].double().mean(dim=1)
    return (total / n_mc / LN2).cpu()


def estimate_nelbo_bpc(model: MDLM, blocks, batch_size: int = 500, seed: int = 0,
                       n_mc: int = 1, amp: bool = False) -> np.ndarray:
    """``nelbo_bpc`` over an (N, L) array of blocks, in batches. Returns float64 (N,).

    The mean of the result is the held-out NELBO in bits per character.
    Puts the model in eval mode for the duration.
    """
    blocks = torch.as_tensor(np.asarray(blocks).astype(np.int64))
    was_training = model.training
    model.eval()
    out = []
    for i, start in enumerate(range(0, len(blocks), batch_size)):
        batch_seed = int(np.random.SeedSequence([int(seed), i]).generate_state(1)[0])
        out.append(nelbo_bpc(model, blocks[start : start + batch_size], batch_seed, n_mc, amp))
    model.train(was_training)
    return torch.cat(out).numpy() if out else np.zeros(0)


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------
def sample_categorical(probs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Draw one index per row of unnormalized ``probs`` (..., K), in float64."""
    flat = probs.reshape(-1, probs.shape[-1]).double()
    return torch.multinomial(flat, 1, generator=generator).view(probs.shape[:-1])


@torch.no_grad()
def ancestral_sample(model: MDLM, num_samples: int, seq_len: int, nfe: int,
                     generator: torch.Generator | None = None,
                     amp: bool = False) -> tuple[torch.Tensor, int]:
    """MDLM ancestral sampling with exactly ``nfe`` network calls.

    Starts from all masks at t = 1 and takes ``nfe`` steps on the uniform
    grid 1 = t_0 > t_1 > ... > t_nfe = 0. In the step t -> s a masked position
    stays masked with probability move_chance(s) / move_chance(t) and
    otherwise takes a symbol drawn from p(x0_i | x_t); unmasked positions are
    never changed. Because move_chance(0) = 0, the last step unmasks every
    remaining position by sampling from the model, so the result never
    contains the mask id and no extra clean-up call is needed.

    The transition probabilities and the categorical draw are in float64.
    Returns (ids (num_samples, seq_len) int64 on the model device, calls made).
    The caller is responsible for ``model.eval()``.
    """
    if nfe < 1:
        raise ValueError("nfe must be at least 1")
    device = model.device
    x = torch.full((num_samples, seq_len), model.mask_id, dtype=torch.int64, device=device)
    ts = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64, device=device)
    calls = 0
    for i in range(nfe):
        t, s = ts[i], ts[i + 1]
        move_t, move_s = model.noise.move_chance(t), model.noise.move_chance(s)
        sigma_t = model.noise.total_noise(t).float().expand(num_samples)
        with autocast(device, amp):
            logp = model.log_p_x0(x, sigma_t, dtype=torch.float64)
        calls += 1
        q = torch.cat([logp.exp() * (move_t - move_s),
                       move_s.expand(num_samples, seq_len, 1)], dim=-1)
        new = sample_categorical(q, generator)
        x = torch.where(x == model.mask_id, new, x)
    if (x == model.mask_id).any():  # unreachable: the last step has move_s == 0
        raise RuntimeError("mask ids left after the final sampling step")
    return x, calls


# --------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------
def save_checkpoint(path: str | Path, model: MDLM, ema: EMA | None = None, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model_cfg": asdict(model.cfg), "model": model.state_dict(),
                "ema": None if ema is None else ema.state_dict(), **extra}, tmp)
    tmp.replace(path)


def load_mdlm(path: str | Path, device: str | torch.device = "cpu",
              use_ema: bool = True) -> tuple[MDLM, dict]:
    """Load a frozen MDLM for sampling, scoring, or use as a teacher.

    Returns (model in eval mode with requires_grad off, checkpoint dict
    without the weight/optimizer entries). ``use_ema=True`` loads the EMA
    weights and fails if the checkpoint has none.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = MDLM(MDLMConfig.from_dict(ckpt["model_cfg"]))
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
