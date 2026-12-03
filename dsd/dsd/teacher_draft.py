"""Draft-state diffusion that starts from an MDLM checkpoint, with teacher drafts.

Three arms share one module, one loss scale and one training loop:

    visible   draft-state model, the network sees which tokens are drafts
    hidden    the same process and losses, draft and final inputs are tied
    mdlm      plain MDLM continued from the same checkpoint (matched control)

Vocabulary layout (the source checkpoint's, unchanged)
------------------------------------------------------
The backbone has ``R = backbone.vocab_size`` input rows and ``W`` output
logits (``backbone.out_dim`` or R). ``mask_id`` is the input row of the mask;
when ``mask_id < W`` its logit is forced to -inf (SUBS). Tokens are the ids
``v < W, v != mask_id``. This covers upstream MDLM with BERT (R = W = 30522,
mask = [MASK] = 103), with GPT-2 (R = W = 50258, mask = 50257) and this
repository's text8 MDLM (R = 28, W = 27, mask = 27).

Process (continuous time, as ``dsd.draft_state``)
-------------------------------------------------
Every position moves final -> draft -> mask with stage marginals
``alpha(t) = (1-t)^2``, ``beta(t) = 2t(1-t)``, ``m(t) = t^2``; exact reverse
rates 2/t (M -> D, target d_i) and 1/t (D -> F, target x_i):

    L(x, u) = E_t E_{z_t} sum_i [ 1[M] (2/t)(-log g(d_i | z_t))
                                 + 1[D] (1/t)(-log h(x_i | z_t)) ]

Drafts ``u = (A, d)`` come from a draft kernel (outline Eq. 3-5):

    K_i(v | x, A) = (1 - rho) 1[v = x_i] + rho pi~_i(v | x, A)

``TeacherKernel``: A is a random half; two frozen-teacher passes (A masked,
complement masked) give every position a prediction made without seeing
itself; ``pi~_i ∝ 1[v != x_i](pi_i(v) + eps)``. ``UniformKernel``: pi~
uniform on the wrong tokens. Both return the closed-form credit

    H(x, A) = sum_i [ h(rho) + rho H(pi~_i) ]

and the reported bound is ``B = E_u[L(x, u) - H(x, A)] >= -log p(x)``
(outline Eq. 13). With a partition drawn at random per sequence (the
outline's choice) B exceeds the fully marginal bound by I(A; d | x). The
default here, ``partition: hash``, makes A a fixed pseudo-random function of
the sequence: then H(A | x) = 0, the gap is exactly zero and the credit is
the exact H(d | x) (the outline's "fixed deterministic partition" case,
applied per sequence). The uniform kernel has no gap either way. Verified by
exact enumeration in ``enumeration/ct_enum.py``.

Network and initialisation
--------------------------
The backbone is the checkpoint's DiT, loaded as is. Final positions read
``E[x_i]`` and masks ``E[mask]``, as in the source model.

``visible``: a draft with value d reads

    E[mask] + gate * (E[d] - E[mask]) + status

with ``gate`` and ``status`` learned vectors that start at zero, so at step 0
a draft is indistinguishable from a mask and every output of the network
equals the source MDLM's on the sequence with drafts masked.

``hidden``: a draft reads ``E[d]``, exactly as a final token would. Nothing
in the input tells the network which tokens are drafts. There is no gate to
initialise: at step 0 the network is still the source MDLM function, but it
treats drafts as trusted context, and its output at a draft position is the
checkpoint's (never trained) output at an unmasked position.

One output head (the checkpoint's) is shared: read at a mask it is the
proposal g, at a draft the review h. The review adds ``copy_logit`` (a
learned scalar, zero at step 0) to the logit of the draft's own value, which
gives both arms the same one-parameter "keep the draft" path. Besides that
the visible arm adds 2 * hidden_size parameters and the hidden arm none, so
all arms are parameter-matched to the MDLM control.

The ``mdlm`` arm is upstream MDLM: mask probability (1 - noise_eps) t, loss
-log p(x_i | z_t) / t at masks.

Copy process (``process: copy``, visible arm; from ``dsd.draft_state``)
---------------------------------------------------------------------
The alternative forward process of branch ``copy-draft-noise``: the same
stage marginals, but a token enters the draft stage as a copy of x_i and,
while it is a draft, is replaced by a uniformly random token at rate
``renoise_g``. A draft at time t therefore shows x_i with probability
``c(t) + (1 - c(t)) / V``, ``c(t) = (1 - exp(-g t)) / (g t)``. There is no
draft kernel, no teacher and no credit: the bound is the exact
continuous-time ELBO of that chain, with the head read as p(x_i | z_t) at
masks and drafts alike (``copy_rows_loss``; the closed form is
``dsd.draft_state.copy_token_loss``, checked by ``enumeration/copy_checks.py``).
``mask_term`` is the M -> D term and ``draft_term`` the sum of the D -> F and
D -> D terms. ``process: kernel`` (the default) is everything described above.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dit import DiT, DiTConfig, map_upstream_state_dict
from torch.utils.checkpoint import checkpoint

from .draft_state import (DRAFT, FINAL, MASK, RENOISE_SOURCES, _one_minus_clean, alpha, beta, binary_entropy,
                          copy_token_loss)
from .ema import EMA
from .mdlm import LN2, autocast, make_generator, save_checkpoint  # noqa: F401

ARMS = ("visible", "hidden", "mdlm")
# copy: the copy process of dsd.draft_state (F -> D copies x, re-noise to uniform at
# rate ``renoise_rate`` while in D, exact CT ELBO, no kernel and no credit).
DRAFT_SOURCES = ("teacher", "uniform", "copy")
RHO_DISTS = ("fixed", "uniform_hash")
PROCESSES = ("kernel", "copy")


@dataclass
class TeacherDraftConfig:
    backbone: DiTConfig = field(default_factory=DiTConfig)
    mask_id: int = 27
    arm: str = "visible"  # visible | hidden | mdlm
    draft_source: str = "teacher"  # teacher | uniform (unused by arm = mdlm)
    rho: float = 0.25  # P(draft != true token), the expected incorrect-draft fraction
    # fixed: every sequence uses ``rho``. uniform_hash: each sequence gets its own
    # rho(x) in [0, 1), a fixed pseudo-random function of the sequence (``hash_rho``);
    # ``rho`` is then unused. q(d | x) stays a fixed kernel, so the credit is still
    # the exact H(d | x) and B the fully marginal bound. The network is not told rho.
    rho_dist: str = "fixed"
    teacher_eps: float = 1e-7  # smoothing added to the teacher probabilities (outline Eq. 3)
    teacher_temperature: float = 1.0
    # hash: the partition A is a fixed pseudo-random function of the sequence, so
    # I(A; d | x) = 0 and B is the fully marginal bound. random: a fresh partition per
    # draw (the outline's choice), which loosens B by I(A; d | x).
    partition: str = "hash"
    # kernel: drafts from a draft kernel, bound with credit (the process of rounds 1 and 2).
    # copy: F -> D copies x_i, a draft re-noises to a uniform token at rate ``renoise_g``;
    #       exact ELBO, no kernel, no teacher, no credit (visible arm only).
    process: str = "kernel"
    renoise_g: float = 0.0  # process = copy only; 0 = a draft always shows x_i
    copy_loss_chunk: int = 2048  # rows per chunk of the copy loss (memory only, not the result)
    copy_bias: bool = True  # learned scalar added to the review logit of the draft's own value
    gate_init: float = 0.0  # 0 reproduces the source MDLM at step 0 (visible arm)
    new_param_lr_mult: float = 10.0  # learning-rate multiplier of gate / status / copy_logit
    seq_len: int = 1024
    pad_id: int | None = None  # positions with x == pad_id carry no loss and no credit
    time_conditioning: bool = False
    sampling_eps: float = 1e-3  # smallest training time
    noise_eps: float = 1e-3  # arm = mdlm: mask probability (1 - noise_eps) t
    antithetic_sampling: bool = True
    renoise_rate: float = 0.0  # g, draft_source = copy only
    # copy only: a re-noised draft shows a uniform token ("uniform", exact ELBO) or a draw from
    # the model's own proposal with the noisy drafts and masks hidden ("self", denoising objective)
    renoise_source: str = "uniform"
    loss_chunk: int = 4096  # draft_source = copy: rows per recomputed loss chunk (memory)

    def __post_init__(self):
        if isinstance(self.backbone, dict):
            self.backbone = DiTConfig(**self.backbone)
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        if self.draft_source not in DRAFT_SOURCES:
            raise ValueError(f"draft_source must be one of {DRAFT_SOURCES}")
        if self.renoise_rate < 0 or (self.renoise_rate > 0 and self.draft_source != "copy"):
            raise ValueError("renoise_rate must be >= 0 and needs draft_source: copy")
        if self.renoise_source not in RENOISE_SOURCES:
            raise ValueError(f"renoise_source must be one of {RENOISE_SOURCES}")
        if self.partition not in ("hash", "random"):
            raise ValueError("partition must be 'hash' or 'random'")
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError("rho must be in [0, 1]")
        if self.rho_dist not in RHO_DISTS:
            raise ValueError(f"rho_dist must be one of {RHO_DISTS}")
        if self.process not in PROCESSES:
            raise ValueError(f"process must be one of {PROCESSES}")
        if self.process == "copy" and self.arm != "visible":
            raise ValueError("process = copy is implemented for arm = visible")
        if self.renoise_g < 0 or (self.renoise_g > 0 and self.process != "copy"):
            raise ValueError("renoise_g must be >= 0 and needs process = copy")
        if self.copy_loss_chunk < 1:
            raise ValueError("copy_loss_chunk must be positive")
        if not 0 <= self.mask_id < self.backbone.vocab_size:
            raise ValueError("mask_id must be an input row of the backbone")
        if self.num_tokens < 2:
            raise ValueError("need at least two tokens")
        if self.backbone.extra_heads:
            raise ValueError("extra heads are not used by this model")

    @property
    def out_width(self) -> int:
        b = self.backbone
        return b.vocab_size if b.out_dim is None else b.out_dim

    @property
    def mask_in_output(self) -> bool:
        return self.mask_id < self.out_width

    @property
    def num_tokens(self) -> int:
        return self.out_width - int(self.mask_in_output)

    @property
    def is_copy(self) -> bool:
        return self.arm != "mdlm" and self.draft_source == "copy"

    @staticmethod
    def from_dict(d: dict) -> "TeacherDraftConfig":
        d = dict(d)
        backbone = d.pop("backbone", None) or {}
        if isinstance(backbone, dict):
            backbone = DiTConfig(**backbone)
        return TeacherDraftConfig(backbone=backbone, **d)


# --------------------------------------------------------------------------
# checkpoints of the source MDLM
# --------------------------------------------------------------------------
def _spec(spec) -> dict:
    if spec is None:
        raise ValueError("no checkpoint given")
    return {"path": spec} if isinstance(spec, (str, Path)) else dict(spec)


def read_backbone_state(spec) -> dict:
    """DiT state dict (this repository's parameter names, CPU) from

    * a ``.safetensors`` file or a plain ``torch.save`` state dict, with or
      without a ``backbone.`` prefix (Hugging Face exports);
    * an upstream Lightning checkpoint (``state_dict`` + positional EMA
      ``ema.shadow_params``);
    * a checkpoint written by this repository (``model`` + named EMA shadow).

    ``spec`` is a path or ``{"path": ..., "use_ema": true}``. EMA weights are
    used when the file has them and ``use_ema`` is not false.

    MERGE NOTE: Stream A is adding ``dsd/dsd/upstream_ckpt.py`` for the
    released OpenWebText checkpoints; fold this reader into it at merge time.
    """
    spec = _spec(spec)
    path, use_ema = Path(spec["path"]), bool(spec.get("use_ema", True))
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(path))
    else:
        raw = torch.load(path, map_location="cpu", weights_only=False)

    def strip(sd):
        if any(k.startswith("backbone.") for k in sd):
            return map_upstream_state_dict(sd)
        return dict(sd)

    if isinstance(raw, dict) and "state_dict" in raw:  # upstream Lightning
        sd = strip(raw["state_dict"])
        shadow = (raw.get("ema") or {}).get("shadow_params") if use_ema else None
        if shadow is not None:
            # upstream keeps the EMA as a list ordered like backbone.parameters()
            with torch.device("meta"):
                names = [n for n, _ in DiT(infer_backbone_config(sd, n_heads=1)).named_parameters()]
            if len(names) != len(shadow):
                raise ValueError(f"expected {len(names)} EMA tensors, got {len(shadow)}")
            sd.update({n: s for n, s in zip(names, shadow)})
        return sd
    if isinstance(raw, dict) and "model" in raw and "model_cfg" in raw:  # this repository
        sd = strip(raw["model"])
        if use_ema and raw.get("ema") is not None:
            for n, s in raw["ema"]["shadow"].items():
                if n.startswith("backbone."):
                    sd[n[len("backbone."):]] = s
        return sd
    return strip(raw)


def infer_backbone_config(sd: dict, n_heads: int = 12, dropout: float = 0.0) -> DiTConfig:
    """DiTConfig matching a DiT state dict. The number of heads is not
    recoverable from the weights (upstream small/base both use 12)."""
    rows, hidden = sd["vocab_embed.embedding"].shape
    out = sd["output_layer.linear.weight"].shape[0]
    n_blocks = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    return DiTConfig(vocab_size=rows, out_dim=None if out == rows else out, hidden_size=hidden,
                     cond_dim=sd["sigma_map.mlp.0.weight"].shape[0], n_blocks=n_blocks, n_heads=n_heads,
                     mlp_ratio=sd["blocks.0.mlp.0.weight"].shape[0] // hidden, dropout=dropout)


def load_backbone_into(backbone: DiT, spec) -> None:
    """Load a source MDLM's weights into ``backbone`` (shapes must match)."""
    sd = read_backbone_state(spec)
    missing, unexpected = backbone.load_state_dict(sd, strict=False)
    # rotary_emb.inv_freq is a deterministic buffer that some exports omit
    if unexpected or set(missing) - {"rotary_emb.inv_freq"}:
        raise RuntimeError(f"state dict mismatch: missing {missing}, unexpected {unexpected}")


def load_frozen_backbone(spec, device="cpu", n_heads: int = 12) -> DiT:
    """A frozen DiT (eval mode, no grad) whose config is read from the weights
    (the number of heads from ``spec["n_heads"]``, else ``n_heads``)."""
    s = _spec(spec)
    sd = read_backbone_state(s)
    dit = DiT(infer_backbone_config(sd, n_heads=int(s.get("n_heads", n_heads))))
    missing, unexpected = dit.load_state_dict(sd, strict=False)
    if unexpected or set(missing) - {"rotary_emb.inv_freq"}:
        raise RuntimeError(f"state dict mismatch: missing {missing}, unexpected {unexpected}")
    dit.eval().to(device)
    for p in dit.parameters():
        p.requires_grad_(False)
    return dit


# --------------------------------------------------------------------------
# draft kernels
# --------------------------------------------------------------------------
def _head_rows(backbone: DiT, hidden: torch.Tensor, c: torch.Tensor, b: torch.Tensor, l: torch.Tensor,
               mask_id: int | None) -> torch.Tensor:
    """Main-head logits (n, W), float32, at positions (b, l) of ``hidden``;
    the mask logit is -inf when ``mask_id`` is given."""
    logits = backbone.output_layer(hidden[b, l][:, None, :], c[b])[:, 0].float()
    if mask_id is not None:
        block = torch.zeros(logits.shape[-1], dtype=logits.dtype, device=logits.device)
        block[mask_id] = float("-inf")
        logits = logits + block
    return logits


class UniformKernel:
    """Wrong drafts uniform over the tokens other than x_i (uniform-draft control).
    Independent of the partition, so I(A; d | x) = 0."""

    name = "uniform"

    def __init__(self, cfg: TeacherDraftConfig):
        self.rho, self.W, self.mask_id = cfg.rho, cfg.out_width, cfg.mask_id
        self.rho_dist = cfg.rho_dist
        self.mask_in_output, self.num_tokens = cfg.mask_in_output, cfg.num_tokens

    def to(self, device):
        return self

    @property
    def credit_per_token(self) -> float:
        """Credit per token of the fixed-rho kernel (rho_dist = fixed)."""
        return binary_entropy(self.rho) + self.rho * math.log(self.num_tokens - 1)

    def wrong_tokens(self, x0: torch.Tensor, generator=None, valid=None) -> torch.Tensor:
        """A wrong token for every position: uniform over tokens != x0 (and != mask)."""
        if self.mask_in_output:
            x_rank = x0 - (x0 > self.mask_id).long()
        else:
            x_rank = x0
        j = torch.randint(0, self.num_tokens - 1, x0.shape, generator=generator, device=x0.device)
        j = j + (j >= x_rank).long()  # rank among tokens, skipping x0
        return j + (j >= self.mask_id).long() if self.mask_in_output else j

    @torch.no_grad()
    def sample(self, x0: torch.Tensor, valid: torch.Tensor, generator=None):
        if self.rho_dist == "fixed":  # unchanged code path: same random stream as before
            wrong = (torch.rand(x0.shape, generator=generator, device=x0.device) < self.rho) & valid
            d = torch.where(wrong, self.wrong_tokens(x0, generator), x0)
            credit = valid.double().sum(1) * self.credit_per_token
            return d, credit, {"wrong": wrong}
        rho = sequence_rho(self.rho, self.rho_dist, x0)
        u = torch.rand(x0.shape, generator=generator, device=x0.device)
        wrong = (u.double() < rho[:, None]) & valid
        d = torch.where(wrong, self.wrong_tokens(x0, generator), x0)
        credit = valid.double().sum(1) * (binary_entropy_t(rho) + rho * math.log(self.num_tokens - 1))
        return d, credit, {"wrong": wrong, "rho": rho}


def _lsr(h: torch.Tensor, k: int) -> torch.Tensor:
    """Logical right shift of int64 (``>>`` is arithmetic and would smear the sign bit)."""
    return (h >> k) & ((1 << (64 - k)) - 1)


def hash_rho(x0: torch.Tensor) -> torch.Tensor:
    """A (B,) float64 rate in [0, 1) that is a deterministic, pseudo-random
    function of each row's content (int64 arithmetic wraps, which is intended).
    Uses different constants from ``hash_partition``, so the two are unrelated."""
    L = x0.shape[1]
    pos = torch.arange(1, L + 1, device=x0.device, dtype=torch.int64)
    h = ((x0.long() + 0x165667B1) * (pos * 0x27D4EB2F + 0x9E3779B9)).sum(1)
    h = (h ^ _lsr(h, 33)) * 0x62A9D9ED799705F5
    h = (h ^ _lsr(h, 28)) * 0x4BE98134A5976FD3
    h = h ^ _lsr(h, 32)
    return _lsr(h, 11).double() / float(1 << 53)  # the top 53 bits


def binary_entropy_t(q: torch.Tensor) -> torch.Tensor:
    """h(q) in nats for a float64 tensor, with h(0) = h(1) = 0."""
    return -(torch.xlogy(q, q) + torch.xlogy(1.0 - q, 1.0 - q))


def sequence_rho(cfg_rho: float, rho_dist: str, x0: torch.Tensor) -> torch.Tensor:
    """The (B,) float64 wrong-draft rate of each row of ``x0``."""
    if rho_dist == "uniform_hash":
        return hash_rho(x0)
    return torch.full((x0.shape[0],), float(cfg_rho), dtype=torch.float64, device=x0.device)


def hash_partition(x0: torch.Tensor) -> torch.Tensor:
    """A (B, L) bool partition that is a deterministic, pseudo-random function
    of each row's content (int64 arithmetic wraps, which is intended)."""
    L = x0.shape[1]
    pos = torch.arange(1, L + 1, device=x0.device, dtype=torch.int64)
    h = ((x0.long() + 0x632BE5AB) * (pos * 0x9E3779B1 + 0x85EBCA6B)).sum(1, keepdim=True)
    h = (h ^ (h >> 31)) * 0x7FB5D329728EA185
    h = h + pos * 0x2545F4914F6CDD1D
    h = (h ^ (h >> 29)) * 0x3C79AC492BA7B653
    h = h ^ (h >> 32)
    return ((h >> 17) & 1).bool()


class TeacherKernel:
    """Complementary two-pass drafts from a frozen MDLM teacher (outline Sec. 4.1).

    ``sample`` takes a partition A (a hash of the sequence, or each position
    w.p. 1/2 when ``cfg.partition == "random"``), runs the teacher
    with A masked and with the complement masked, and for every position
    builds ``pi~_i ∝ 1[v != x_i, v != mask] (softmax(logits_i / T)(v) + eps)``
    from the pass in which the position itself was masked. Corruption
    indicators are iid Bernoulli(rho), independent of A. Returns the drafts,
    the per-sequence credit ``sum_i [h(rho) + rho H(pi~_i)]`` (float64) and
    the partition, the indicators and the per-position entropies.

    The teacher never receives gradients. It runs under the caller's autocast
    context; probabilities and entropies are float32 / float64. At rho = 0 the
    teacher is not evaluated.
    """

    name = "teacher"

    def __init__(self, cfg: TeacherDraftConfig, teacher: DiT, chunk: int = 4096):
        tc = teacher.cfg
        t_width = tc.vocab_size if tc.out_dim is None else tc.out_dim
        if tc.vocab_size != cfg.backbone.vocab_size or t_width != cfg.out_width:
            raise ValueError("teacher and student must share the vocabulary layout")
        self.teacher = teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.rho, self.eps, self.temperature = cfg.rho, cfg.teacher_eps, cfg.teacher_temperature
        self.rho_dist = cfg.rho_dist
        self.mask_id, self.mask_in_output = cfg.mask_id, cfg.mask_in_output
        self.partition = cfg.partition
        self.chunk = int(chunk)

    def to(self, device):
        self.teacher.to(device)
        return self

    @torch.no_grad()
    def wrong_distributions(self, x0: torch.Tensor, part: torch.Tensor, valid: torch.Tensor):
        """Yield ``(b, l, pi_tilde)`` chunks covering every valid position:
        ``pi_tilde`` (n, W) float32 from the pass that masks the position's
        own half of ``part``."""
        B = x0.shape[0]
        zeros = torch.zeros(B, device=x0.device)
        for half in (part, ~part):
            hidden, c = self.teacher.trunk(torch.where(half, self.mask_id, x0), zeros)
            pos = (half & valid).nonzero(as_tuple=False)
            for rows in pos.split(self.chunk):
                b, l = rows[:, 0], rows[:, 1]
                logits = _head_rows(self.teacher, hidden, c, b, l, self.mask_id if self.mask_in_output else None)
                w = torch.softmax(logits / self.temperature, dim=-1) + self.eps
                if self.mask_in_output:
                    w[:, self.mask_id] = 0.0
                w.scatter_(1, x0[b, l][:, None], 0.0)
                yield b, l, w / w.sum(-1, keepdim=True)

    def draw_partition(self, x0: torch.Tensor, generator=None) -> torch.Tensor:
        if self.partition == "hash":
            return hash_partition(x0)
        return torch.rand(x0.shape, generator=generator, device=x0.device) < 0.5

    @torch.no_grad()
    def wrong_tokens(self, x0: torch.Tensor, generator=None, valid=None) -> torch.Tensor:
        """A wrong token for every valid position, drawn from pi~ (x0 elsewhere)."""
        valid = torch.ones_like(x0, dtype=torch.bool) if valid is None else valid
        out = x0.clone()
        for b, l, pt in self.wrong_distributions(x0, self.draw_partition(x0, generator), valid):
            out[b, l] = torch.multinomial(pt, 1, generator=generator)[:, 0]
        return out

    @torch.no_grad()
    def sample(self, x0: torch.Tensor, valid: torch.Tensor, generator=None):
        dev = x0.device
        part = self.draw_partition(x0, generator)
        u = torch.rand(x0.shape, generator=generator, device=dev)
        if self.rho_dist == "fixed":  # unchanged code path
            rho, wrong = None, (u < self.rho) & valid
        else:
            rho = sequence_rho(self.rho, self.rho_dist, x0)
            wrong = (u.double() < rho[:, None]) & valid
        d = x0.clone()
        ent = torch.zeros(x0.shape, dtype=torch.float64, device=dev)
        if rho is not None or self.rho > 0.0:
            for b, l, pt in self.wrong_distributions(x0, part, valid):
                ent[b, l] = -torch.xlogy(pt, pt).double().sum(-1)
                w = wrong[b, l]
                if w.any():
                    d[b[w], l[w]] = torch.multinomial(pt[w], 1, generator=generator)[:, 0]
        if rho is None:
            credit = torch.where(valid, binary_entropy(self.rho) + self.rho * ent, 0.0).sum(1)
            return d, credit, {"part": part, "wrong": wrong, "entropy": ent}
        credit = torch.where(valid, binary_entropy_t(rho)[:, None] + rho[:, None] * ent, 0.0).sum(1)
        return d, credit, {"part": part, "wrong": wrong, "entropy": ent, "rho": rho}


def build_kernel(cfg: TeacherDraftConfig, teacher_spec=None, device="cpu", chunk: int = 4096):
    """The draft kernel of ``cfg`` (None for arm = mdlm). ``teacher_spec`` is a
    checkpoint path/spec (see ``read_backbone_state``) or a loaded DiT."""
    if cfg.arm == "mdlm" or cfg.draft_source == "copy" or cfg.process == "copy":
        return None
    if cfg.draft_source == "uniform":
        return UniformKernel(cfg)
    teacher = teacher_spec if isinstance(teacher_spec, DiT) else load_frozen_backbone(
        teacher_spec, n_heads=cfg.backbone.n_heads)
    return TeacherKernel(cfg, teacher, chunk).to(device)


# --------------------------------------------------------------------------
# copy process: exact ELBO integrand per position
# --------------------------------------------------------------------------
def copy_rows_loss(logits: torch.Tensor, x: torch.Tensor, shown: torch.Tensor, is_mask: torch.Tensor,
                   t: torch.Tensor, g: float, V: int) -> torch.Tensor:
    """ELBO integrand of the copy process for n positions, float64 (n,).

    The same quantity as ``dsd.draft_state.copy_token_loss`` (nats per unit
    time), arranged for a large vocabulary: the only (n, W) work is one
    log-softmax and, for g > 0, one softplus-and-sum, in the dtype of
    ``logits``; everything else is per-row float64 algebra.

    logits (n, W) raw head output at masks and drafts (a column at -inf, e.g.
    the mask logit, is a token of probability zero and drops out of every
    sum); x (n,) data; shown (n,) the draft's value (ignored at masks);
    is_mask (n,) bool, False = draft; t (n,); V the number of tokens.

    With p = softmax(logits), c = c(t), u = (1 - c) / V:

      mask   (2/t) [ (c+u) log(c+u) - u log u - c log(c p_x + u) - u T ],
             T = sum_j log(1 + (c/u) p_j)                   (g = 0: -(2/t) log p_x)
      draft  rho (p_v - 1[v = x] (1 + log p_v))  +  (g/V) * (re-noise term),
             rho = 1 / (t (c + u)), the term as in ``copy_token_loss`` with
             sum_j log s_j = V log a + sum_j log(1 + ((k-1)/a) p_j),
             a = p_v / k + 1 - p_v, k = 1 + c / u.
    """
    n = logits.shape[0]
    out = torch.zeros(n, dtype=torch.float64, device=logits.device)
    if n == 0:
        return out
    logp = F.log_softmax(logits, dim=-1)
    t = t.double()
    lpx = logp.gather(1, x[:, None])[:, 0].double()
    is_draft = ~is_mask
    if g == 0:
        lpv = logp.gather(1, shown[:, None])[:, 0].double()
        hit = shown == x
        draft = (lpv.exp() - torch.where(hit, 1.0 + lpv, 0.0)) / t
        return torch.where(is_mask, -2.0 / t * lpx, draft)
    omc = _one_minus_clean(t, g)
    c, u = 1.0 - omc, omc / V
    log_u, log_c = torch.log(u), torch.log(c)
    k = 1.0 + c / u  # A / B: P(draft shows x) / P(draft shows one given other token)
    kinv = 1.0 / k
    v = torch.where(is_mask, x, shown)  # any valid index at masks; unused there
    lpv = logp.gather(1, v[:, None])[:, 0].double()
    pv = lpv.exp()
    a = pv * kinv - torch.expm1(lpv)  # p_v / k + 1 - p_v, > 0
    log_a = torch.log(a)
    log_q = torch.where(is_mask, log_c - log_u, torch.log(k - 1.0) - log_a)
    T = F.softplus(logp + log_q.to(logp.dtype)[:, None]).sum(1).double()
    # masks
    log_wx = log_u + F.softplus(lpx + log_c - log_u)
    mask_loss = 2.0 / t * (torch.xlogy(c + u, c + u) - u * log_u - c * log_wx - u * T)
    # drafts
    rho = 1.0 / (t * (c + u))
    hit = shown == x
    o = pv * rho - torch.where(hit, rho * (1.0 + lpv), 0.0)
    K = (V - 1) * (1.0 - kinv) + (k - 1.0)
    log_km1 = torch.log(k - 1.0)
    logs_v = log_a + F.softplus(lpv + log_km1 - log_a)
    logs_x = log_a + F.softplus(lpx + log_km1 - log_a)
    sum_others = V * log_a + T - logs_v
    hit_term = -torch.expm1(lpv) * K + kinv * ((V - 1) * torch.log(kinv) - sum_others)
    miss_term = -pv * K + k * (torch.log(k) - logs_x) - (sum_others - logs_x)
    draft_loss = o + (g / V) * torch.where(hit, hit_term, miss_term)
    return torch.where(is_mask, mask_loss, draft_loss)


class _ChunkedCopyLoss(torch.autograd.Function):
    """``copy_rows_loss`` evaluated ``chunk`` rows at a time, keeping only the
    gradient with respect to the logits (one (n, W) tensor) between forward
    and backward instead of the intermediate (n, W) tensors of autograd."""

    @staticmethod
    def forward(ctx, logits, x, shown, is_mask, t, g, V, chunk):
        n = logits.shape[0]
        out = torch.zeros(n, dtype=torch.float64, device=logits.device)
        grad = torch.empty_like(logits)
        for lo in range(0, n, chunk):
            sl = slice(lo, lo + chunk)
            with torch.enable_grad():
                lg = logits[sl].detach().requires_grad_(True)
                rows = copy_rows_loss(lg, x[sl], shown[sl], is_mask[sl], t[sl], g, V)
                grad[sl] = torch.autograd.grad(rows.sum(), lg)[0]
            out[sl] = rows.detach()
        ctx.grad_buf = grad  # our own buffer, consumed (scaled in place) by the single backward pass
        return out

    @staticmethod
    def backward(ctx, grad_out):
        grad, ctx.grad_buf = ctx.grad_buf, None
        if grad is None:
            raise RuntimeError("the copy loss can be back-propagated once")
        return grad.mul_(grad_out.to(grad.dtype)[:, None]), None, None, None, None, None, None, None


def copy_rows_loss_chunked(logits, x, shown, is_mask, t, g: float, V: int, chunk: int = 2048) -> torch.Tensor:
    """``copy_rows_loss`` with bounded memory (same values and gradients)."""
    if logits.requires_grad and torch.is_grad_enabled():
        return _ChunkedCopyLoss.apply(logits, x, shown, is_mask, t, g, V, chunk)
    out = torch.zeros(logits.shape[0], dtype=torch.float64, device=logits.device)
    with torch.no_grad():
        for lo in range(0, logits.shape[0], chunk):
            sl = slice(lo, lo + chunk)
            out[sl] = copy_rows_loss(logits[sl], x[sl], shown[sl], is_mask[sl], t[sl], g, V)
    return out


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class TeacherDraft(nn.Module):
    def __init__(self, cfg: TeacherDraftConfig):
        super().__init__()
        self.cfg = cfg
        self.mask_id = cfg.mask_id
        self.backbone = DiT(cfg.backbone)
        H = cfg.backbone.hidden_size
        if cfg.arm == "visible":
            self.gate = nn.Parameter(torch.full((H,), float(cfg.gate_init)))
            self.status = nn.Parameter(torch.zeros(H))
        if cfg.arm != "mdlm" and cfg.copy_bias:
            self.copy_logit = nn.Parameter(torch.zeros(()))

    @property
    def device(self) -> torch.device:
        return self.backbone.vocab_embed.embedding.device

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def new_parameters(self) -> list:
        return [p for n, p in self.named_parameters() if not n.startswith("backbone.")]

    def param_groups(self) -> list:
        """Backbone at the schedule's rate, the new parameters at
        ``new_param_lr_mult`` times it (read by ``dsd.train_mdlm.train``)."""
        groups = [{"params": list(self.backbone.parameters()), "lr_mult": 1.0}]
        new = self.new_parameters()
        if new:
            groups.append({"params": new, "lr_mult": float(self.cfg.new_param_lr_mult)})
        return groups

    # ---- forward process -------------------------------------------------
    def sample_t(self, n: int, generator=None, device=None) -> torch.Tensor:
        device = self.device if device is None else device
        u = torch.rand(n, generator=generator, device=device)
        if self.cfg.antithetic_sampling:
            u = (u / n + torch.arange(n, device=device) / n) % 1
        return (1 - self.cfg.sampling_eps) * u + self.cfg.sampling_eps

    def sample_eval_t(self, n: int, generator=None, device=None) -> torch.Tensor:
        """Stratified times on (0, 1] (no eps truncation) for held-out bounds."""
        device = self.device if device is None else device
        u = (torch.rand(n, generator=generator, device=device) + torch.arange(n, device=device)) / n
        return (1.0 - u).clamp(min=1e-12, max=1.0)

    def q_stage(self, shape, t: torch.Tensor, generator=None) -> torch.Tensor:
        """Per-position stage at times t (B,): FINAL / DRAFT / MASK."""
        u = torch.rand(shape, generator=generator, device=t.device)
        if self.cfg.arm == "mdlm":
            return torch.where(u < ((1 - self.cfg.noise_eps) * t)[:, None], MASK, FINAL)
        a, b = alpha(t)[:, None], beta(t)[:, None]
        return torch.where(u < a, FINAL, torch.where(u < a + b, DRAFT, MASK))

    @staticmethod
    def compose(x0: torch.Tensor, d: torch.Tensor, stage: torch.Tensor) -> torch.Tensor:
        """Per-position value: x0 at finals, d at drafts (undefined at masks)."""
        return torch.where(stage == DRAFT, d, x0)

    def uniform_tokens(self, shape, generator=None, device=None) -> torch.Tensor:
        """Token ids uniform over the ``num_tokens`` tokens (never the mask)."""
        j = torch.randint(0, self.cfg.num_tokens, shape, generator=generator, device=device)
        return j + (j >= self.mask_id).long() if self.cfg.mask_in_output else j

    def q_copy_drafts(self, x0: torch.Tensor, t: torch.Tensor, generator=None):
        """Copy process: the value every position would show as a draft at
        time t (B,): x0 with probability c(t), else a uniformly random token
        (which may equal x0). Returns (shown, renoised)."""
        omc = _one_minus_clean(t, self.cfg.renoise_g)[:, None]
        noisy = torch.rand(x0.shape, generator=generator, device=x0.device, dtype=torch.float64) < omc
        rnd = self.uniform_tokens(x0.shape, generator, x0.device)
        return torch.where(noisy, rnd, x0), noisy

    def valid_mask(self, x0: torch.Tensor) -> torch.Tensor:
        if self.cfg.pad_id is None:
            return torch.ones_like(x0, dtype=torch.bool)
        return x0 != self.cfg.pad_id

    # ---- network -----------------------------------------------------------
    def trunk(self, values: torch.Tensor, stage: torch.Tensor, t: torch.Tensor):
        """One backbone pass. ``values`` holds the token at final and draft
        positions (anything at masks). Returns (hidden (B, L, H), cond)."""
        cond = t.float() if self.cfg.time_conditioning else torch.zeros_like(t, dtype=torch.float32)
        is_mask, is_draft = stage == MASK, stage == DRAFT
        extra = None
        if self.cfg.arm == "visible":
            ids = torch.where(stage == FINAL, values, self.mask_id)
            if is_draft.any():
                emb = self.backbone.vocab_embed.embedding
                delta = F.embedding(values[is_draft], emb) - emb[self.mask_id]
                extra = torch.zeros(values.shape + (emb.shape[1],), dtype=delta.dtype, device=values.device)
                extra[is_draft] = self.gate.to(delta.dtype) * delta + self.status.to(delta.dtype)
        else:  # hidden / mdlm: a draft is fed exactly like a final token
            ids = torch.where(is_mask, self.mask_id, values)
        return self.backbone.trunk(ids, cond, extra)

    def logits_at(self, hidden, c, b, l, values=None, is_draft=None) -> torch.Tensor:
        """(n, W) float32 logits at positions (b, l): proposal at masks,
        review at drafts. For drafts pass ``values`` (n,) and ``is_draft``
        (n,) bool so that the copy logit is added to the draft's own value."""
        logits = _head_rows(self.backbone, hidden, c, b, l, self.mask_id if self.cfg.mask_in_output else None)
        if is_draft is not None and hasattr(self, "copy_logit") and is_draft.any():
            rows = is_draft.nonzero(as_tuple=True)[0]
            logits = logits.index_put((rows, values[rows]), self.copy_logit.float().expand(len(rows)),
                                      accumulate=True)
        return logits

    def logits(self, values: torch.Tensor, stage: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Dense (B, L, W) logits (tests and small problems; final positions
        hold the raw head output and are never read by the model)."""
        hidden, c = self.trunk(values, stage, t)
        B, L = values.shape
        b = torch.arange(B, device=values.device).repeat_interleave(L)
        l = torch.arange(L, device=values.device).repeat(B)
        return self.logits_at(hidden, c, b, l, values.reshape(-1), (stage == DRAFT).reshape(-1)).view(B, L, -1)

    # ---- objective ---------------------------------------------------------
    def nll(self, x0: torch.Tensor, d: torch.Tensor | None = None, generator=None,
            t: torch.Tensor | None = None) -> dict:
        """One Monte-Carlo sample of the continuous-time NELBO (uncorrected).

        Per-position nats (B, L): ``mask_term`` = (2/t)(-log g(d_i)) at
        masks, ``draft_term`` = (1/t)(-log h(x_i)) at drafts; zero elsewhere
        and at pad positions. For arm = mdlm ``mask_term`` is
        (1/t)(-log p(x_i)) at masks and ``draft_term`` is zero (``d`` unused).
        """
        B = x0.shape[0]
        if t is None:
            t = self.sample_t(B, generator, x0.device)
        if self.cfg.is_copy:
            return self._nll_copy(x0, t, generator)
        mdlm = self.cfg.arm == "mdlm"
        if mdlm:
            d = x0
        stage = self.q_stage(x0.shape, t, generator)
        copy = self.cfg.process == "copy"
        if copy:  # the draft value is part of the process, not of a kernel draw
            d, renoised = self.q_copy_drafts(x0, t, generator)
        hidden, c = self.trunk(self.compose(x0, d, stage), stage, t)
        valid = self.valid_mask(x0)
        sel = (stage != FINAL) & valid
        b, l = sel.nonzero(as_tuple=True)
        st = stage[b, l]
        logits = self.logits_at(hidden, c, b, l, d[b, l], st == DRAFT)
        if copy:
            per = copy_rows_loss_chunked(logits, x0[b, l], d[b, l], st == MASK, t[b], self.cfg.renoise_g,
                                         self.cfg.num_tokens, self.cfg.copy_loss_chunk).float()
            mask_term = torch.zeros(x0.shape, dtype=torch.float32, device=x0.device)
            draft_term = torch.zeros_like(mask_term)
            mask_term[b, l] = torch.where(st == MASK, per, 0.0)
            draft_term[b, l] = torch.where(st == DRAFT, per, 0.0)
            return {"mask_term": mask_term, "draft_term": draft_term, "valid": valid, "t": t, "stage": stage,
                    "wrong": (stage == DRAFT) & (d != x0) & valid, "shown": d}
        target = torch.where(st == MASK, d[b, l], x0[b, l])
        ce = F.cross_entropy(logits, target, reduction="none")
        weight = torch.where(st == MASK, 1.0 if mdlm else 2.0, 1.0) / t.float()[b]
        mask_term = torch.zeros(x0.shape, dtype=torch.float32, device=x0.device)
        draft_term = torch.zeros_like(mask_term)
        mask_term[b, l] = torch.where(st == MASK, weight * ce, 0.0)
        draft_term[b, l] = torch.where(st == DRAFT, weight * ce, 0.0)
        return {"mask_term": mask_term, "draft_term": draft_term, "valid": valid, "t": t, "stage": stage}

    # ---- copy process ------------------------------------------------------
    def random_tokens(self, shape, generator=None, device=None) -> torch.Tensor:
        """Tokens uniform over the vocabulary without the mask."""
        c = self.cfg
        j = torch.randint(0, c.num_tokens, shape, generator=generator, device=device)
        return j + (j >= c.mask_id).long() if c.mask_in_output else j

    def token_columns(self, ids: torch.Tensor) -> torch.Tensor:
        """Token id -> column in the mask-free (n, num_tokens) logits."""
        c = self.cfg
        return ids - (ids > c.mask_id).long() if c.mask_in_output else ids

    def token_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """(n, W) head logits -> (n, num_tokens), the mask column removed."""
        c = self.cfg
        if not c.mask_in_output:
            return logits
        if c.mask_id == c.out_width - 1:
            return logits[:, :-1]
        keep = torch.arange(c.out_width, device=logits.device) != c.mask_id
        return logits[:, keep]

    def copy_values(self, x0: torch.Tensor, t: torch.Tensor, generator=None) -> torch.Tensor:
        """Draft values of the copy process at times t (B,): x0 w.p. c(t),
        else a uniform token."""
        omc = _one_minus_clean(t, self.cfg.renoise_rate)[:, None]
        noisy = torch.rand(x0.shape, generator=generator, device=x0.device, dtype=torch.float64) < omc
        return torch.where(noisy, self.random_tokens(x0.shape, generator, x0.device), x0)

    @torch.no_grad()
    def self_values(self, x0: torch.Tensor, stage: torch.Tensor, t: torch.Tensor, generator=None,
                    chunk: int = 4096) -> torch.Tensor:
        """Draft values under self re-noise: x0 w.p. c(t), else a draw from the
        model's own proposal at that position, read from one no-grad pass in
        which the noisy drafts (and the masks) are hidden."""
        omc = _one_minus_clean(t, self.cfg.renoise_rate)[:, None]
        noisy = (stage == DRAFT) & (torch.rand(x0.shape, generator=generator, device=x0.device,
                                                dtype=torch.float64) < omc)
        d = x0.clone()
        if noisy.any():
            hidden, c = self.trunk(x0, torch.where(noisy, MASK, stage), t)
            b, l = noisy.nonzero(as_tuple=True)
            for lo in range(0, b.numel(), chunk):
                bb, ll = b[lo: lo + chunk], l[lo: lo + chunk]
                lg = _head_rows(self.backbone, hidden, c, bb, ll, self.mask_id if self.cfg.mask_in_output else None)
                d[bb, ll] = torch.multinomial(torch.softmax(lg.float(), -1), 1, generator=generator)[:, 0]
        return d

    def _nll_copy(self, x0: torch.Tensor, t: torch.Tensor, generator=None) -> dict:
        """One Monte-Carlo sample of the copy-process ELBO (``copy_token_loss``),
        in row chunks whose head and loss are recomputed in the backward pass,
        so no (positions x vocabulary) activation is kept."""
        stage = self.q_stage(x0.shape, t, generator)
        self_src = self.cfg.renoise_source == "self"
        d = self.self_values(x0, stage, t, generator) if self_src else self.copy_values(x0, t, generator)
        values = self.compose(x0, d, stage)
        hidden, c = self.trunk(values, stage, t)
        valid = self.valid_mask(x0)
        b, l = ((stage != FINAL) & valid).nonzero(as_tuple=True)
        st = stage[b, l]
        is_mask = st == MASK
        shown, tgt, tt = self.token_columns(d[b, l]), self.token_columns(x0[b, l]), t.float()[b]
        g = self.cfg.renoise_rate

        def chunk_loss(h_rows, c_rows, own, own_col, x_col, m_rows, t_rows):
            logits = self.backbone.output_layer(h_rows[:, None, :], c_rows)[:, 0].float()
            if hasattr(self, "copy_logit"):  # review: copy logit on the draft's own value
                rows = (~m_rows).nonzero(as_tuple=True)[0]
                logits = logits.index_put((rows, own[rows]), self.copy_logit.float().expand(len(rows)),
                                          accumulate=True)
            lp = F.log_softmax(self.token_logits(logits), dim=-1)
            if self_src:  # denoising objective: CE toward x, weight 2/t at masks, 1/t at drafts
                ce = -lp.gather(1, x_col[:, None])[:, 0]
                return torch.where(m_rows, 2.0, 1.0) * ce / t_rows.float()
            return copy_token_loss(lp, x_col, own_col, m_rows, t_rows, g, dtype=torch.float32)

        per = []
        hb, cb = hidden[b, l], c[b]
        for lo in range(0, b.numel(), self.cfg.loss_chunk):
            sl = slice(lo, lo + self.cfg.loss_chunk)
            args = (hb[sl], cb[sl], d[b, l][sl], shown[sl], tgt[sl], is_mask[sl], tt[sl])
            if torch.is_grad_enabled():
                per.append(checkpoint(chunk_loss, *args, use_reentrant=False))
            else:
                per.append(chunk_loss(*args))
        per = torch.cat(per) if per else torch.zeros(0, device=x0.device)
        mask_term = torch.zeros(x0.shape, dtype=torch.float32, device=x0.device)
        draft_term = torch.zeros_like(mask_term)
        mask_term[b, l] = torch.where(is_mask, per, 0.0)
        draft_term[b, l] = torch.where(is_mask, 0.0, per)
        return {"mask_term": mask_term, "draft_term": draft_term, "valid": valid, "t": t, "stage": stage}

    def loss(self, x0: torch.Tensor, kernel=None, generator=None) -> tuple[torch.Tensor, dict]:
        """Training loss: uncorrected NELBO in nats per non-pad token (the
        credit does not depend on the parameters). ``bound_bits`` is the
        corrected bound of the batch."""
        if self.cfg.is_copy:  # exact ELBO, no kernel and no credit
            out = self.nll(x0, None, generator)
            n = out["valid"].sum().clamp(min=1)
            mask_t, draft_t = out["mask_term"].sum() / n, out["draft_term"].sum() / n
            loss = mask_t + draft_t
            return loss, {"mask_term": mask_t.detach(), "draft_term": draft_t.detach(),
                          "bound_bits": loss.detach() / LN2}
        if self.cfg.arm == "mdlm":
            out = self.nll(x0, None, generator)
            n = out["valid"].sum().clamp(min=1)
            loss = out["mask_term"].sum() / n
            return loss, {"bound_bits": loss.detach() / LN2}
        if self.cfg.process == "copy":
            out = self.nll(x0, None, generator)
            n = out["valid"].sum().clamp(min=1)
            mask_t, draft_t = out["mask_term"].sum() / n, out["draft_term"].sum() / n
            loss = mask_t + draft_t
            n_draft = ((out["stage"] == DRAFT) & out["valid"]).sum().clamp(min=1)
            return loss, {"mask_term": mask_t.detach(), "draft_term": draft_t.detach(),
                          "credit": torch.zeros((), device=loss.device),
                          "bound_bits": loss.detach() / LN2,
                          "wrong_frac": out["wrong"].float().sum() / n_draft}
        if kernel is None:
            raise ValueError("a draft kernel is required for the draft-state arms")
        valid = self.valid_mask(x0)
        d, credit, info = kernel.sample(x0, valid, generator)
        out = self.nll(x0, d, generator)
        n = valid.sum().clamp(min=1)
        mask_t, draft_t = out["mask_term"].sum() / n, out["draft_term"].sum() / n
        loss = mask_t + draft_t
        credit_t = (credit.sum() / n).float()
        return loss, {"mask_term": mask_t.detach(), "draft_term": draft_t.detach(), "credit": credit_t,
                      "bound_bits": (loss.detach() - credit_t) / LN2,
                      "wrong_frac": info["wrong"].float().sum() / n}


def build_model(cfg: TeacherDraftConfig, init_from=None) -> TeacherDraft:
    """A model whose backbone is loaded from the source MDLM ``init_from``
    (path or spec; None leaves the random initialisation, for tests)."""
    model = TeacherDraft(cfg)
    if init_from is not None:
        load_backbone_into(model.backbone, init_from)
    return model


# --------------------------------------------------------------------------
# held-out bound
# --------------------------------------------------------------------------
@torch.no_grad()
def nelbo_terms(model: TeacherDraft, kernel, tokens: torch.Tensor, seed: int, n_mc: int = 1,
                amp: bool = False) -> dict:
    """Per-sequence sums (float64, CPU): ``mask``, ``draft``, ``credit`` in
    nats, averaged over ``n_mc`` draws of (A, d, t, z_t), and ``count`` of
    non-pad tokens. Times are stratified over the batch."""
    device = model.device
    x0 = tokens.to(device).long()
    B = x0.shape[0]
    g = make_generator(seed, device)
    t_all = model.sample_eval_t(B * n_mc, g, device)
    t_all = t_all[torch.randperm(B * n_mc, generator=g, device=device)].view(n_mc, B)
    valid = model.valid_mask(x0)
    tot = {k: torch.zeros(B, dtype=torch.float64, device=device) for k in ("mask", "draft", "credit")}
    for j in range(n_mc):
        with autocast(device, amp):
            d = None
            if kernel is not None:
                d, credit, _ = kernel.sample(x0, valid, g)
                tot["credit"] += credit.double()
            out = model.nll(x0, d, g, t=t_all[j])
        tot["mask"] += out["mask_term"].double().sum(1)
        tot["draft"] += out["draft_term"].double().sum(1)
    return {**{k: (v / n_mc).cpu() for k, v in tot.items()}, "count": valid.double().sum(1).cpu()}


def estimate_bound(model: TeacherDraft, kernel, blocks, batch_size: int = 64, seed: int = 0,
                   n_mc: int = 1, amp: bool = False) -> dict:
    """Token-weighted held-out bound over an (N, L) array: total nats / total
    non-pad tokens. ``nelbo_nats`` is the corrected bound B (for arm = mdlm
    the MDLM NELBO, with zero credit). The teacher passes on held-out
    sequences are part of the variational distribution, not of the model."""
    blocks = np.asarray(blocks)
    was_training = model.training
    model.eval()
    tot = {"mask": 0.0, "draft": 0.0, "credit": 0.0, "count": 0.0}
    for i, start in enumerate(range(0, len(blocks), batch_size)):
        batch = torch.from_numpy(blocks[start: start + batch_size].astype(np.int64))
        batch_seed = int(np.random.SeedSequence([int(seed), i]).generate_state(1)[0])
        r = nelbo_terms(model, kernel, batch, batch_seed, n_mc, amp)
        for k in tot:
            tot[k] += float(r[k].sum())
    model.train(was_training)
    n = max(tot["count"], 1.0)
    unc, credit = (tot["mask"] + tot["draft"]) / n, tot["credit"] / n
    bound = unc - credit
    return {"tokens": int(tot["count"]), "sequences": int(len(blocks)),
            "mask_term_nats": tot["mask"] / n, "draft_term_nats": tot["draft"] / n,
            "uncorrected_nats": unc, "credit_nats": credit,
            "nelbo_nats": bound, "nelbo_bits": bound / LN2,
            "ppl": math.exp(bound) if bound < 700 else None}


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------
def sample_rows(logits: torch.Tensor, generator=None, temperature: float = 1.0, top_p: float = 1.0) -> torch.Tensor:
    """One token per row of (n, W) logits, float64, optional nucleus filter
    (the smallest set of tokens whose probability reaches ``top_p``)."""
    if logits.shape[0] == 0:
        return torch.zeros(0, dtype=torch.int64, device=logits.device)
    probs = torch.softmax(logits.double() / temperature, dim=-1)
    if top_p < 1.0:
        sp, si = probs.sort(dim=-1, descending=True)
        sp = torch.where(sp.cumsum(-1) - sp >= top_p, 0.0, sp)
        return si.gather(1, torch.multinomial(sp, 1, generator=generator))[:, 0]
    return torch.multinomial(probs, 1, generator=generator)[:, 0]


@torch.no_grad()
def sample(model: TeacherDraft, num_samples: int, seq_len: int, nfe: int, generator=None, amp: bool = False,
           temperature: float = 1.0, top_p: float = 1.0, chunk: int = 8192) -> tuple[torch.Tensor, int, dict]:
    """Reverse sampler with exactly ``nfe`` network calls.

    Draft-state arms (nfe >= 2), uniform grid 1 = t_0 > ... > t_nfe = 0. In
    the step t -> s a mask becomes a draft with probability 1 - (s/t)^2 (the
    two-jump M -> F mass is folded into M -> D, so every token is reviewed
    before it is final) and a draft becomes final with probability (t-s)/t.
    In the second-to-last step every remaining mask becomes a draft and the
    last step finalises everything. A draft's value is drawn from the
    proposal read at its mask, a final's from the review read at its draft;
    all positions update in parallel from the same network call.

    arm = mdlm (nfe >= 1): MDLM ancestral sampling, a mask is revealed with
    probability (t-s)/t.

    Only the positions that change in a step are decoded, so memory does not
    scale with num_samples * seq_len * vocabulary. Returns (ids, calls,
    stats); stats has ``first_draft`` (the value each position held as a
    draft; equal to ids for arm = mdlm) and the review counts.
    """
    mdlm = model.cfg.arm == "mdlm"
    if nfe < (1 if mdlm else 2):
        raise ValueError("the draft-state sampler needs nfe >= 2 (propose, then review); mdlm needs nfe >= 1")
    device = model.device
    values = torch.full((num_samples, seq_len), model.mask_id, dtype=torch.int64, device=device)
    stage = torch.full_like(values, MASK)
    first_draft = torch.zeros_like(values)
    ts = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64, device=device)
    calls, reviewed, changed = 0, 0, 0
    for i in range(nfe):
        t, s = ts[i], ts[i + 1]
        with autocast(device, amp):
            hidden, c = model.trunk(values, stage, t.float().expand(num_samples))
        calls += 1
        u = torch.rand(values.shape, generator=generator, device=device, dtype=torch.float64)
        if mdlm:
            go_d = torch.zeros_like(stage, dtype=torch.bool)
            go_f = (stage == MASK) & (u < float((t - s) / t))
        else:
            p_md = 1.0 if i >= nfe - 2 else float(1 - (s / t) ** 2)
            go_d = (stage == MASK) & (u < p_md)
            go_f = (stage == DRAFT) & (u < float((t - s) / t))
        pos = (go_d | go_f).nonzero(as_tuple=False)
        tok = torch.zeros(pos.shape[0], dtype=torch.int64, device=device)
        for k, rows in enumerate(pos.split(chunk)):
            b, l = rows[:, 0], rows[:, 1]
            with autocast(device, amp):
                logits = model.logits_at(hidden, c, b, l, values[b, l], stage[b, l] == DRAFT)
            tok[k * chunk: k * chunk + len(b)] = sample_rows(logits, generator, temperature, top_p)
        b, l = pos[:, 0], pos[:, 1]
        was_draft = stage[b, l] == DRAFT
        reviewed += int(was_draft.sum())
        changed += int((was_draft & (tok != values[b, l])).sum())
        new_draft = ~was_draft if not mdlm else torch.zeros_like(was_draft)
        first_draft[b[new_draft], l[new_draft]] = tok[new_draft]
        values[b, l] = tok
        stage[b, l] = torch.where(new_draft, DRAFT, FINAL)
    if (stage != FINAL).any():  # unreachable by construction
        raise RuntimeError("non-final positions left after the last step")
    if mdlm:
        first_draft = values.clone()
    return values, calls, {"reviewed": reviewed, "changed": changed,
                           "changed_frac": changed / max(reviewed, 1), "first_draft": first_draft}


# --------------------------------------------------------------------------
# checkpoints written by the training loop
# --------------------------------------------------------------------------
def load_teacher_draft(path: str | Path, device="cpu", use_ema: bool = True) -> tuple[TeacherDraft, dict]:
    """Frozen model (eval mode, no grad) and the checkpoint's metadata
    (``train_cfg`` holds the ``teacher`` and ``init_from`` specs)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = TeacherDraft(TeacherDraftConfig.from_dict(ckpt["model_cfg"]))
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


__all__ = ["copy_rows_loss", "copy_rows_loss_chunked", "TeacherDraft", "TeacherDraftConfig", "TeacherKernel", "UniformKernel", "build_kernel",
           "build_model", "estimate_bound", "nelbo_terms", "sample", "sample_rows", "load_teacher_draft",
           "load_frozen_backbone", "load_backbone_into", "read_backbone_state", "infer_backbone_config",
           "FINAL", "DRAFT", "MASK"]
