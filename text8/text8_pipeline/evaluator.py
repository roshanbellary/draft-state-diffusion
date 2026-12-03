"""Frozen autoregressive character-level evaluator for text8.

A decoder-only pre-LN transformer. A BOS symbol (id 27) is prepended so that
every one of the 256 characters of a block is predicted, the first one from
BOS alone. Training uses crops at random offsets of the contiguous train
split, so the model learns the distribution of a 256-character window that
starts mid-stream -- the same object the diffusion models generate.

Scoring: ``score_bpc(model, samples)`` returns one value per sequence,
mean over its characters of -log2 p(x_t | x_<t).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import SEQ_LEN, VOCAB_SIZE, sha256_file

LN2 = math.log(2.0)


@dataclass
class EvaluatorConfig:
    vocab_size: int = VOCAB_SIZE
    seq_len: int = SEQ_LEN
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768
    dropout: float = 0.1


class _Block(nn.Module):
    def __init__(self, cfg: EvaluatorConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_head, C // self.n_head).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, C)))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class ARTransformer(nn.Module):
    def __init__(self, cfg: EvaluatorConfig):
        super().__init__()
        if cfg.d_model % cfg.n_head:
            raise ValueError("d_model must be divisible by n_head")
        self.cfg = cfg
        self.bos_id = cfg.vocab_size
        self.tok = nn.Embedding(cfg.vocab_size + 1, cfg.d_model)  # + BOS
        self.pos = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.apply(self._init)
        for b in self.blocks:  # GPT-2 style scaled init of residual outputs
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))
            nn.init.normal_(b.mlp[2].weight, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T<=seq_len) ids in [0, vocab). Returns logits (B, T, vocab)
        where logits[:, t] is the prediction of x[:, t] given x[:, :t]."""
        B, T = x.shape
        if T > self.cfg.seq_len:
            raise ValueError(f"sequence length {T} exceeds evaluator context {self.cfg.seq_len}")
        bos = torch.full((B, 1), self.bos_id, dtype=x.dtype, device=x.device)
        inp = torch.cat([bos, x[:, :-1]], dim=1)
        h = self.tok(inp) + self.pos(torch.arange(T, device=x.device))
        h = self.drop(h)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h))

    def nll_bits(self, x: torch.Tensor) -> torch.Tensor:
        """Per-character negative log-likelihood in bits, shape (B, T)."""
        logits = self(x)
        nll = F.cross_entropy(logits.float().transpose(1, 2), x, reduction="none")
        return nll / LN2


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def _as_long_tensor(samples) -> torch.Tensor:
    if isinstance(samples, np.ndarray):
        samples = torch.from_numpy(samples.astype(np.int64, copy=False))
    return samples.long()


@torch.no_grad()
def score_bpc(model: ARTransformer, samples, batch_size: int = 500,
              device: str | torch.device | None = None, amp: bool = False) -> np.ndarray:
    """Evaluator bits-per-character of each sequence.

    samples: (N, L) integer ids in [0, 27), numpy or torch.
    Returns a float64 numpy array of shape (N,): mean over the L characters of
    -log2 p_eval(x_t | x_<t). The corpus-level evaluator BPC is its mean.
    """
    samples = _as_long_tensor(samples)
    if samples.ndim != 2:
        raise ValueError("samples must have shape (N, L)")
    if samples.numel() and (samples.min() < 0 or samples.max() >= model.cfg.vocab_size):
        raise ValueError("samples contain ids outside [0, vocab_size)")
    device = torch.device(device) if device is not None else next(model.parameters()).device
    was_training = model.training
    model.eval().to(device)
    out = []
    for i in range(0, len(samples), batch_size):
        x = samples[i : i + batch_size].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=amp and device.type == "cuda"):
            bits = model.nll_bits(x)
        out.append(bits.double().mean(dim=1).cpu())
    model.train(was_training)
    return torch.cat(out).numpy() if out else np.zeros(0)


# --------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------
def save_checkpoint(path: str | Path, model: ARTransformer, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model_cfg": asdict(model.cfg), "model": model.state_dict(), **extra}, tmp)
    tmp.replace(path)


def load_evaluator(path: str | Path, device: str | torch.device = "cpu"):
    """Load a frozen evaluator. Returns (model in eval mode, info dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ARTransformer(EvaluatorConfig(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    info = {
        "checkpoint": str(Path(path).resolve()),
        "checkpoint_sha256": sha256_file(path),
        "model_cfg": ckpt["model_cfg"],
        "num_params": model.num_params(),
        "step": ckpt.get("step"),
        "val_bpc": ckpt.get("val_bpc"),
        "train_seed": (ckpt.get("train_cfg") or {}).get("seed"),
        "smoke": bool((ckpt.get("train_cfg") or {}).get("smoke", False)),
    }
    return model, info
