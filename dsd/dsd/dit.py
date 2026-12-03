# Ported from MDLM, https://github.com/kuleshov-group/mdlm (commit c112c52),
# file models/dit.py. Copyright 2024 Cornell University. Licensed under the
# Apache License, Version 2.0; see ../NOTICE and
# ../third_party/LICENSE-MDLM-Apache-2.0.
#
# Changes from the original:
#   * flash_attn replaced by F.scaled_dot_product_attention with an explicit
#     rotary rotation of q and k (as in s-sahoo/duo's models/dit.py);
#   * OmegaConf / huggingface_hub / einops / TorchScript removed; the config
#     is a plain dataclass (DiTConfig);
#   * the hard-coded bf16 autocast inside forward() is gone: the caller picks
#     the autocast context. LayerNorm and the conditioning MLP still run in
#     fp32, as upstream;
#   * the rotary cos/sin tables are recomputed per call instead of cached;
#   * the token lookup uses F.embedding instead of ``embedding[x]`` (same
#     values, reproducible gradient accumulation);
#   * optional additions that are inactive by default: a separate output width
#     (``out_dim``), an additive per-position embedding input (``extra_emb``)
#     and named extra output heads (``extra_heads``).
# Parameter names, shapes and registration order of the default model are
# unchanged, so an upstream ``backbone`` state dict loads directly; see
# ``map_upstream_state_dict`` at the bottom and ../README.md.
"""DiT backbone: token embedding, timestep MLP, rotary attention, adaLN blocks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiTConfig:
    vocab_size: int = 28  # number of INPUT ids (text8: 27 characters + mask)
    out_dim: int | None = None  # width of the main head; None = vocab_size (upstream)
    hidden_size: int = 768
    cond_dim: int = 128
    n_blocks: int = 12
    n_heads: int = 12
    mlp_ratio: int = 4
    dropout: float = 0.1
    # name -> output width of additional heads on the shared trunk (none by default)
    extra_heads: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.hidden_size % self.n_heads:
            raise ValueError("hidden_size must be divisible by n_heads")
        if (self.hidden_size // self.n_heads) % 2:
            raise ValueError("head dimension must be even for rotary embeddings")
        if "main" in self.extra_heads:
            raise ValueError("'main' is reserved for the default output head")

    @staticmethod
    def small(**kw) -> "DiTConfig":
        """MDLM ``model=small``: 12 layers, 768 hidden, 12 heads, cond_dim 128."""
        return DiTConfig(**{**dict(hidden_size=768, cond_dim=128, n_blocks=12, n_heads=12), **kw})

    @staticmethod
    def tiny(**kw) -> "DiTConfig":
        """CPU test size (not upstream's ``model=tiny``)."""
        return DiTConfig(**{**dict(hidden_size=64, cond_dim=32, n_blocks=2, n_heads=4, dropout=0.0), **kw})


# --------------------------------------------------------------------------
# rotary position embedding
# --------------------------------------------------------------------------
class Rotary(nn.Module):
    def __init__(self, dim: int, base: int = 10_000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """cos, sin tables of shape (seq_len, dim)."""
        t = torch.arange(seq_len, device=self.inv_freq.device).type_as(self.inv_freq)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x (..., seq_len, dim) by position. Applied to q and k, never v."""
    return x * cos.to(x.dtype) + rotate_half(x) * sin.to(x.dtype)


# --------------------------------------------------------------------------
# layers
# --------------------------------------------------------------------------
class LayerNorm(nn.Module):
    """Bias-free layer norm, computed in fp32 regardless of autocast."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight[None, None, :]


class TimestepEmbedder(nn.Module):
    """Sinusoidal features of a scalar followed by a two-layer MLP."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


class DDiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, cond_dim: int, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads

        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * dim, dim, bias=True),
        )
        self.dropout2 = nn.Dropout(dropout)

        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim, bias=True)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x: torch.Tensor, rotary_cos_sin, c: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        (shift_msa, scale_msa, gate_msa,
         shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(c)[:, None].chunk(6, dim=2)

        # attention (no attention dropout, as upstream)
        x_skip = x
        h = self.norm1(x) * (1 + scale_msa) + shift_msa
        # (B, L, 3, heads, head_dim): the same packing as upstream's
        # 'b s (three h d) -> b s three h d'
        qkv = self.attn_qkv(h).view(B, L, 3, self.n_heads, C // self.n_heads)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))  # (B, heads, L, head_dim)
        cos, sin = rotary_cos_sin
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v)
        a = a.transpose(1, 2).reshape(B, L, C)
        x = x_skip + gate_msa * self.dropout1(self.attn_out(a))

        # mlp
        h = self.norm2(x) * (1 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.dropout2(self.mlp(h))
        return x


class EmbeddingLayer(nn.Module):
    def __init__(self, dim: int, vocab_dim: int):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))
        torch.nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Same values as upstream's ``self.embedding[x]``. F.embedding is used
        # because the gradient of advanced indexing is accumulated in a
        # thread-dependent order on CPU, which breaks exact reproducibility.
        return F.embedding(x, self.embedding)


class DDitFinalLayer(nn.Module):
    """adaLN + linear output head. The linear layer starts at zero."""

    def __init__(self, hidden_size: int, out_channels: int, cond_dim: int):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.linear.weight.data.zero_()
        self.linear.bias.data.zero_()

        self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
        x = self.norm_final(x) * (1 + scale) + shift
        return self.linear(x)


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class DiT(nn.Module):
    """Bidirectional transformer conditioned on one scalar per sequence.

    forward(indices, cond) -> logits (B, L, out_dim)

    indices    (B, L) int64 ids in [0, vocab_size)
    cond       (B,) float; the scalar the network is conditioned on (MDLM:
               total noise sigma, or zeros when time conditioning is off;
               a discrete-step model can pass k / N)
    extra_emb  optional (B, L, hidden_size) tensor added to the token
               embeddings (e.g. a per-position status embedding owned by the
               caller's module)
    heads      None returns the main head's logits as a tensor. A list of
               head names ("main" and/or keys of ``cfg.extra_heads``) returns
               a dict name -> logits, all computed from one trunk pass.
    """

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.cfg = cfg
        # Registration order matches upstream (vocab_embed, sigma_map,
        # rotary_emb, blocks, output_layer) so that upstream's EMA shadow
        # list, which is ordered like backbone.parameters(), lines up.
        self.vocab_embed = EmbeddingLayer(cfg.hidden_size, cfg.vocab_size)
        self.sigma_map = TimestepEmbedder(cfg.cond_dim)
        self.rotary_emb = Rotary(cfg.hidden_size // cfg.n_heads)
        self.blocks = nn.ModuleList(
            DDiTBlock(cfg.hidden_size, cfg.n_heads, cfg.cond_dim, cfg.mlp_ratio, cfg.dropout)
            for _ in range(cfg.n_blocks)
        )
        self.output_layer = DDitFinalLayer(
            cfg.hidden_size, cfg.vocab_size if cfg.out_dim is None else cfg.out_dim, cfg.cond_dim)
        # Extra heads come last so they never disturb the upstream ordering.
        self.extra_heads = nn.ModuleDict({
            name: DDitFinalLayer(cfg.hidden_size, int(width), cfg.cond_dim)
            for name, width in cfg.extra_heads.items()
        })

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def cond_embedding(self, cond: torch.Tensor) -> torch.Tensor:
        if cond.ndim != 1:
            raise ValueError(f"cond must have shape (B,), got {tuple(cond.shape)}")
        with torch.autocast(device_type=cond.device.type, enabled=False):
            return F.silu(self.sigma_map(cond.float()))

    def trunk(self, indices: torch.Tensor, cond: torch.Tensor,
              extra_emb: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the blocks. Returns (hidden (B, L, hidden_size), cond embedding)."""
        x = self.vocab_embed(indices)
        if extra_emb is not None:
            x = x + extra_emb
        c = self.cond_embedding(cond)
        rotary_cos_sin = self.rotary_emb(x.shape[1])
        for block in self.blocks:
            x = block(x, rotary_cos_sin, c)
        return x, c

    def head(self, name: str, hidden: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        layer = self.output_layer if name == "main" else self.extra_heads[name]
        return layer(hidden, c)

    def forward(self, indices: torch.Tensor, cond: torch.Tensor,
                extra_emb: torch.Tensor | None = None, heads: list[str] | None = None):
        hidden, c = self.trunk(indices, cond, extra_emb)
        if heads is None:
            return self.output_layer(hidden, c)
        return {name: self.head(name, hidden, c) for name in heads}


# --------------------------------------------------------------------------
# upstream checkpoint mapping
# --------------------------------------------------------------------------
def map_upstream_state_dict(state_dict: dict, prefix: str = "backbone.") -> dict:
    """Select and rename the backbone entries of an upstream MDLM state dict.

    Upstream's Lightning checkpoint stores the DiT under ``backbone.<name>``
    with exactly the names used here, so the mapping is "strip the prefix and
    drop everything else". The result loads with ``DiT.load_state_dict``
    provided the config matches (hidden_size, cond_dim, n_blocks, n_heads,
    vocab_size = upstream vocabulary + 1 mask id, out_dim=None, no extra heads).
    """
    out = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    if not out:
        raise KeyError(f"no keys with prefix {prefix!r} in the state dict")
    return out


def load_upstream_ema_shadow(model: DiT, shadow_params: list) -> None:
    """Copy upstream's EMA weights (``ckpt['ema']['shadow_params']``) into ``model``.

    Upstream keeps the EMA as a list ordered like ``backbone.parameters()``
    (followed by the noise schedule's parameters, of which log-linear has
    none), not as a dict, so the match is by position and shape.
    """
    params = [p for n, p in model.named_parameters() if not n.startswith("extra_heads.")]
    if len(shadow_params) != len(params):
        raise ValueError(f"expected {len(params)} shadow tensors, got {len(shadow_params)}")
    with torch.no_grad():
        for p, s in zip(params, shadow_params):
            if p.shape != s.shape:
                raise ValueError(f"shape mismatch: {tuple(p.shape)} vs {tuple(s.shape)}")
            p.copy_(s)
