"""One transformer class for the released block-diffusion and AR checkpoints on OpenWebText.

Checkpoints (all GPT-2 tokenizer, 50,257 ids + mask id 50,257, length 1024, 12 layers, 768 hidden):

    name                 source                                                  attention of clean context
    blockgen-multi16     jdeschena/blockgen  blockgen/multi_block_size/16/owt/0.05_0.95/absorb   token-causal
    blockgen-multi16-uw  jdeschena/blockgen  blockgen/multi_block_size/16/owt/uniform/absorb     token-causal
    blockgen-single16    jdeschena/blockgen  blockgen/single_block_size/16/owt/absorb            block-causal
    blockgen-ar          jdeschena/blockgen  baselines/owt/ar          (causal DiT, no adaLN)
    bd3lm-{4,8,16}       kuleshov-group/bd3lm-owt-block_size{4,8,16}                                block-causal

``blockgen-multi16`` was trained with block size 1 (AR, 5%) and 16 (95%); ``-uw`` with block sizes
1, 2, 4, 8, 16 at 20% each. Both share the clean-context KV cache between the two modes
(upstream ``model.x0_causal=True``), so one network gives a fast block drafter and an exact,
normalized AR model (block size 1, mask logit excluded).

This is our own implementation: BlockGen's repository has no license file, so no code is copied
from it. The layers are the MDLM DiT layers already ported in ``dit.py`` (Apache-2.0); the parameter
names equal upstream's, so the released ``model.safetensors`` load with ``strict=True``. Attention
masks follow the published descriptions (BlockGen ``models/block_dit.py`` docstrings, BD3-LM
``block_diff_mask``). ``scripts/parity_blockgen.py`` checks logits against the upstream code.

Precision: upstream runs the blocks under bf16 autocast on CUDA. ``BlockDiT`` does not autocast by
itself; the caller (``block_lm.BlockLM``) picks the context.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dit import EmbeddingLayer, LayerNorm, TimestepEmbedder, apply_rotary

VOCAB = 50258  # GPT-2 ids + mask
MASK_ID = 50257
BOS_ID = EOS_ID = 50256

BLOCKGEN_REPO = "jdeschena/blockgen"
BLOCKGEN_REV = "46f962b8e0386a7d0a8a055e68a4bf9078904e9f"
BD3LM_REVS = {
    4: "6c644588fb54b81052e5bb9f059408a16d6d63ec",
    8: "a3a72f0c67993b60a53fd09e85374b777b409f98",
    16: "70129eacd09fe73158c81e46e9f4041d1c521ef6",
}


@dataclass(frozen=True)
class CkptSpec:
    repo: str
    revision: str
    subfolder: str | None
    kind: str  # "block" (absorbing block diffusion) or "ar" (causal next-token model)
    x0_causal: bool = True  # clean context: token-causal (True) or block-causal (False)
    block_sizes: tuple = (16,)  # block sizes seen in training; 1 means an AR mode exists
    adaLN: bool = True
    key_prefix: str = ""


CHECKPOINTS: dict[str, CkptSpec] = {
    "blockgen-multi16": CkptSpec(BLOCKGEN_REPO, BLOCKGEN_REV, "blockgen/multi_block_size/16/owt/0.05_0.95/absorb",
                                 "block", True, (1, 16)),
    "blockgen-multi16-uw": CkptSpec(BLOCKGEN_REPO, BLOCKGEN_REV, "blockgen/multi_block_size/16/owt/uniform/absorb",
                                    "block", True, (1, 2, 4, 8, 16)),
    "blockgen-single16": CkptSpec(BLOCKGEN_REPO, BLOCKGEN_REV, "blockgen/single_block_size/16/owt/absorb",
                                  "block", False, (16,)),
    "blockgen-ar": CkptSpec(BLOCKGEN_REPO, BLOCKGEN_REV, "baselines/owt/ar", "ar", adaLN=False),
    **{f"bd3lm-{n}": CkptSpec(f"kuleshov-group/bd3lm-owt-block_size{n}", rev, None, "block", False, (n,),
                              key_prefix="backbone.")
       for n, rev in BD3LM_REVS.items()},
}


@dataclass
class BlockDiTConfig:
    vocab_size: int = VOCAB
    hidden_size: int = 768
    cond_dim: int = 128
    n_blocks: int = 12
    n_heads: int = 12
    mlp_ratio: int = 4
    adaLN: bool = True
    max_len: int = 1024


class Rotary(nn.Module):
    """Rotary tables at explicit positions (upstream: cat(freqs, freqs), rotate-half convention)."""

    def __init__(self, dim: int, base: int = 10_000):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)))

    def forward(self, positions: torch.Tensor):
        freqs = torch.outer(positions.to(self.inv_freq), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


class Block(nn.Module):
    """MDLM DDiT block (same parameter names) with an explicit mask and an optional KV cache."""

    def __init__(self, cfg: BlockDiTConfig):
        super().__init__()
        dim = cfg.hidden_size
        self.n_heads, self.adaLN = cfg.n_heads, cfg.adaLN
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, cfg.mlp_ratio * dim), nn.GELU(approximate="tanh"),
                                 nn.Linear(cfg.mlp_ratio * dim, dim))
        if self.adaLN:
            self.adaLN_modulation = nn.Linear(cfg.cond_dim, 6 * dim)

    def forward(self, x, cos, sin, c, mask, cache: list | None, commit: int):
        """x (B, S, C); mask (S, P + S) bool, True = may attend; cache = [k, v] of shape (B, H, P, D)
        or [None, None]; the first ``commit`` new tokens are appended to the cache."""
        B, S, C = x.shape
        if self.adaLN:
            sh1, sc1, g1, sh2, sc2, g2 = self.adaLN_modulation(c)[:, None].chunk(6, dim=2)
        h = self.norm1(x)
        if self.adaLN:
            h = h * (1 + sc1) + sh1
        qkv = self.attn_qkv(h).view(B, S, 3, self.n_heads, C // self.n_heads)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))  # (B, H, S, D)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        k_all, v_all = k, v
        if cache is not None and cache[0] is not None:
            k_all = torch.cat([cache[0].to(k.dtype), k], dim=2)
            v_all = torch.cat([cache[1].to(v.dtype), v], dim=2)
        a = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
        if cache is not None and commit > 0:
            kc, vc = k[:, :, :commit].detach(), v[:, :, :commit].detach()
            cache[0] = kc if cache[0] is None else torch.cat([cache[0], kc], dim=2)
            cache[1] = vc if cache[1] is None else torch.cat([cache[1], vc], dim=2)
        a = self.attn_out(a.transpose(1, 2).reshape(B, S, C))
        if self.adaLN:
            x = x + g1 * a
            x = x + g2 * self.mlp(self.norm2(x) * (1 + sc2) + sh2)
        else:
            x = x + a
            x = x + self.mlp(self.norm2(x))
        return x


class FinalLayer(nn.Module):
    def __init__(self, cfg: BlockDiTConfig):
        super().__init__()
        self.adaLN = cfg.adaLN
        self.norm_final = LayerNorm(cfg.hidden_size)
        self.linear = nn.Linear(cfg.hidden_size, cfg.vocab_size)
        if self.adaLN:
            self.adaLN_modulation = nn.Linear(cfg.cond_dim, 2 * cfg.hidden_size)

    def forward(self, x, c):
        x = self.norm_final(x)
        if self.adaLN:
            shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
            x = x * (1 + scale) + shift
        return self.linear(x)


class BlockDiT(nn.Module):
    """forward(tokens, positions, mask, cache, commit, out_from) -> logits of tokens[:, out_from:].

    Time conditioning is off in every released checkpoint (``time_conditioning: False``), so the
    adaLN conditioning is the embedding of sigma = 0, computed once.
    """

    def __init__(self, cfg: BlockDiTConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_embed = EmbeddingLayer(cfg.hidden_size, cfg.vocab_size)
        if cfg.adaLN:
            self.sigma_map = TimestepEmbedder(cfg.cond_dim)
        self.rotary_emb = Rotary(cfg.hidden_size // cfg.n_heads)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_blocks))
        self.output_layer = FinalLayer(cfg)

    def new_cache(self) -> list:
        return [[None, None] for _ in self.blocks]

    def cond(self, batch: int, device) -> torch.Tensor | None:
        if not self.cfg.adaLN:
            return None
        with torch.autocast(device_type=device.type, enabled=False):
            return F.silu(self.sigma_map(torch.zeros(batch, device=device)))

    def forward(self, tokens, positions, mask=None, cache=None, commit: int = 0, out_from: int = 0):
        x = self.vocab_embed(tokens)
        c = self.cond(tokens.shape[0], tokens.device)
        cos, sin = self.rotary_emb(positions)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, c, mask, None if cache is None else cache[i], commit)
        return self.output_layer(x[:, out_from:], c)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def _resolve(spec: CkptSpec) -> tuple[str, dict]:
    from huggingface_hub import hf_hub_download

    weights = hf_hub_download(spec.repo, "model.safetensors", subfolder=spec.subfolder, revision=spec.revision)
    cfg = json.load(open(hf_hub_download(spec.repo, "config.json", subfolder=spec.subfolder,
                                         revision=spec.revision)))
    return weights, cfg


def load_checkpoint(name: str, device="cpu") -> tuple[BlockDiT, CkptSpec]:
    """Download (pinned revision) and load a released checkpoint, eval mode, float32 weights."""
    from safetensors.torch import load_file

    spec = CHECKPOINTS[name]
    weights, raw = _resolve(spec)
    # BlockGen configs: hidden_size/cond_dim/n_blocks/n_heads; BD3-LM: hidden_dim/cond_dim/n_blocks/n_heads
    cfg = BlockDiTConfig(
        vocab_size=int(raw.get("vocab_size", VOCAB)),
        hidden_size=int(raw.get("hidden_size", raw.get("hidden_dim", 768))),
        cond_dim=int(raw["cond_dim"]), n_blocks=int(raw["n_blocks"]), n_heads=int(raw["n_heads"]),
        adaLN=spec.adaLN, max_len=int(raw.get("length", raw.get("model_length", 1024))))
    if spec.kind == "block" and "x0_causal" in raw and bool(raw["x0_causal"]) != spec.x0_causal:
        raise ValueError(f"{name}: config x0_causal={raw['x0_causal']} disagrees with the registry")
    if "block_size" in raw and int(raw["block_size"]) not in spec.block_sizes:
        raise ValueError(f"{name}: config block_size={raw['block_size']} not in {spec.block_sizes}")
    sd = load_file(weights)
    if spec.key_prefix:
        sd = {k[len(spec.key_prefix):]: v for k, v in sd.items() if k.startswith(spec.key_prefix)}
    model = BlockDiT(cfg)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval(), spec
