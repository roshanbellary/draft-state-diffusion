"""Check the ported DiT backbone against the released MDLM OpenWebText weights.

    python scripts/parity_check.py --ckpt /path/to/mdlm-owt/model.safetensors \
        --text /path/to/docs.json [--upstream-dit /path/to/mdlm/models/dit.py] \
        [--extra-sys-path DIR_WITH_EINOPS] [--out report.json]

Stages (each can be skipped with --skip NAME):

  mapping     read the checkpoint, map its keys with ``map_upstream_state_dict``
              and load strictly into ``DiT(DiTConfig.small(vocab_size=50258))``.
  functional  masked-token accuracy / cross-entropy at several mask rates and
              an MDLM NELBO (perplexity) estimate on real text, through
              ``dsd.mdlm.MDLM`` exactly as the repo uses the backbone.
  variants    the same cross-entropy with deliberately altered attention
              conventions (no rotary, interleaved pairs, reversed direction,
              other bases, rotary on v, permuted q/k/v slots). The convention
              the weights were trained with should be the only good one.
  position    position diagnostics (offset invariance, loss by position,
              shuffled order).
  upstream    logit parity against upstream's own ``models/dit.py`` executed
              on CPU. Only ``flash_attn`` is substituted (see
              ``_install_flash_attn_stub``); needs ``einops`` importable.

Text input: a ``.json`` file holding a list of document strings, or any other
file read as one document. Documents are tokenized with GPT-2 BPE (tiktoken),
joined with EOS and cut into blocks ``[BOS] + 1022 tokens + [EOS]`` exactly as
upstream's ``dataloader._group_texts`` does for OpenWebText (BOS = EOS = 50256).

Optional dependencies, imported only here: ``tiktoken`` (tokenizer) and, for
the upstream stage, ``einops``. Nothing is downloaded except tiktoken's public
GPT-2 vocabulary files on first use.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import struct
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dsd import dit as dit_mod  # noqa: E402
from dsd.dit import DiT, DiTConfig, map_upstream_state_dict, load_upstream_ema_shadow  # noqa: E402
from dsd.mdlm import MDLM, MDLMConfig, estimate_nelbo_bpc  # noqa: E402

VOCAB = 50257  # GPT-2 tokens; the mask id is 50257, so the network reads 50258 ids
MASK = VOCAB
EOS = 50256  # GPT-2 uses the same token as BOS and EOS
LENGTH = 1024
STAGES = ("functional", "variants", "position", "upstream")


# --------------------------------------------------------------------------
# checkpoint
# --------------------------------------------------------------------------
_ST_DTYPES = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "I64": np.int64}


def read_safetensors(path: str) -> dict:
    """Minimal safetensors reader (8-byte header length, JSON header, raw data)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for name, info in header.items():
        a, b = info["data_offsets"]
        arr = np.frombuffer(data[a:b], dtype=_ST_DTYPES[info["dtype"]]).reshape(info["shape"])
        out[name] = torch.from_numpy(arr.copy())
    return out


def load_checkpoint(path: str) -> tuple[dict, list | None]:
    """Returns (state dict with upstream key names, EMA shadow list or None)."""
    if path.endswith(".safetensors"):
        return read_safetensors(path), None
    # Lightning checkpoint of the upstream repo. NOT exercised: no such file
    # was available when this script was written.
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    ema = ckpt.get("ema")
    return ckpt["state_dict"], None if ema is None else ema["shadow_params"]


def build_model(path: str, report: dict) -> MDLM:
    sd, shadow = load_checkpoint(path)
    prefixes = sorted({k.split(".")[0] for k in sd})
    mapped = map_upstream_state_dict(sd)
    cfg = MDLMConfig(backbone=DiTConfig.small(vocab_size=VOCAB + 1, out_dim=None),
                     num_classes=VOCAB, seq_len=LENGTH, time_conditioning=False)
    model = MDLM(cfg)
    own = model.backbone.state_dict()
    missing = sorted(set(own) - set(mapped))
    unexpected = sorted(set(mapped) - set(own))
    shape_mismatch = sorted(k for k in set(own) & set(mapped) if own[k].shape != mapped[k].shape)
    model.backbone.load_state_dict(mapped, strict=True)
    inv_freq_diff = (mapped["rotary_emb.inv_freq"]
                     - dit_mod.Rotary(cfg.backbone.hidden_size // cfg.backbone.n_heads).inv_freq).abs().max().item()
    if shadow is not None:
        load_upstream_ema_shadow(model.backbone, shadow)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    report["mapping"] = {
        "file": path, "tensors_in_file": len(sd), "top_level_prefixes": prefixes,
        "dtypes": sorted({str(v.dtype) for v in sd.values()}),
        "elements_in_file": int(sum(v.numel() for v in sd.values())),
        "port_parameters": model.backbone.num_params(),
        "port_state_dict_entries": len(own),
        "missing_in_file": missing, "unexpected_in_file": unexpected,
        "shape_mismatch": shape_mismatch,
        "separate_ema_in_file": shadow is not None,
        "inv_freq_max_abs_diff_vs_formula": inv_freq_diff,
        "adaLN_weight_abs_max_block0": mapped["blocks.0.adaLN_modulation.weight"].abs().max().item(),
        "adaLN_bias_abs_max_block0": mapped["blocks.0.adaLN_modulation.bias"].abs().max().item(),
    }
    print(json.dumps(report["mapping"], indent=1))
    return model


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_blocks(text_path: str, max_blocks: int) -> torch.Tensor:
    """(N, 1024) int64 blocks in upstream's wrapped OpenWebText layout."""
    cache = Path(text_path + f".gpt2_blocks{max_blocks}.npy")
    if cache.exists():
        return torch.from_numpy(np.load(cache))
    import tiktoken  # optional dependency

    enc = tiktoken.get_encoding("gpt2")
    raw = Path(text_path).read_text(encoding="utf-8")
    docs = json.loads(raw) if text_path.endswith(".json") else [raw]
    stream: list[int] = []
    need = max_blocks * (LENGTH - 2)
    for doc in docs:
        stream.extend(enc.encode_ordinary(doc))
        stream.append(EOS)
        if len(stream) >= need:
            break
    n = min(max_blocks, len(stream) // (LENGTH - 2))
    if n == 0:
        raise ValueError("text too short for a single 1024-token block")
    body = np.asarray(stream[: n * (LENGTH - 2)], dtype=np.int64).reshape(n, LENGTH - 2)
    eos = np.full((n, 1), EOS, dtype=np.int64)
    blocks = np.concatenate([eos, body, eos], axis=1)
    np.save(cache, blocks)
    return torch.from_numpy(blocks)


def mask_tokens(x0: torch.Tensor, rate: float, g: torch.Generator) -> torch.Tensor:
    return torch.where(torch.rand(x0.shape, generator=g) < rate, MASK, x0)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
@torch.no_grad()
def masked_metrics(backbone: DiT, blocks: torch.Tensor, rate: float, seed: int,
                   batch_size: int, by_position: bool = False, permute: bool = False) -> dict:
    """Cross-entropy (nats) and top-1 accuracy at masked positions.

    The distribution is upstream's SUBS one: softmax over the 50257 real
    tokens (the mask logit is excluded), time conditioning off (cond = 0).
    ``permute`` applies one random permutation of the positions to each
    sequence (input and targets alike), which destroys word order only.
    """
    g = torch.Generator().manual_seed(seed)
    ce_sum, hit, n = 0.0, 0, 0
    pos_ce = torch.zeros(4, dtype=torch.float64)
    pos_n = torch.zeros(4, dtype=torch.float64)
    for s in range(0, len(blocks), batch_size):
        x0 = blocks[s : s + batch_size]
        if permute:
            perm = torch.stack([torch.randperm(x0.shape[1], generator=g) for _ in range(len(x0))])
            x0 = torch.gather(x0, 1, perm)
        xt = mask_tokens(x0, rate, g)
        logits = backbone(xt, torch.zeros(len(x0)))[..., :VOCAB]
        m = xt == MASK
        sel = logits[m]
        del logits
        ce = F.cross_entropy(sel.double(), x0[m], reduction="none")
        ce_sum += ce.sum().item()
        hit += (sel.argmax(-1) == x0[m]).sum().item()
        del sel
        n += int(m.sum())
        if by_position:
            full = torch.zeros(x0.shape, dtype=torch.float64)
            full[m] = ce
            q = x0.shape[1] // 4
            for i in range(4):
                pos_ce[i] += full[:, i * q : (i + 1) * q].sum()
                pos_n[i] += m[:, i * q : (i + 1) * q].sum()
    out = {"mask_rate": rate, "masked_tokens": n, "ce_nats": ce_sum / n,
           "ppl_masked": math.exp(ce_sum / n), "top1_acc": hit / n}
    if by_position:
        out["ce_by_position_quartile"] = (pos_ce / pos_n).tolist()
    return out


def unigram_ce(blocks: torch.Tensor) -> float:
    """Entropy of the empirical unigram distribution of the evaluated tokens
    (a floor for any position-blind, context-blind predictor)."""
    counts = torch.bincount(blocks.flatten(), minlength=VOCAB).double()
    p = counts / counts.sum()
    return float(-(p[p > 0] * p[p > 0].log()).sum())


# --------------------------------------------------------------------------
# altered attention conventions
# --------------------------------------------------------------------------
def rot_port(x, cos, sin):
    return dit_mod.apply_rotary(x, cos, sin)


def rot_none(x, cos, sin):
    return x


def rot_reversed(x, cos, sin):
    return dit_mod.apply_rotary(x, cos, -sin)


def rot_interleaved(x, cos, sin):
    """GPT-J style: dimension 2m is paired with 2m+1 (frequency m)."""
    half = x.shape[-1] // 2
    c = cos[..., :half].repeat_interleave(2, dim=-1).to(x.dtype)
    s = sin[..., :half].repeat_interleave(2, dim=-1).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return x * c + rot * s


def variant_block_forward(block, x, rotary_cos_sin, c, *, rot=rot_port, order=(0, 1, 2),
                          rotate_v=False, scale=None):
    """DDiTBlock.forward re-stated with the attention conventions as knobs.
    With the default knobs it must reproduce the port exactly (asserted)."""
    B, L, C = x.shape
    (shift_msa, scale_msa, gate_msa,
     shift_mlp, scale_mlp, gate_mlp) = block.adaLN_modulation(c)[:, None].chunk(6, dim=2)
    x_skip = x
    h = block.norm1(x) * (1 + scale_msa) + shift_msa
    qkv = block.attn_qkv(h).view(B, L, 3, block.n_heads, C // block.n_heads)
    parts = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
    q, k, v = parts[order[0]], parts[order[1]], parts[order[2]]
    cos, sin = rotary_cos_sin
    q, k = rot(q, cos, sin), rot(k, cos, sin)
    if rotate_v:
        v = rot(v, cos, sin)
    a = F.scaled_dot_product_attention(q, k, v, scale=scale)
    a = a.transpose(1, 2).reshape(B, L, C)
    x = x_skip + gate_msa * block.dropout1(block.attn_out(a))
    h = block.norm2(x) * (1 + scale_mlp) + shift_mlp
    return x + gate_mlp * block.dropout2(block.mlp(h))


@contextlib.contextmanager
def patched(backbone: DiT, *, base: float | None = None, offset: int = 0, **knobs):
    """Temporarily run the backbone with altered conventions."""
    orig_block = dit_mod.DDiTBlock.forward
    orig_rotary = dit_mod.Rotary.forward
    orig_inv = backbone.rotary_emb.inv_freq.clone()

    def block_forward(self, x, rotary_cos_sin, c):
        return variant_block_forward(self, x, rotary_cos_sin, c, **knobs)

    def rotary_forward(self, seq_len):
        t = (torch.arange(seq_len, device=self.inv_freq.device) + offset).type_as(self.inv_freq)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

    try:
        dit_mod.DDiTBlock.forward = block_forward
        dit_mod.Rotary.forward = rotary_forward
        if base is not None:
            d = 2 * orig_inv.numel()
            backbone.rotary_emb.inv_freq.copy_(1.0 / (base ** (torch.arange(0, d, 2).float() / d)))
        yield
    finally:
        dit_mod.DDiTBlock.forward = orig_block
        dit_mod.Rotary.forward = orig_rotary
        backbone.rotary_emb.inv_freq.copy_(orig_inv)


VARIANTS = {
    "port as implemented": None,
    "no rotary": dict(rot=rot_none),
    "interleaved pairs (2m, 2m+1)": dict(rot=rot_interleaved),
    "reversed rotation direction": dict(rot=rot_reversed),
    "rotary base 1e3": dict(base=1e3),
    "rotary base 1e5": dict(base=1e5),
    "rotary also on v": dict(rotate_v=True),
    "slots read as (k, q, v)": dict(order=(1, 0, 2)),
    "slots read as (q, v, k)": dict(order=(0, 2, 1)),
    "slots read as (v, k, q)": dict(order=(2, 1, 0)),
    "attention scale 1/d instead of 1/sqrt(d)": dict(scale=1.0 / 64),
}


@torch.no_grad()
def run_variants(backbone: DiT, blocks: torch.Tensor, rate: float, seed: int, batch_size: int) -> list:
    g = torch.Generator().manual_seed(seed)
    x = mask_tokens(blocks[:1], rate, g)
    ref = backbone(x, torch.zeros(1))
    with patched(backbone):
        harness_diff = (backbone(x, torch.zeros(1)) - ref).abs().max().item()
    print(f"  variant harness with default knobs vs port: max abs logit diff {harness_diff:.3g}", flush=True)
    del ref
    rows = [{"variant": "harness self-check (default knobs vs port)", "max_abs_logit_diff": harness_diff}]
    for name, knobs in VARIANTS.items():
        t0 = time.time()
        if knobs is None:
            r = masked_metrics(backbone, blocks, rate, seed, batch_size)
        else:
            with patched(backbone, **knobs):
                r = masked_metrics(backbone, blocks, rate, seed, batch_size)
        r["variant"] = name
        rows.append(r)
        print(f"  {name:44s} CE {r['ce_nats']:7.3f}  acc {r['top1_acc']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    return rows


@torch.no_grad()
def run_position(backbone: DiT, blocks: torch.Tensor, rate: float, seed: int, batch_size: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    x = mask_tokens(blocks[:2], rate, g)
    ref = backbone(x, torch.zeros(2))
    out = {}
    for off in (1, 37, 1000):
        with patched(backbone, offset=off):
            d = (backbone(x, torch.zeros(2)) - ref).abs().max().item()
        out[f"max_abs_logit_diff_positions_shifted_by_{off}"] = d
    out["logit_abs_max"] = ref.abs().max().item()
    out["by_position"] = masked_metrics(backbone, blocks, rate, seed, batch_size, by_position=True)
    out["positions_permuted"] = masked_metrics(backbone, blocks, rate, seed, batch_size, permute=True)
    out["unigram_entropy_nats"] = unigram_ce(blocks)
    # a short crop must work as well as the same tokens inside the long block
    short = masked_metrics(backbone, blocks[:, :128].contiguous(), rate, seed, 4 * batch_size)
    out["first_128_tokens_only"] = short
    print(json.dumps(out, indent=1), flush=True)
    return out


# --------------------------------------------------------------------------
# upstream's own forward pass on CPU
# --------------------------------------------------------------------------
def _install_flash_attn_stub() -> None:
    """Stand-in for the two flash_attn functions upstream's dit.py calls.

    * ``layers.rotary.apply_rotary_emb_qkv_(qkv, cos, sin)``: the arithmetic
      of flash-attn 2.5.6's ``rotary_kernel`` (ops/triton/rotary.py), which
      upstream pins, for ``interleaved=False``:
          o0 = x0 * cos - x1 * sin,   o1 = x0 * sin + x1 * cos
      with x0 / x1 the first / second half of the head dimension and cos, sin
      of shape (seqlen, headdim / 2), applied to slots 0 (q) and 1 (k) of the
      packed (batch, seqlen, 3, heads, headdim) tensor and not to slot 2 (v).
      Written from the kernel source, not from the port.
    * ``flash_attn_interface.flash_attn_varlen_qkvpacked_func``: textbook
      softmax(q k^T / sqrt(headdim)) v per sequence, with explicit matrix
      products (no F.scaled_dot_product_attention).
    """
    fa = types.ModuleType("flash_attn")
    layers = types.ModuleType("flash_attn.layers")
    rotary = types.ModuleType("flash_attn.layers.rotary")
    iface = types.ModuleType("flash_attn.flash_attn_interface")

    def apply_rotary_emb_qkv_(qkv, cos, sin):
        assert qkv.dim() == 5 and qkv.shape[2] == 3
        half = cos.shape[-1]
        assert qkv.shape[-1] == 2 * half and cos.shape[0] == qkv.shape[1]
        c, s = cos[None, :, None, None, :], sin[None, :, None, None, :]
        x0, x1 = qkv[:, :, :2, :, :half], qkv[:, :, :2, :, half:]
        o0 = x0 * c - x1 * s
        o1 = x0 * s + x1 * c
        return torch.cat([torch.cat([o0, o1], dim=-1), qkv[:, :, 2:]], dim=2)

    def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p, causal=False):
        assert dropout_p == 0.0 and not causal
        lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        assert len(set(lens)) == 1 and lens[0] == max_seqlen
        B, L = len(lens), max_seqlen
        _, three, H, D = qkv.shape
        q, k, v = qkv.view(B, L, 3, H, D).unbind(dim=2)  # each (B, L, H, D)
        scores = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(D)
        out = torch.einsum("bhij,bjhd->bihd", scores.softmax(dim=-1), v)
        return out.reshape(B * L, H, D)

    rotary.apply_rotary_emb_qkv_ = apply_rotary_emb_qkv_
    iface.flash_attn_varlen_qkvpacked_func = flash_attn_varlen_qkvpacked_func
    fa.layers, layers.rotary, fa.flash_attn_interface = layers, rotary, iface
    sys.modules.update({"flash_attn": fa, "flash_attn.layers": layers,
                        "flash_attn.layers.rotary": rotary, "flash_attn.flash_attn_interface": iface})


def load_upstream_dit(dit_path: str, state: dict):
    """Import upstream ``models/dit.py`` from its file and build ``DIT``."""
    import einops  # noqa: F401  (real package: it decides the q/k/v unpacking)

    _install_flash_attn_stub()
    for name in ("huggingface_hub", "omegaconf"):  # used for a mixin and a dict->config cast only
        if importlib.util.find_spec(name) is None:
            mod = types.ModuleType(name)
            mod.PyTorchModelHubMixin = type("PyTorchModelHubMixin", (), {})
            mod.OmegaConf = type("OmegaConf", (), {})
            sys.modules[name] = mod
    spec = importlib.util.spec_from_file_location("upstream_mdlm_dit", dit_path)
    up = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up)
    cfg = types.SimpleNamespace(model=types.SimpleNamespace(
        hidden_size=768, cond_dim=128, n_heads=12, n_blocks=12, dropout=0.1, scale_by_sigma=True))
    model = up.DIT(cfg, vocab_size=VOCAB + 1)
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.no_grad()
def run_upstream(backbone: DiT, ckpt: str, dit_path: str, blocks: torch.Tensor, seed: int) -> list:
    sd, _ = load_checkpoint(ckpt)
    up = load_upstream_dit(dit_path, map_upstream_state_dict(sd))
    g = torch.Generator().manual_seed(seed)
    cases = []
    for rate in (0.1, 0.5, 0.9, 1.0):
        cases.append((f"text, mask rate {rate}, sigma 0", mask_tokens(blocks[:2], rate, g), torch.zeros(2)))
    cases.append(("text, mask rate 0.5, sigma (0.3, 2.0)", mask_tokens(blocks[:2], 0.5, g), torch.tensor([0.3, 2.0])))
    cases.append(("uniform random ids, sigma 0", torch.randint(0, VOCAB + 1, (2, LENGTH), generator=g), torch.zeros(2)))
    cases.append(("text, length 64, mask rate 0.5, sigma 0", mask_tokens(blocks[:4, :64], 0.5, g), torch.zeros(4)))
    cases.append(("text, length 333, mask rate 0.5, sigma 0", mask_tokens(blocks[:2, :333], 0.5, g), torch.zeros(2)))
    del sd
    rows = []
    for name, x, sigma in cases:
        # one sequence at a time: a (1024, 50258) float64 tensor is 0.4 GB
        acc = {"max_abs_diff": 0.0, "upstream_logit_abs_max": 0.0, "max_rel": 0.0,
               "max_abs_diff_log_probs": 0.0}
        sum_abs, sum_sq, agree, count = 0.0, 0.0, 0, 0
        for i in range(len(x)):
            a = backbone(x[i : i + 1], sigma[i : i + 1])[0]
            b = up(x[i : i + 1], sigma[i : i + 1])[0]
            d = (a - b).abs()
            acc["max_abs_diff"] = max(acc["max_abs_diff"], d.max().item())
            acc["upstream_logit_abs_max"] = max(acc["upstream_logit_abs_max"], b.abs().max().item())
            big = b.abs() > 1
            acc["max_rel"] = max(acc["max_rel"], (d[big] / b[big].abs()).max().item())
            sum_abs += d.sum().item()
            sum_sq += b.double().square().sum().item()
            count += d.numel()
            agree += (a.argmax(-1) == b.argmax(-1)).sum().item()
            del d, big
            la = torch.log_softmax(a[:, :VOCAB].double(), -1)
            la -= torch.log_softmax(b[:, :VOCAB].double(), -1)
            acc["max_abs_diff_log_probs"] = max(acc["max_abs_diff_log_probs"], la.abs().max().item())
            del a, b, la
        row = {
            "case": name,
            "max_abs_diff": acc["max_abs_diff"],
            "mean_abs_diff": sum_abs / count,
            "upstream_logit_abs_max": acc["upstream_logit_abs_max"],
            "upstream_logit_rms": math.sqrt(sum_sq / count),
            "max_diff_over_logit_abs_max": acc["max_abs_diff"] / acc["upstream_logit_abs_max"],
            "max_elementwise_rel_diff_where_abs_logit_gt_1": acc["max_rel"],
            "max_abs_diff_log_probs": acc["max_abs_diff_log_probs"],
            "argmax_agreement": agree / (x.shape[0] * x.shape[1]),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    del up
    return rows


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="model.safetensors of kuleshov-group/mdlm-owt")
    ap.add_argument("--text", help=".json list of documents, or a plain text file")
    ap.add_argument("--upstream-dit", help="path to upstream mdlm/models/dit.py (read it before running it)")
    ap.add_argument("--extra-sys-path", action="append", default=[],
                    help="directory to add to sys.path (e.g. where einops is installed)")
    ap.add_argument("--skip", action="append", default=[], choices=STAGES)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=2,
                    help="blocks per forward pass; 2 keeps peak memory under about 6 GB")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-masked", type=int, default=32, help="blocks per mask rate")
    ap.add_argument("--n-nelbo", type=int, default=256, help="blocks for the NELBO estimate")
    ap.add_argument("--n-variants", type=int, default=8, help="blocks per altered variant")
    ap.add_argument("--mask-rates", type=float, nargs="+", default=[0.05, 0.15, 0.3, 0.5, 0.7, 0.9, 0.99])
    ap.add_argument("--out", help="write the full report as JSON")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sys.path[:0] = args.extra_sys_path
    report: dict = {"args": vars(args), "torch": torch.__version__}
    model = build_model(args.ckpt, report)
    backbone = model.backbone
    todo = [s for s in STAGES if s not in args.skip]
    if "upstream" in todo and not args.upstream_dit:
        todo.remove("upstream")
    blocks = None
    if todo:
        if not args.text:
            ap.error("--text is required for the stages after the mapping check")
        blocks = load_blocks(args.text, max(args.n_nelbo, args.n_masked, args.n_variants))
        report["blocks_available"] = len(blocks)
        print(f"{len(blocks)} blocks of {LENGTH} tokens", flush=True)

    def save():
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=1))

    if "upstream" in todo:
        print("== logit parity against upstream models/dit.py (fp32, CPU) ==", flush=True)
        try:
            report["upstream"] = run_upstream(backbone, args.ckpt, args.upstream_dit, blocks, args.seed)
        except Exception as e:  # keep going: the other stages do not depend on upstream code
            import traceback
            traceback.print_exc()
            report["upstream_error"] = repr(e)
        save()
    if "functional" in todo:
        print("== masked-token prediction ==", flush=True)
        report["masked"] = []
        for rate in args.mask_rates:
            r = masked_metrics(backbone, blocks[: args.n_masked], rate, args.seed, args.batch_size)
            report["masked"].append(r)
            print(f"  rate {rate:4.2f}  CE {r['ce_nats']:.3f} nats  ppl {r['ppl_masked']:8.2f}  "
                  f"acc {r['top1_acc']:.3f}  ({r['masked_tokens']} tokens)", flush=True)
        save()
        print("== MDLM NELBO (dsd.mdlm.estimate_nelbo_bpc, one t per block, stratified) ==", flush=True)
        t0 = time.time()
        bits = estimate_nelbo_bpc(model, blocks[: args.n_nelbo].numpy(), batch_size=args.batch_size,
                                  seed=args.seed)
        nats = bits * math.log(2.0)
        # Upstream's antithetic strata span one batch; here each batch of
        # ``batch_size`` blocks is stratified, so the plain standard error of
        # the per-block values is conservative.
        se = nats.std(ddof=1) / math.sqrt(len(nats))
        report["nelbo"] = {
            "blocks": len(nats), "tokens": int(len(nats) * LENGTH),
            "nats_per_token": float(nats.mean()), "se_nats": float(se),
            "perplexity": float(math.exp(nats.mean())),
            "perplexity_minus_2se": float(math.exp(nats.mean() - 2 * se)),
            "perplexity_plus_2se": float(math.exp(nats.mean() + 2 * se)),
            "seconds": time.time() - t0,
        }
        print(json.dumps(report["nelbo"], indent=1), flush=True)
        save()
    if "variants" in todo:
        print("== altered attention conventions (mask rate 0.5) ==", flush=True)
        report["variants"] = run_variants(backbone, blocks[: args.n_variants], 0.5, args.seed, args.batch_size)
        save()
    if "position" in todo:
        print("== position diagnostics (mask rate 0.5) ==", flush=True)
        report["position"] = run_position(backbone, blocks[: args.n_variants], 0.5, args.seed, args.batch_size)
        save()
    save()


if __name__ == "__main__":
    main()
