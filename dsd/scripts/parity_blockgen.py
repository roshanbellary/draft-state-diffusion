"""Check ``dsd.blockdit`` / ``dsd.block_lm`` against the upstream implementations on released weights.

    python scripts/parity_blockgen.py --upstream-dir <dir> [--checks multi ar bd3lm] [--device cpu]

* BlockGen (github.com/jdeschena/blockgen, pinned commit below): the code is fetched into
  ``--upstream-dir`` and imported from there; it is not copied into this repository (no license file).
  Its ``models/`` import ``flash_attn``; on machines without it, this script registers a pure-torch
  stand-in for the four functions used (rotary embedding and causal attention) in its own process.
  Checks: ``forward_generate`` (block 16 after a clean prefix) and ``forward_ar_verify`` of
  ``blockgen-multi16``; the causal AR baseline ``blockgen-ar``.
* BD3-LM: ``kuleshov-group/bd3lm-owt-block_size16`` through its own Hugging Face modeling code
  (``trust_remote_code``, pinned revision), sampling path without KV cache.

Compares float32 log-probabilities (mask id excluded) and prints the max absolute difference per
check; exits 1 if any exceeds ``--tol``. The BlockGen checks are only independent of our rotary
convention when the real ``flash_attn`` is installed (GPU node); with the stand-in they check masks,
cache and layers. ``--bf16`` runs both sides under CUDA bf16 autocast (use ``--tol`` about 0.1).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsd.block_lm import BlockLM  # noqa: E402
from dsd.blockdit import BD3LM_REVS, MASK_ID, load_checkpoint  # noqa: E402

BLOCKGEN_CODE_COMMIT = "6f52b0da3aa961d7cd268fe2d7c20cd94b3f51ae"


def fetch_blockgen(dest: Path) -> Path:
    out = dest / f"blockgen-{BLOCKGEN_CODE_COMMIT[:12]}"
    if not (out / "models" / "block_dit.py").exists():
        out.mkdir(parents=True, exist_ok=True)
        url = f"https://codeload.github.com/jdeschena/blockgen/tar.gz/{BLOCKGEN_CODE_COMMIT}"
        subprocess.run(f"curl -sfL {url} | tar -xz -C {out} --strip-components=1", shell=True, check=True)
    return out


def install_flash_attn_stub() -> None:
    try:
        import flash_attn  # noqa: F401
        return
    except ImportError:
        pass

    def apply_rotary_emb_torch(x, cos, sin, interleaved=False):
        assert not interleaved
        d = cos.shape[-1] * 2
        cos, sin = cos[:x.shape[1], None, :], sin[:x.shape[1], None, :]
        x1, x2 = x[..., : d // 2], x[..., d // 2: d]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., d:]], dim=-1)

    def apply_rotary_emb_qkv_(qkv, cos, sin, *a, **k):
        qkv[:, :, 0] = apply_rotary_emb_torch(qkv[:, :, 0], cos, sin)
        qkv[:, :, 1] = apply_rotary_emb_torch(qkv[:, :, 1], cos, sin)
        return qkv

    def flash_attn_func(q, k, v, causal=False, **kw):
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                             is_causal=causal)
        return out.transpose(1, 2)

    fa = types.ModuleType("flash_attn")
    fa.flash_attn_func = flash_attn_func
    layers = types.ModuleType("flash_attn.layers")
    rot = types.ModuleType("flash_attn.layers.rotary")
    rot.apply_rotary_emb_torch = apply_rotary_emb_torch
    rot.apply_rotary_emb_qkv_ = apply_rotary_emb_qkv_
    fa.layers, layers.rotary = layers, rot
    sys.modules.update({"flash_attn": fa, "flash_attn.layers": layers, "flash_attn.layers.rotary": rot})


def upstream_logprobs(logits):
    logits = logits.float().clone()
    logits[..., MASK_ID] = -float("inf")
    return torch.log_softmax(logits, -1)


def maxdiff(a, b):
    finite = torch.isfinite(a) & torch.isfinite(b)
    return float((a - b)[finite].abs().max())


def check_multi(up_dir, device, prefix, block):
    import omegaconf
    sys.path.insert(0, str(up_dir))
    from models.block_dit import BlockDiT as UpBlockDiT  # type: ignore

    ours, spec = load_checkpoint("blockgen-multi16", device)
    cfg = omegaconf.OmegaConf.create({
        "model": {"length": 1024, "hidden_size": 768, "cond_dim": 128, "n_heads": 12, "n_blocks": 12,
                  "dropout": 0.1, "attn_backend": "sdpa", "x0_causal": True},
        "algo": {"adaLN": True}, "sampler": {"use_kv_cache": False}})
    up = UpBlockDiT(cfg, vocab_size=50258)
    up.load_state_dict(ours.state_dict(), strict=True)  # same names; ours was loaded strictly from the release
    up = up.to(device).eval()
    B = prefix.shape[0]
    sigma = torch.zeros(B, device=device)
    res = {}
    with torch.no_grad():
        ctx = types.SimpleNamespace(mode="generate", block_size=block.shape[1])
        lp_up = upstream_logprobs(up(prefix, block, sigma, ctx))
        lm = BlockLM(ours, spec)
        lm.reset(B)
        lm.commit(prefix)
        res["multi16_generate"] = maxdiff(lm.draft_logprobs(block), lp_up)
        gen = torch.where(block == MASK_ID, torch.randint(0, 50257, block.shape, device=device), block)
        ctx = types.SimpleNamespace(mode="ar_verify", block_size=block.shape[1])
        lp_up = upstream_logprobs(up(torch.cat([prefix, gen], 1), torch.full_like(gen, MASK_ID), sigma, ctx))
        lm.reset(B)
        lm.commit(prefix)
        res["multi16_ar_verify"] = maxdiff(lm.ar_logprobs(gen), lp_up)
        # incremental path: commit half the prefix, draft (caches it), commit the rest, then AR mode
        h = prefix.shape[1] // 2
        lm.reset(B)
        lm.commit(prefix[:, :h])
        lm.draft_logprobs(torch.full_like(block, MASK_ID))
        lm.commit(prefix[:, h:])
        res["multi16_ar_verify_incremental"] = maxdiff(lm.ar_logprobs(gen), lp_up)
        lm.reset(B)
        lm.commit(prefix[:, :h])
        lm.ar_logprobs(prefix[:, h:])
        lm.commit(prefix[:, h:])
        ctx = types.SimpleNamespace(mode="generate", block_size=block.shape[1])
        res["multi16_generate_incremental"] = maxdiff(lm.draft_logprobs(block),
                                                      upstream_logprobs(up(prefix, block, sigma, ctx)))
    return res


def check_ar(up_dir, device, seq):
    import omegaconf
    sys.path.insert(0, str(up_dir))
    from models.dit import DIT  # type: ignore

    ours, spec = load_checkpoint("blockgen-ar", device)
    cfg = omegaconf.OmegaConf.create({
        "model": {"hidden_size": 768, "cond_dim": 128, "n_heads": 12, "n_blocks": 12, "dropout": 0.1},
        "algo": {"causal_attention": True, "adaLN": False}})
    up = DIT(cfg, vocab_size=50258)
    up.load_state_dict(ours.state_dict(), strict=True)
    up = up.to(device).eval()
    with torch.no_grad():
        lp_up = upstream_logprobs(up(None, seq, None, None))  # position i predicts token i + 1
        lm = BlockLM(ours, spec)
        lm.reset(seq.shape[0])
        lp_ours = lm.ar_logprobs(seq)  # position i: log p(seq_i | seq_<i)
    return {"ar_causal": maxdiff(lp_ours[:, 1:], lp_up[:, :-1])}


def check_bd3lm(device, prefix, block):
    import transformers

    repo, rev = "kuleshov-group/bd3lm-owt-block_size16", BD3LM_REVS[16]
    conf = transformers.AutoConfig.from_pretrained(repo, revision=rev, trust_remote_code=True)
    conf.attn_backend = "sdpa"
    up = transformers.AutoModelForMaskedLM.from_pretrained(repo, revision=rev, config=conf,
                                                           trust_remote_code=True).to(device).eval()
    ours, spec = load_checkpoint("bd3lm-16", device)
    B = prefix.shape[0]
    with torch.no_grad():
        x = torch.cat([prefix, block], 1)
        out = up(input_ids=x, timesteps=torch.zeros(B, device=device), sample_mode=True, store_kv=False)
        # a plain tensor is the logits themselves (out[0] would be the first batch row)
        logits = out.logits if hasattr(out, "logits") else (out if torch.is_tensor(out) else out[0])
        lp_up = upstream_logprobs(logits[:, prefix.shape[1]:])
        lm = BlockLM(ours, spec)
        lm.reset(B)
        lm.commit(prefix)
        return {"bd3lm16_generate": maxdiff(lm.draft_logprobs(block), lp_up)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--upstream-dir", required=True)
    p.add_argument("--checks", nargs="+", default=["multi", "ar", "bd3lm"], choices=["multi", "ar", "bd3lm"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--tol", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action="store_true", help="CUDA bf16 autocast on both sides")
    a = p.parse_args(argv)
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    prefix = torch.randint(0, 50257, (2, 32), device=dev)
    prefix[:, 0] = 50256
    block = torch.randint(0, 50257, (2, 16), device=dev)
    block[torch.rand(2, 16, device=dev) < 0.6] = MASK_ID
    import importlib.util
    real_fa = importlib.util.find_spec("flash_attn") is not None  # checked before any stand-in is registered
    res = {}
    if a.bf16:
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if {"multi", "ar"} & set(a.checks):
        up_dir = fetch_blockgen(Path(a.upstream_dir))
        install_flash_attn_stub()
        if "multi" in a.checks:
            res.update(check_multi(up_dir, dev, prefix, block))
        if "ar" in a.checks:
            res.update(check_ar(up_dir, dev, prefix))
    if "bd3lm" in a.checks:
        res.update(check_bd3lm(dev, prefix, block))
    ok = all(v <= a.tol for v in res.values())
    print(json.dumps({"max_abs_logprob_diff": res, "tol": a.tol, "pass": ok, "bf16": a.bf16,
                      "real_flash_attn": bool(real_fa)}, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
