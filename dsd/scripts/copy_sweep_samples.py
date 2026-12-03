"""Sample quality of one sweep arm at several NFE, judged by a frozen text8 AR evaluator.

    python scripts/copy_sweep_samples.py --ckpt checkpoints/copy_sweep/copy_g0.5/final.pt \
        --kind copy --evaluator ../text8/checkpoints/evaluator_sweep/best.pt --out samples_g0.5.json

Per NFE: judge bits/char of the samples (mean and s.e.; lower = the judge finds
them more likely) and unigram entropy of the samples in bits (guards against
low-entropy, repetitive samples scoring well). Same seed and sample count for
every arm.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "text8"))

from dsd.draft_state import load_draft_state, sample  # noqa: E402
from dsd.mdlm import ancestral_sample, load_mdlm, make_generator  # noqa: E402
from text8_pipeline.evaluator import load_evaluator, score_bpc  # noqa: E402

VOCAB = "abcdefghijklmnopqrstuvwxyz "


def unigram_entropy_bits(ids: np.ndarray) -> float:
    c = np.bincount(ids.ravel(), minlength=27).astype(float)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def diversity(ids: np.ndarray) -> dict:
    """Distinct-word and distinct-char-4-gram ratios over all samples (higher = more diverse)."""
    words, grams = [], []
    for row in ids:
        text = "".join(VOCAB[i] for i in row)
        words += text.split()[1:-1]  # drop cut-off edge words
        grams += [text[j:j + 4] for j in range(len(text) - 3)]
    return {"distinct_words": len(set(words)) / max(len(words), 1),
            "distinct_4grams": len(set(grams)) / max(len(grams), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--kind", choices=["mdlm", "copy"], required=True)
    ap.add_argument("--evaluator", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nfe", default="8,16,32,64,256")
    ap.add_argument("--num-samples", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = (load_mdlm if args.kind == "mdlm" else load_draft_state)(args.ckpt, device=dev)[0]
    judge, _ = load_evaluator(args.evaluator, device=dev)
    T = args.temperature
    if args.kind == "mdlm" and T != 1.0:
        raw = model.log_p_x0
        model.log_p_x0 = lambda *a, **k: torch.log_softmax(raw(*a, **k) / T, dim=-1)
    res = {"ckpt": args.ckpt, "kind": args.kind, "temperature": T, "num_samples": args.num_samples, "by_nfe": {}}
    for nfe in [int(n) for n in args.nfe.split(",")]:
        g = make_generator(args.seed, dev)
        chunks, stats, t0 = [], {"reviewed": 0, "changed": 0}, time.time()
        for _ in range(0, args.num_samples, args.batch):
            if args.kind == "mdlm":
                ids, _ = ancestral_sample(model, args.batch, args.seq_len, nfe, g)
            else:
                ids, _, st = sample(model, args.batch, args.seq_len, nfe, g, temperature=T)
                stats["reviewed"] += st["reviewed"]
                stats["changed"] += st["changed"]
            chunks.append(ids.cpu())
        ids = torch.cat(chunks)[: args.num_samples].numpy()
        bpc = score_bpc(judge, ids, device=dev)
        r = {"judge_bpc": float(bpc.mean()), "judge_bpc_se": float(bpc.std() / np.sqrt(len(bpc))),
             "unigram_entropy_bits": unigram_entropy_bits(ids), **diversity(ids), "seconds": time.time() - t0,
             "example": "".join(VOCAB[i] for i in ids[0][:160])}
        if args.kind == "copy":
            r["redraws_per_finalized"] = stats["changed"] / max(stats["reviewed"], 1)
        res["by_nfe"][nfe] = r
        print(f"nfe {nfe:4d}  judge_bpc {r['judge_bpc']:.4f} ± {r['judge_bpc_se']:.4f}  "
              f"H1 {r['unigram_entropy_bits']:.3f} dw {r['distinct_words']:.3f} d4 {r['distinct_4grams']:.3f}  {r['example'][:80]!r}", flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
