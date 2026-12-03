"""Evaluate a draft-state LM1B checkpoint: test bound / PPL and samples per NFE.

    python scripts/eval_lm1b.py --ckpt checkpoints/draft_lm1b_uniform/final.pt \
        --out results/lm1b/uniform.json --nfe 16 32 64 128 256 --num-samples 1024 --gen-ppl

1. Bound (unless --no-bound): corrected NELBO B on the full LM1B test split
   (token-weighted over non-pad tokens, as MDLM's test metric), ``--bound-mc``
   (t, draft, z) draws per sentence. Reports B in nats/bits per token, PPL =
   exp(B), the uncorrected bound, the credit H(d|x) and the mask/draft split.
2. Samples per NFE (``dsd.draft_state.sample``, exactly NFE network calls),
   fixed seed. Metrics: fraction of reviews that changed the draft, mean
   unigram entropy of each sample's non-special tokens, and with --gen-ppl
   the generative perplexity under GPT-2 Large of the detokenized samples
   (``<|endoftext|>`` prefix, NLL over all GPT-2 tokens of the text,
   token-weighted). A few decoded samples are stored.

Run from ``dsd/``. Writes one JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsd.draft_state import estimate_nelbo, load_draft_state, make_generator, sample  # noqa: E402
from dsd import tracking  # noqa: E402
from dsd.lm1b_data import CLS_ID, PAD_ID, SEP_ID, decode, load_lm1b  # noqa: E402


def unigram_entropy(ids: np.ndarray) -> float:
    """Mean over samples of the entropy (nats) of each sample's token histogram,
    ignoring [CLS]/[SEP]/[PAD]."""
    ents = []
    for row in ids:
        row = row[(row != PAD_ID) & (row != CLS_ID) & (row != SEP_ID)]
        if len(row) == 0:
            continue
        _, c = np.unique(row, return_counts=True)
        p = c / c.sum()
        ents.append(float(-(p * np.log(p)).sum()))
    return float(np.mean(ents)) if ents else float("nan")


_LM = {}


@torch.no_grad()
def gen_ppl(texts: list[str], device, model_name: str = "gpt2-large", batch_size: int = 16) -> dict:
    import transformers

    if model_name not in _LM:  # load once for all NFE values
        _LM[model_name] = (transformers.AutoTokenizer.from_pretrained(model_name),
                           transformers.AutoModelForCausalLM.from_pretrained(model_name).to(device).eval())
    tok, lm = _LM[model_name]
    bos = tok.bos_token_id
    total_nll, total_tok = 0.0, 0
    for i in range(0, len(texts), batch_size):
        enc = [[bos] + tok.encode(t)[: lm.config.n_positions - 1] for t in texts[i: i + batch_size]]
        enc = [e for e in enc if len(e) > 1]
        if not enc:
            continue
        L = max(map(len, enc))
        ids = torch.full((len(enc), L), bos, dtype=torch.long)
        att = torch.zeros_like(ids)
        for j, e in enumerate(enc):
            ids[j, : len(e)] = torch.tensor(e)
            att[j, : len(e)] = 1
        ids, att = ids.to(device), att.to(device)
        logits = lm(ids, attention_mask=att).logits.float()
        nll = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
        m = att[:, 1:].float()
        total_nll += float((nll * m).sum())
        total_tok += int(m.sum())
    return {"gen_ppl": math.exp(total_nll / max(total_tok, 1)), "gen_ppl_tokens": total_tok,
            "gen_ppl_model": model_name}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default=str(ROOT / "data" / "lm1b"))
    p.add_argument("--device", default="auto")
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--amp", type=int, default=1, help="bf16 autocast on CUDA")
    p.add_argument("--no-bound", action="store_true")
    p.add_argument("--bound-mc", type=int, default=1)
    p.add_argument("--bound-blocks", type=int, default=0, help="0 = full test split")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--nfe", type=int, nargs="*", default=[16, 32, 64, 128, 256])
    p.add_argument("--num-samples", type=int, default=1024)
    p.add_argument("--sample-batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gen-ppl", action="store_true")
    p.add_argument("--gen-ppl-model", default="gpt2-large")
    p.add_argument("--keep-samples", type=int, default=8)
    a = p.parse_args(argv)

    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if a.device == "auto" else a.device))
    amp = bool(a.amp) and device.type == "cuda"
    model, meta = load_draft_state(a.ckpt, device, use_ema=not a.no_ema)
    cfg = model.cfg
    res = {"ckpt": str(Path(a.ckpt).resolve()), "step": meta.get("step"),
           "smoke": (meta.get("train_cfg") or {}).get("smoke"), "weights": "raw" if a.no_ema else "ema",
           "p_correct": cfg.p_correct, "num_params": model.num_params(), "device": str(device)}

    if not a.no_bound:
        test = load_lm1b("test", a.data_dir)
        if a.bound_blocks:
            idx = np.linspace(0, len(test) - 1, a.bound_blocks).round().astype(np.int64)
            test = test[idx]
        t0 = time.time()
        res["bound"] = estimate_nelbo(model, test, a.batch_size, seed=a.seed, n_mc=a.bound_mc, amp=amp)
        res["bound"]["seconds"] = round(time.time() - t0, 1)
        print(f"test bound: {res['bound']['nelbo_nats']:.4f} nats/token  PPL {res['bound']['ppl']}", flush=True)

    res["samples"] = {}
    for nfe in a.nfe:
        g = make_generator(a.seed, device)
        chunks, stats, t0 = [], {"reviewed": 0, "changed": 0}, time.time()
        for start in range(0, a.num_samples, a.sample_batch):
            n = min(a.sample_batch, a.num_samples - start)
            ids, calls, st = sample(model, n, cfg.seq_len, nfe, generator=g, amp=amp)
            assert calls == nfe
            chunks.append(ids.cpu().numpy())
            stats["reviewed"] += st["reviewed"]
            stats["changed"] += st["changed"]
        ids = np.concatenate(chunks)
        texts = decode(ids)
        entry = {"nfe": nfe, "num_samples": len(ids), "seconds": round(time.time() - t0, 1),
                 "changed_frac": stats["changed"] / max(stats["reviewed"], 1),
                 "unigram_entropy": unigram_entropy(ids), "examples": texts[: a.keep_samples]}
        if a.gen_ppl:
            entry |= gen_ppl(texts, device, a.gen_ppl_model)
        res["samples"][str(nfe)] = entry
        print(f"nfe {nfe}: changed {entry['changed_frac']:.3f}  entropy {entry['unigram_entropy']:.3f}"
              + (f"  gen_ppl {entry['gen_ppl']:.2f}" if a.gen_ppl else ""), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, allow_nan=False))
    print(f"-> {out}")
    # Weights & Biases, only if WANDB_PROJECT is set (see dsd/tracking.py)
    tracking.log_eval_result(res, out.parent, name=f"eval-{Path(a.ckpt).resolve().parent.name}",
                             config={"bound_mc": a.bound_mc, "seed": a.seed, "eval_args": vars(a)})


if __name__ == "__main__":
    main()
