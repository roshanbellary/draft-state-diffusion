"""Sample and evaluate one sampler configuration of the block self-correction study (OpenWebText).

    python scripts/eval_selfcorr.py --drafter blockgen-multi16 --method selfcorr --K 4 --select snis \\
        --steps 4 --num-samples 64 --out results/selfcorr/multi16_snis_K4_T4.json

Methods (see dsd/selfcorr.py): ``selfcorr`` (K drafts + AR-mode weights; --select snis | imh |
argmax_ar), ``block`` (plain block drafting), ``s2d2`` (token-level self-speculation), ``ar``
(token by token: block size 1 of a block checkpoint, or the causal ``blockgen-ar`` checkpoint).
``--target`` names an external AR model for the weights (default: the drafter's own AR mode).

Metrics written to ``--out`` (JSON):
  gen_ppl, entropy           GPT-2 Large gen-PPL and unigram entropy (dsd/owt_metrics.py; the
                             ReMDM/ProSeCo protocol already used for the OWT slate)
  nfe_per_seq                sequential forward calls per generated sequence (all models)
  query_tokens_per_seq       model query tokens per sequence (compute proxy; drafts count K times)
  seconds_per_seq            wall-clock per sequence, batch time / batch size
  blocks                     per-block diagnostics averaged over blocks: ess_frac, max_w, logw_sd,
                             accept_rate (imh), log_p_ar_chosen vs log_p_ar_mean, S2D2 acceptance
  score                      NLL per token of the samples under --score-model's AR mode. With the
                             default (the selfcorr target itself) it favours selfcorr / argmax_ar by
                             construction: a diagnostic, not the quality metric (gen-PPL is)
  data                       (optional) AR-mode NLL/PPL of --score-model on validation blocks
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsd import owt_data, owt_metrics  # noqa: E402
from dsd.block_lm import BlockLM  # noqa: E402
from dsd.blockdit import CHECKPOINTS, load_checkpoint  # noqa: E402
from dsd.selfcorr import SamplerConfig, ar_nll, config_dict, generate  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def mean_blocks(blocks: list[dict]) -> dict:
    keys = sorted({k for b in blocks for k in b})
    out = {}
    for k in keys:
        vals = [b[k] for b in blocks if k in b and b[k] is not None and math.isfinite(b[k])]
        if vals:
            out[k] = float(np.mean(vals))
    if "accepted" in out and "proposed" in out:
        tot_a = sum(b.get("accepted", 0) for b in blocks)
        tot_p = sum(b.get("proposed", 0) for b in blocks)
        out["s2d2_accept_frac"] = tot_a / max(tot_p, 1)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drafter", required=True, choices=sorted(CHECKPOINTS))
    p.add_argument("--target", default="self", help="'self' or a checkpoint name with an AR mode")
    p.add_argument("--method", default="selfcorr", choices=["selfcorr", "block", "s2d2", "ar"])
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--select", default="snis", choices=["snis", "imh", "argmax_ar", "none"])
    p.add_argument("--weight", default="trajectory", choices=["trajectory", "naive"])
    p.add_argument("--position-rule", default="ancestral", choices=["ancestral", "plackett_luce"])
    p.add_argument("--pl-tau", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0, help="drafter / AR sampler nucleus (not allowed with snis/imh)")
    p.add_argument("--target-temperature", type=float, default=1.0)
    p.add_argument("--target-top-p", type=float, default=1.0)
    p.add_argument("--s2d2-min-span", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--num-samples", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=16, help="sequences per batch (x K rows for selfcorr)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp32"], help="bf16 applies on CUDA only")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--gen-ppl-model", default="gpt2-large", help="'none' to skip")
    p.add_argument("--gen-ppl-batch", type=int, default=16)
    p.add_argument("--score-model", default="auto",
                   help="checkpoint whose AR mode scores the samples; 'auto' = target or drafter if it has one, "
                        "'none' to skip")
    p.add_argument("--data-dir", default=str(ROOT / "data" / "owt"))
    p.add_argument("--data-blocks", type=int, default=0, help="validation blocks for the data NLL of --score-model")
    p.add_argument("--data-len", type=int, default=1024)
    p.add_argument("--save-samples", type=int, default=8, help="decoded samples stored in the JSON")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    cfg = SamplerConfig(method=a.method, block_size=a.block_size, steps=a.steps, K=a.K, select=a.select,
                        weight=a.weight, position_rule=a.position_rule, pl_tau=a.pl_tau,
                        temperature=a.temperature, top_p=a.top_p, target_temperature=a.target_temperature,
                        target_top_p=a.target_top_p, s2d2_min_span=a.s2d2_min_span)
    if a.method == "block":
        cfg.K, cfg.select = 1, "none"
    cfg.validate()

    t_load = time.time()
    models = {}

    def get(name):
        if name not in models:
            m, spec = load_checkpoint(name, dev)
            models[name] = BlockLM(m, spec, precision=a.precision, ctx_block=max(spec.block_sizes))
        return models[name]

    drafter = get(a.drafter)
    target = None if a.target == "self" else get(a.target)
    score_name = a.score_model
    if score_name == "auto":
        score_name = a.target if a.target != "self" else (
            a.drafter if 1 in CHECKPOINTS[a.drafter].block_sizes or CHECKPOINTS[a.drafter].kind == "ar" else "none")
    load_s = time.time() - t_load

    gen = torch.Generator(device=dev).manual_seed(a.seed)
    samples, blocks, nfe, qtok, secs = [], [], [], [], 0.0
    for i in range(0, a.num_samples, a.batch_size):
        n = min(a.batch_size, a.num_samples - i)
        out, st = generate(drafter, cfg, n, a.seq_len, target=target, gen=gen)
        samples.append(out.cpu())
        blocks += st.blocks
        nfe.append(st.nfe)
        qtok.append(st.query_tokens / n)
        secs += st.seconds
        print(f"batch {i // a.batch_size}: {n} seqs, nfe {st.nfe}, {st.seconds:.1f}s", flush=True)
    tokens = torch.cat(samples)

    res = {
        "config": {**config_dict(cfg), "drafter": a.drafter, "target": a.target, "seq_len": a.seq_len,
                   "num_samples": a.num_samples, "batch_size": a.batch_size, "seed": a.seed,
                   "precision": a.precision, "device": str(dev)},
        "checkpoints": {name: {"repo": lm.spec.repo, "revision": lm.spec.revision, "subfolder": lm.spec.subfolder}
                        for name, lm in models.items()},
        "git_commit": git_commit(),
        "nfe_per_seq": float(np.mean(nfe)),
        "query_tokens_per_seq": float(np.mean(qtok)),
        "seconds_per_seq": secs / a.num_samples,
        "load_seconds": load_s,
        "blocks": mean_blocks(blocks),
    }
    res.update(owt_metrics.sample_entropy(tokens.numpy()))
    texts = owt_data.decode(tokens.numpy())
    if a.gen_ppl_model != "none":
        res.update(owt_metrics.gen_ppl(texts, dev, model_name=a.gen_ppl_model, batch_size=a.gen_ppl_batch,
                                       max_length=min(1024, a.seq_len + 64)))
    if score_name != "none":
        sc = get(score_name)
        res["score"] = {"model": score_name, **ar_nll(sc, tokens, chunk=16, batch=a.batch_size)}
        if a.data_blocks:
            data = np.asarray(owt_data.load_owt("valid", a.data_dir)[: a.data_blocks, : a.data_len]).astype(np.int64)
            res["data"] = {"model": score_name, "blocks": a.data_blocks, "len": a.data_len,
                           "data_dir": a.data_dir, **ar_nll(sc, torch.from_numpy(data), chunk=16, batch=a.batch_size)}
    res["examples"] = texts[: a.save_samples]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    summary = {k: res.get(k) for k in ("gen_ppl", "entropy", "nfe_per_seq", "seconds_per_seq")}
    summary["blocks"] = res["blocks"]
    summary["score"] = res.get("score")
    summary["data"] = res.get("data")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
