"""Single evaluation entry point: one JSON per (model, checkpoint, NFE, eval seed).

    python -m text8_pipeline.evaluate --sampler unigram --model unigram \\
        --nfe 16 --seed 0 --evaluator-ckpt checkpoints/evaluator/best.pt

    python -m text8_pipeline.evaluate --sampler my_pkg.adapters:make_mdlm \\
        --sampler-arg ckpt=/path/to/mdlm.ckpt --model mdlm --checkpoint seed0-step1000k \\
        --nfe 8 16 32 64 --seed 0 --evaluator-ckpt checkpoints/evaluator/best.pt --bound

Output: ``<out-dir>/<model>/<checkpoint>/nfe<NFE>_seed<SEED>.json``.
The sampler interface is documented in ``text8_pipeline/samplers.py``.
Python API: ``run_eval(sampler, ...)``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import DEFAULT_DATA_DIR, DEFAULT_MANIFEST, DEFAULT_RESULTS_DIR, PROJECT_ROOT
from .cost import hardware_info, measure_cost
from .data import SEQ_LEN, load_blocks, load_manifest, subsample_blocks
from .evaluator import load_evaluator, score_bpc
from .metrics import as_ids, bootstrap_mean, compute_metrics
from .samplers import load_sampler

SCHEMA_VERSION = 1
DEFAULT_NUM_SAMPLES = 10_000


def batch_seed(eval_seed: int, batch_index: int) -> int:
    """Deterministic per-batch seed derived from the evaluation seed."""
    return int(np.random.SeedSequence([int(eval_seed), int(batch_index)]).generate_state(1)[0])


def _sample_fn(sampler):
    return sampler.sample if hasattr(sampler, "sample") else sampler


def generate(sampler, num_samples: int, seq_len: int, nfe: int, eval_seed: int,
             batch_size: int) -> tuple[np.ndarray, dict]:
    """Draw ``num_samples`` sequences in batches. Returns (ids (N, L) uint8, info)."""
    fn = _sample_fn(sampler)
    out, nfes, t0 = [], set(), time.perf_counter()
    for i, start in enumerate(range(0, num_samples, batch_size)):
        b = min(batch_size, num_samples - start)
        x = as_ids(fn(b, seq_len, nfe, batch_seed(eval_seed, i)))
        if x.shape != (b, seq_len):
            raise ValueError(f"sampler returned shape {x.shape}, expected {(b, seq_len)}")
        out.append(x.astype(np.uint8))
        if getattr(sampler, "last_nfe", None) is not None:
            nfes.add(int(sampler.last_nfe))
    info = {
        "sample_batch_size": batch_size,
        "generation_wall_s": time.perf_counter() - t0,
        "nfe_reported_by_sampler": sorted(nfes) if nfes else None,
    }
    return np.concatenate(out), info


def estimate_bound(sampler, test_blocks: np.ndarray, eval_seed: int, batch_size: int,
                   n_boot: int) -> dict | None:
    """Aggregate the sampler's per-sequence ``bound_bpc`` hook over test blocks."""
    hook = getattr(sampler, "bound_bpc", None)
    if hook is None:
        return None
    parts: dict[str, list] = {}
    for i, start in enumerate(range(0, len(test_blocks), batch_size)):
        tokens = torch.from_numpy(test_blocks[start : start + batch_size].astype(np.int64))
        r = hook(tokens, batch_seed(eval_seed, 1_000_000 + i))
        if not isinstance(r, dict):
            r = {"bound_bpc": r}
        if "bound_bpc" not in r:
            raise ValueError("bound_bpc hook must return a 'bound_bpc' entry")
        for k, v in r.items():
            v = np.asarray(v.detach().cpu() if hasattr(v, "detach") else v, dtype=np.float64)
            if v.shape != (len(tokens),):
                raise ValueError(f"bound hook entry {k!r} has shape {v.shape}, expected ({len(tokens)},)")
            parts.setdefault(k, []).append(v)
    out = {k: bootstrap_mean(np.concatenate(v), n_boot, eval_seed) for k, v in parts.items()}
    out["num_test_sequences"] = int(len(test_blocks))
    out["note"] = "upper bound on test BPC; CI = bootstrap over test sequences"
    return out


def _git_state() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=PROJECT_ROOT, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain", "--", str(PROJECT_ROOT)))}


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=+-]+", "_", str(s)).strip("_") or "none"


def result_path(out_dir, model: str, checkpoint: str, nfe: int, eval_seed: int) -> Path:
    return Path(out_dir) / _slug(model) / _slug(checkpoint) / f"nfe{int(nfe):04d}_seed{int(eval_seed)}.json"


def run_eval(
    sampler,
    model: str | None = None,
    checkpoint: str = "none",
    nfe: int = 16,
    eval_seed: int = 0,
    num_samples: int = DEFAULT_NUM_SAMPLES,
    seq_len: int = SEQ_LEN,
    sample_batch_size: int = 500,
    evaluator=None,
    evaluator_info: dict | None = None,
    evaluator_batch_size: int = 500,
    evaluator_device: str = "cpu",
    evaluator_amp: bool = False,
    bound: bool = False,
    bound_max_seqs: int = 0,
    bound_batch_size: int = 500,
    cost: bool = True,
    cost_batch_size: int = 256,
    cost_batches: int = 5,
    cost_warmup: int = 1,
    n_boot: int = 1000,
    reference: bool = True,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    out_dir: str | Path | None = DEFAULT_RESULTS_DIR,
    save_samples: bool = False,
    samples: np.ndarray | None = None,
    overwrite: bool = False,
) -> dict:
    """Evaluate one (model, checkpoint, NFE, eval seed) cell and write its JSON.

    sampler     object/callable following ``samplers.py`` (may be None when
                pre-generated ``samples`` (N, L) are passed; cost and bound
                are then skipped).
    evaluator   a loaded ``ARTransformer`` (see ``load_evaluator``) or None to
                skip evaluator BPC (the result then carries a warning).
    out_dir     None = do not write a file, just return the dict.
    """
    model = model or getattr(sampler, "name", None) or "unnamed"
    path = result_path(out_dir, model, checkpoint, nfe, eval_seed) if out_dir is not None else None
    if path is not None and path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists (pass overwrite=True / --overwrite)")
    warnings = []

    # ---- samples
    if samples is None:
        samples, gen_info = generate(sampler, num_samples, seq_len, nfe, eval_seed, sample_batch_size)
    else:
        samples = as_ids(samples).astype(np.uint8)
        gen_info = {"source": "pre-generated samples; NFE and seed are as declared by the caller"}
        num_samples, seq_len = samples.shape
    reported = gen_info.get("nfe_reported_by_sampler")
    if reported and reported != [nfe] and reported != [0]:
        warnings.append(f"sampler reported NFE {reported}, requested {nfe}")
    if num_samples < DEFAULT_NUM_SAMPLES:
        warnings.append(f"num_samples={num_samples} is below the plan default {DEFAULT_NUM_SAMPLES}")

    # ---- evaluator BPC + metrics
    eval_bpc = None
    if evaluator is not None:
        eval_bpc = score_bpc(evaluator, samples, evaluator_batch_size, evaluator_device, evaluator_amp)
        if (evaluator_info or {}).get("smoke"):
            warnings.append("evaluator checkpoint is a SMOKE checkpoint; eval_bpc is not reportable")
    else:
        warnings.append("no evaluator given; eval_bpc missing")
    metrics = compute_metrics(samples, eval_bpc, n_boot=n_boot, seed=eval_seed)

    # ---- reference values from real test blocks (same N, same code path)
    manifest, ref, test_blocks = None, None, None
    if Path(manifest_path).exists():
        manifest = load_manifest(manifest_path)
    try:
        test_blocks = load_blocks("test", data_dir, seq_len)
    except FileNotFoundError:
        if reference or bound:
            warnings.append("test split not found; reference metrics / bound skipped")
    if reference and test_blocks is not None:
        ref_blocks = subsample_blocks(test_blocks, num_samples)
        ref_bpc = None
        if evaluator is not None:
            ref_bpc = score_bpc(evaluator, ref_blocks, evaluator_batch_size, evaluator_device, evaluator_amp)
        ref = {
            "source": f"{len(ref_blocks)} evenly spaced test blocks",
            "num_sequences": int(len(ref_blocks)),
            "metrics": {k: v["value"] for k, v in compute_metrics(ref_blocks, ref_bpc, n_boot=0).items()},
        }
        if manifest is not None:
            ref["test_split_unigram_entropy_bits"] = manifest["splits"]["test"]["unigram_entropy_bits"]

    # ---- likelihood bound (optional sampler hook)
    bound_res = None
    if bound and sampler is not None and test_blocks is not None:
        tb = subsample_blocks(test_blocks, bound_max_seqs) if bound_max_seqs else test_blocks
        bound_res = estimate_bound(sampler, tb, eval_seed, bound_batch_size, n_boot)
        if bound_res is None:
            warnings.append("bound requested but sampler has no bound_bpc hook (n/c)")

    # ---- cost
    cost_res = None
    if cost and sampler is not None:
        cost_res = measure_cost(_sample_fn(sampler), cost_batch_size, seq_len, nfe,
                                n_batches=cost_batches, warmup=cost_warmup,
                                seed=batch_seed(eval_seed, 2_000_000),
                                device=getattr(sampler, "device", "cpu"))

    result = {
        "schema_version": SCHEMA_VERSION,
        "model": model,
        "checkpoint": checkpoint,
        "nfe": int(nfe),
        "eval_seed": int(eval_seed),
        "num_samples": int(num_samples),
        "seq_len": int(seq_len),
        "metrics": metrics,
        "reference": ref,
        "bound": bound_res,
        "cost": cost_res,
        "generation": gen_info,
        "sampler_info": sampler.info() if hasattr(sampler, "info") else None,
        "evaluator": evaluator_info,
        "bootstrap": {"n_boot": n_boot, "unit": "generated sequence", "ci": "percentile 95%"},
        "data": None if manifest is None else {
            "source_zip_sha256": manifest["source_zip_sha256"],
            "raw_sha256": manifest["raw_sha256"],
            "test_npy_sha256": manifest["splits"]["test"]["npy_sha256"],
        },
        "environment": hardware_info(evaluator_device),
        "git": _git_state(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "warnings": warnings,
    }
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if save_samples:
            np.save(path.with_suffix(".samples.npy"), samples)
            result["samples_file"] = path.with_suffix(".samples.npy").name
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        tmp.replace(path)
        result["result_file"] = str(path)
    return result


def _parse_kv(items) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--sampler-arg expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sampler", help="'unigram', 'uniform', or 'module.path:factory'")
    p.add_argument("--sampler-arg", action="append", metavar="KEY=VALUE",
                   help="keyword argument for the sampler factory (repeatable; YAML-typed)")
    p.add_argument("--samples-file", help="evaluate a pre-generated (N, L) .npy of ids instead of a sampler")
    p.add_argument("--model", help="model name in the result path (default: sampler.name)")
    p.add_argument("--checkpoint", default="none", help="checkpoint label in the result path")
    p.add_argument("--nfe", type=int, nargs="+", default=[16])
    p.add_argument("--seed", type=int, nargs="+", default=[0], help="evaluation seed(s)")
    p.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    p.add_argument("--seq-len", type=int, default=SEQ_LEN)
    p.add_argument("--sample-batch-size", type=int, default=500)
    p.add_argument("--evaluator-ckpt", help="frozen AR evaluator checkpoint (best.pt)")
    p.add_argument("--no-evaluator", action="store_true", help="explicitly skip evaluator BPC")
    p.add_argument("--evaluator-batch-size", type=int, default=500)
    p.add_argument("--device", default="auto", help="device for the evaluator: auto | cpu | cuda")
    p.add_argument("--bound", action="store_true", help="call the sampler's bound_bpc hook on test blocks")
    p.add_argument("--bound-max-seqs", type=int, default=0, help="0 = all test blocks")
    p.add_argument("--no-cost", action="store_true")
    p.add_argument("--cost-batch-size", type=int, default=256)
    p.add_argument("--cost-batches", type=int, default=5)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--no-reference", action="store_true")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--out-dir", default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--save-samples", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    if bool(args.sampler) == bool(args.samples_file):
        p.error("give exactly one of --sampler / --samples-file")
    if not args.evaluator_ckpt and not args.no_evaluator:
        p.error("give --evaluator-ckpt, or pass --no-evaluator to skip evaluator BPC on purpose")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    sampler = load_sampler(args.sampler, **_parse_kv(args.sampler_arg)) if args.sampler else None
    samples = np.load(args.samples_file) if args.samples_file else None
    if samples is not None and (len(args.nfe) > 1 or len(args.seed) > 1):
        p.error("--samples-file holds one (NFE, seed) cell; give a single --nfe and --seed")
    evaluator, ev_info = (None, None)
    if args.evaluator_ckpt:
        evaluator, ev_info = load_evaluator(args.evaluator_ckpt, device)

    results = []
    for nfe in args.nfe:
        for seed in args.seed:
            r = run_eval(
                sampler, model=args.model, checkpoint=args.checkpoint, nfe=nfe, eval_seed=seed,
                num_samples=args.num_samples, seq_len=args.seq_len,
                sample_batch_size=args.sample_batch_size, evaluator=evaluator,
                evaluator_info=ev_info, evaluator_batch_size=args.evaluator_batch_size,
                evaluator_device=device, evaluator_amp=False,  # fp32 scoring
                bound=args.bound, bound_max_seqs=args.bound_max_seqs,
                cost=not args.no_cost, cost_batch_size=args.cost_batch_size,
                cost_batches=args.cost_batches, n_boot=args.n_boot,
                reference=not args.no_reference, data_dir=args.data_dir,
                manifest_path=args.manifest, out_dir=args.out_dir,
                save_samples=args.save_samples, samples=samples, overwrite=args.overwrite,
            )
            m = r["metrics"]
            line = "  ".join(f"{k}={m[k]['value']:.4f}" for k in
                             ("eval_bpc", "unigram_entropy_bits", "dist4_pooled", "rep16") if k in m)
            print(f"[{r['model']}/{r['checkpoint']} nfe={nfe} seed={seed}] {line} -> {r['result_file']}")
            for w in r["warnings"]:
                print(f"  warning: {w}")
            results.append(r)
    return results


if __name__ == "__main__":
    main()
