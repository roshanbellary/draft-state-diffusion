"""GPU throughput benchmark for the text8 transformer backbone (12L / 768d, ~85M).

Measures, on real text8 batches drawn exactly as ``train_evaluator.py`` draws
them (random-offset length-256 crops of the train split):

  * training throughput (bf16 autocast, with and without torch.compile, plus one
    fp32 reference): steps/s, sequences/s, tokens/s, peak GPU memory;
  * forward-only (inference) throughput;
  * time per batch of the input pipeline alone.

The model is the autoregressive evaluator. It is a PROXY for the bidirectional
diffusion transformers of the same size, not the same model.

Nothing is trained to convergence and no checkpoint is written. The JSON result
is rewritten after every setting, so a time-out still leaves data.

    python benchmark/bench_throughput.py --config configs/evaluator.yaml
    python benchmark/bench_throughput.py --tiny            # CPU bug check
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TEXT8_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TEXT8_ROOT))

from text8_pipeline.data import load_split  # noqa: E402
from text8_pipeline.evaluator import ARTransformer, EvaluatorConfig  # noqa: E402
from text8_pipeline.train_evaluator import TrainConfig, lr_at  # noqa: E402

LN2 = math.log(2.0)
T_START = time.time()


class Recorder:
    """Result dict + log file; the JSON is rewritten atomically on every save."""

    def __init__(self, out_dir: Path, tag: str):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = out_dir / f"bench_{tag}.json"
        self.log_path = out_dir / f"bench_{tag}.log"
        self.log_f = open(self.log_path, "a")
        self.data: dict = {"status": "running", "settings": []}

    def log(self, msg: str) -> None:
        line = f"[{time.time() - T_START:7.1f}s] {msg}"
        print(line, flush=True)
        self.log_f.write(line + "\n")
        self.log_f.flush()

    def save(self) -> None:
        self.data["elapsed_sec"] = round(time.time() - T_START, 2)
        tmp = self.json_path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=2)
        tmp.replace(self.json_path)


def _run(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"<failed: {e!r}>"


def environment_info() -> dict:
    info = {
        "hostname": platform.node(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cpu_count_os": os.cpu_count(),
        "cpus_allowed": len(os.sched_getaffinity(0)),
        "torch_num_threads": torch.get_num_threads(),
        "slurm": {k: v for k, v in os.environ.items()
                  if k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_QOS", "SLURM_JOB_GPUS",
                           "SLURM_CPUS_PER_GPU", "SLURM_CPUS_ON_NODE", "SLURM_MEM_PER_GPU",
                           "SLURM_MEM_PER_NODE", "SLURM_JOB_NODELIST", "CUDA_VISIBLE_DEVICES")},
    }
    info["nvidia_smi_query"] = _run([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
        "--format=csv"])
    info["nvidia_smi"] = _run(["nvidia-smi"])
    if torch.cuda.is_available():
        try:
            p = torch.cuda.get_device_properties(0)
            info.update({
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_count": torch.cuda.device_count(),
                "gpu_total_memory_gb": round(p.total_memory / 2**30, 2),
                "gpu_capability": list(torch.cuda.get_device_capability(0)),
                "torch_arch_list": torch.cuda.get_arch_list(),
                "cudnn": torch.backends.cudnn.version(),
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            })
        except Exception as e:  # noqa: BLE001
            info["gpu_query_error"] = repr(e)
    return info


class Batcher:
    """Same batch construction as train_evaluator.train()."""

    def __init__(self, train_ids: torch.Tensor, seq_len: int, device: torch.device, seed: int = 0):
        self.ids, self.L, self.device = train_ids, seq_len, device
        self.offsets = torch.arange(seq_len)
        self.gen = torch.Generator().manual_seed(seed)

    def cpu_batch(self, bs: int) -> torch.Tensor:
        starts = torch.randint(0, len(self.ids) - self.L + 1, (bs,), generator=self.gen)
        return self.ids[starts[:, None] + self.offsets].long()

    def batch(self, bs: int) -> torch.Tensor:
        return self.cpu_batch(bs).to(self.device, non_blocking=True)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def loss_fn(fwd, x: torch.Tensor) -> torch.Tensor:
    """Identical to ARTransformer.nll_bits(x).mean(), but through ``fwd`` so a
    compiled module can be used."""
    logits = fwd(x)
    return (F.cross_entropy(logits.float().transpose(1, 2), x, reduction="none") / LN2).mean()


def bench_data(rec: Recorder, batcher: Batcher, bs: int, n: int) -> dict:
    device = batcher.device
    for _ in range(3):
        batcher.batch(bs)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(n):
        batcher.cpu_batch(bs)
    cpu_ms = (time.perf_counter() - t0) / n * 1e3
    t0 = time.perf_counter()
    for _ in range(n):
        batcher.batch(bs)
    sync(device)
    full_ms = (time.perf_counter() - t0) / n * 1e3
    res = {"kind": "data", "batch_size": bs, "batches": n,
           "cpu_crop_ms_per_batch": round(cpu_ms, 4),
           "crop_plus_transfer_ms_per_batch": round(full_ms, 4)}
    rec.log(f"data bs={bs}: crop {cpu_ms:.3f} ms/batch, crop+to({device.type}) {full_ms:.3f} ms/batch")
    return res


def bench_model(rec: Recorder, cfg: TrainConfig, batcher: Batcher, *, mode: str, bs: int,
                precision: str, compile_: bool, warmup: int, steps: int, deadline: float) -> dict:
    """mode: 'train' (full optimizer step as in train_evaluator) or 'forward'
    (eval mode, no_grad, logits only)."""
    device = batcher.device
    L = cfg.model.seq_len
    res = {"kind": mode, "batch_size": bs, "precision": precision, "compiled": compile_,
           "warmup_steps": warmup, "status": "started"}
    name = f"{mode} bs={bs} {precision}{' compiled' if compile_ else ''}"
    use_amp = precision == "bf16" and device.type == "cuda"
    if precision == "bf16" and not use_amp:
        res["note"] = "bf16 autocast is CUDA-only in this pipeline; ran fp32 on CPU"
    model = opt = fwd = None
    try:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(cfg.seed)
        model = ARTransformer(cfg.model).to(device)
        res["num_params"] = model.num_params()
        fwd = torch.compile(model) if compile_ else model
        if mode == "train":
            decay = [p for p in model.parameters() if p.ndim >= 2]
            no_decay = [p for p in model.parameters() if p.ndim < 2]
            opt = torch.optim.AdamW(
                [{"params": decay, "weight_decay": cfg.weight_decay},
                 {"params": no_decay, "weight_decay": 0.0}],
                lr=cfg.lr, betas=tuple(cfg.betas))
            model.train()
        else:
            model.eval()

        def step_fn(i: int) -> float:
            x = batcher.batch(bs)
            if mode == "train":
                for g in opt.param_groups:
                    g["lr"] = lr_at(i, cfg)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    loss = loss_fn(fwd, x)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                return loss.item()  # the training loop also syncs here every step
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                 enabled=use_amp):
                out = fwd(x)
            return float(out[0, 0, 0])  # forces completion of the forward pass

        # first step separately: includes cuDNN/cuBLAS init and, if compiled, compilation
        t0 = time.perf_counter()
        first = step_fn(0)
        sync(device)
        res["first_step_sec"] = round(time.perf_counter() - t0, 3)
        if compile_:
            res["compile_sec_first_step"] = res["first_step_sec"]
        for i in range(1, warmup):
            step_fn(i)
            if time.time() > deadline:
                raise TimeoutError("deadline reached during warm-up")
        sync(device)
        res["warmup_total_sec"] = round(time.perf_counter() - t0, 3)

        times, last = [], first
        sync(device)
        t_all = time.perf_counter()
        for i in range(steps):
            t1 = time.perf_counter()
            last = step_fn(warmup + i)
            times.append(time.perf_counter() - t1)
            if time.time() > deadline:
                res["note_deadline"] = "stopped early at the time budget"
                break
        sync(device)
        total = time.perf_counter() - t_all
        n = len(times)
        ts = np.array(times)
        res.update({
            "timed_steps": n,
            "timed_sec": round(total, 4),
            "steps_per_sec": round(n / total, 4),
            "seqs_per_sec": round(n * bs / total, 2),
            "tokens_per_sec": round(n * bs * L / total, 1),
            "ms_per_step_mean": round(total / n * 1e3, 3),
            "ms_per_step_median": round(float(np.median(ts)) * 1e3, 3),
            "ms_per_step_p05": round(float(np.percentile(ts, 5)) * 1e3, 3),
            "ms_per_step_p95": round(float(np.percentile(ts, 95)) * 1e3, 3),
            "first_value": round(first, 4), "last_value": round(last, 4),
            "value_meaning": "train loss in bits/char" if mode == "train" else "one logit",
            "finite": bool(math.isfinite(last)),
        })
        if device.type == "cuda":
            res["peak_mem_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            res["peak_mem_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        res["status"] = "ok"
        rec.log(f"{name}: {res['steps_per_sec']:.2f} steps/s, {res['seqs_per_sec']:.0f} seq/s, "
                f"{res['tokens_per_sec']:.0f} tok/s, median {res['ms_per_step_median']:.1f} ms/step, "
                f"peak mem {res.get('peak_mem_allocated_gb', float('nan')):.2f} GB, "
                f"first step {res['first_step_sec']:.1f}s, value {first:.3f}->{last:.3f} ({n} steps)")
    except Exception as e:  # noqa: BLE001  (OOM, compile failure, deadline, ...)
        res["status"] = "failed"
        res["error"] = f"{type(e).__name__}: {str(e)[:2000]}"
        res["traceback_tail"] = traceback.format_exc()[-3000:]
        rec.log(f"{name}: FAILED {res['error'][:300]}")
    finally:
        del model, opt, fwd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(TEXT8_ROOT / "configs" / "evaluator.yaml"))
    p.add_argument("--out-dir", default=str(TEXT8_ROOT / "results" / "benchmark"))
    p.add_argument("--tag", default=os.environ.get("SLURM_JOB_ID", "local"))
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[512, 256])
    p.add_argument("--large-batch-sizes", type=int, nargs="*", default=[1024, 2048])
    p.add_argument("--fp32-batch-size", type=int, default=256)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--data-batches", type=int, default=200)
    p.add_argument("--time-budget-sec", type=float, default=780.0,
                   help="no new setting starts after this; running loops stop shortly after")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--tiny", action="store_true", help="tiny model + few steps (CPU bug check only)")
    args = p.parse_args(argv)

    rec = Recorder(Path(args.out_dir), args.tag)
    cfg = TrainConfig.from_yaml(args.config)
    if args.tiny:
        cfg.model = EvaluatorConfig(n_layer=2, n_head=2, d_model=64, dropout=0.1)
        args.batch_sizes, args.large_batch_sizes, args.fp32_batch_size = [8, 4], [16], 4
        args.warmup, args.steps, args.data_batches = 2, 3, 5
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    rec.data.update({
        "args": vars(args), "tiny": args.tiny, "device": str(device),
        "model_cfg": {k: getattr(cfg.model, k) for k in ("n_layer", "n_head", "d_model", "dropout",
                                                         "seq_len", "vocab_size")},
        "proxy_note": "AR evaluator (causal attention) used as a throughput proxy for same-size "
                      "bidirectional diffusion transformers; not the same model.",
    })
    rec.log(f"benchmark start: tag={args.tag} device={device} tiny={args.tiny}")
    rec.save()

    # 1. environment first, before anything can fail on the GPU
    env = environment_info()
    rec.data["env"] = env
    rec.save()
    for k, v in env.items():
        if k != "nvidia_smi":
            rec.log(f"env {k}: {v}")
    rec.log("nvidia-smi:\n" + env["nvidia_smi"])

    budget_end = T_START + args.time_budget_sec
    hard_deadline = budget_end + 60.0

    def add(res: dict) -> None:
        rec.data["settings"].append(res)
        rec.save()

    def have_time(what: str, need: float = 45.0) -> bool:
        left = budget_end - time.time()
        if left < need:
            rec.log(f"SKIP {what}: {left:.0f}s left in the time budget")
            rec.data.setdefault("skipped", []).append(what)
            rec.save()
            return False
        return True

    try:
        if device.type == "cuda":  # minimal GPU sanity check, recorded on its own
            t0 = time.perf_counter()
            a = torch.randn(2048, 2048, device=device)
            ok = bool(torch.isfinite((a @ a).sum()).item())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ok_bf16 = bool(torch.isfinite((a @ a).float().sum()).item())
            rec.data["gpu_sanity"] = {"matmul_finite": ok, "bf16_matmul_finite": ok_bf16,
                                      "sec": round(time.perf_counter() - t0, 3)}
            rec.log(f"gpu sanity: {rec.data['gpu_sanity']}")
            rec.save()

        t0 = time.perf_counter()
        train_ids = torch.from_numpy(np.ascontiguousarray(load_split("train", cfg.data_dir)))
        rec.data["data_load_sec"] = round(time.perf_counter() - t0, 3)
        rec.log(f"loaded train split: {len(train_ids):,} chars in {rec.data['data_load_sec']}s")
        batcher = Batcher(train_ids, cfg.model.seq_len, device, cfg.seed)

        # 2. input pipeline alone
        for bs in sorted(set(args.batch_sizes + args.large_batch_sizes)):
            add(bench_data(rec, batcher, bs, args.data_batches))

        common = dict(warmup=args.warmup, steps=args.steps, deadline=hard_deadline)
        # 3. plain bf16 training (the planning numbers)
        for bs in args.batch_sizes:
            if have_time(f"train bf16 bs={bs}"):
                add(bench_model(rec, cfg, batcher, mode="train", bs=bs, precision="bf16",
                                compile_=False, **common))
        # 4. forward-only
        for bs in args.batch_sizes:
            if have_time(f"forward bf16 bs={bs}"):
                add(bench_model(rec, cfg, batcher, mode="forward", bs=bs, precision="bf16",
                                compile_=False, **common))
        # 5. fp32 reference
        if have_time(f"train fp32 bs={args.fp32_batch_size}", 90):
            add(bench_model(rec, cfg, batcher, mode="train", bs=args.fp32_batch_size,
                            precision="fp32", compile_=False, **common))
        # 6. larger batches (does the GPU saturate?)
        for bs in args.large_batch_sizes:
            if have_time(f"train bf16 bs={bs}", 90):
                add(bench_model(rec, cfg, batcher, mode="train", bs=bs, precision="bf16",
                                compile_=False, **common))
        # 7. torch.compile last: its warm-up is the only step that cannot be bounded
        if not args.no_compile:
            for mode in ("train", "forward"):
                for bs in args.batch_sizes:
                    if have_time(f"{mode} bf16 compiled bs={bs}", 150):
                        add(bench_model(rec, cfg, batcher, mode=mode, bs=bs, precision="bf16",
                                        compile_=True, **common))
        rec.data["status"] = "complete"
    except Exception as e:  # noqa: BLE001
        rec.data["status"] = "error"
        rec.data["error"] = f"{type(e).__name__}: {e}"
        rec.data["traceback"] = traceback.format_exc()
        rec.log("ERROR\n" + traceback.format_exc())
    if device.type == "cuda":
        rec.data["nvidia_smi_end"] = _run([
            "nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv"])
    rec.save()
    rec.log(f"done: status={rec.data['status']} json={rec.json_path} log={rec.log_path}")
    return 0 if rec.data["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
