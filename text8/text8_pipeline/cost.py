"""Cost harness: batch-matched latency, peak memory, tokens/sec of a sampler.

"Batch-matched" means every method is timed with the same ``batch_size``,
``seq_len`` and hardware; only then are latencies comparable. The harness
records the hardware it ran on so mismatches are visible in the result file.
"""

from __future__ import annotations

import platform
import resource
import socket
import time

import numpy as np
import torch


def hardware_info(device: str | torch.device = "cpu") -> dict:
    device = torch.device(device)
    info = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        info["gpu_name"] = torch.cuda.get_device_name(idx)
        info["gpu_total_memory_mb"] = torch.cuda.get_device_properties(idx).total_memory / 2**20
        info["cuda"] = torch.version.cuda
    return info


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_cost(sample_fn, batch_size: int, seq_len: int, nfe: int,
                 n_batches: int = 5, warmup: int = 1, seed: int = 0,
                 device: str | torch.device = "cpu") -> dict:
    """Time ``sample_fn(batch_size, seq_len, nfe, seed)``.

    Returns per-batch latency statistics (seconds), tokens/sec
    (batch_size*seq_len / mean latency), and peak memory.

    Peak memory: on CUDA, ``torch.cuda.max_memory_allocated`` during the timed
    batches (reset after warmup) plus max reserved. On CPU only the process
    peak RSS is available, which is a lifetime high-water mark of the whole
    process (includes the evaluator etc.) and is reported under a different
    key so it is never confused with the GPU number.
    """
    device = torch.device(device)
    for i in range(warmup):
        sample_fn(batch_size, seq_len, nfe, seed + i)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    times = []
    for i in range(n_batches):
        _sync(device)
        t0 = time.perf_counter()
        out = sample_fn(batch_size, seq_len, nfe, seed + warmup + i)
        _sync(device)
        times.append(time.perf_counter() - t0)
        if tuple(out.shape) != (batch_size, seq_len):
            raise ValueError(f"sampler returned shape {tuple(out.shape)}, expected {(batch_size, seq_len)}")
    t = np.asarray(times)

    res = {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "nfe": nfe,
        "n_batches": n_batches,
        "warmup_batches": warmup,
        "latency_s_mean": float(t.mean()),
        "latency_s_std": float(t.std(ddof=1)) if len(t) > 1 else 0.0,
        "latency_s_median": float(np.median(t)),
        "latency_s_min": float(t.min()),
        "latency_s_per_sample": float(t.mean() / batch_size),
        "tokens_per_sec": float(batch_size * seq_len / t.mean()),
        "peak_memory_mb": None,
        "peak_memory_reserved_mb": None,
        "process_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "hardware": hardware_info(device),
    }
    if device.type == "cuda":
        res["peak_memory_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
        res["peak_memory_reserved_mb"] = torch.cuda.max_memory_reserved(device) / 2**20
    return res
