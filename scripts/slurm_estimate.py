#!/usr/bin/env python3
"""Turn a measured throughput into a time limit, a segment count and GPU-hours.

    python3 scripts/slurm_estimate.py --steps-per-sec 6.5 --steps 200000 --gpu mig90
    python3 scripts/slurm_estimate.py --steps-per-sec 3.5 --steps 1000000 --gpu mig90 \
        --time-limit 1-00:00:00 --save-every 2000 --eval-every 10000 --eval-sec 5 --seeds 3

Standard library only. Nothing here is a price: GPU-hours are hours of one
allocated GPU of the given type, and the optional billing line multiplies them
by the weights the scheduler itself reports (``scontrol show partition``).
Pass ``--price-per-gpu-hour`` to get a cost in your own units.
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess

# GPU type -> (partition, qos). Max walltime is read from scontrol when it is
# available; the fallbacks are the documented partition limits.
GPU_TYPES = {
    "b200": ("dgx-b200", "dgx", 7 * 86400),
    "mig90": ("b200-mig90", "mig", 2 * 86400),
    "mig45": ("b200-mig45", "mig", 2 * 86400),
}


def parse_time(text: str) -> int:
    """Slurm time string ([D-]HH:MM:SS, HH:MM:SS, MM:SS, MM) or '<x>h' / '<x>d' -> seconds."""
    text = text.strip()
    m = re.fullmatch(r"([0-9.]+)([hd])", text)
    if m:
        return int(float(m.group(1)) * (3600 if m.group(2) == "h" else 86400))
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
        parts = [int(p) for p in text.split(":")]
        parts += [0] * (3 - len(parts))  # D-HH[:MM[:SS]]
        h, mi, s = parts
    else:
        parts = [int(p) for p in text.split(":")]
        if len(parts) == 1:
            h, mi, s = 0, parts[0], 0
        elif len(parts) == 2:
            h, mi, s = 0, parts[0], parts[1]
        else:
            h, mi, s = parts
    return days * 86400 + h * 3600 + mi * 60 + s


def fmt_time(sec: float) -> str:
    sec = int(math.ceil(sec))
    d, rem = divmod(sec, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    return f"{d}-{h:02d}:{m:02d}:{s:02d}" if d else f"{h:02d}:{m:02d}:{s:02d}"


def round_up(sec: float, quantum: int = 1800) -> int:
    return int(math.ceil(sec / quantum) * quantum)


def partition_info(partition: str) -> dict:
    """MaxTime and billing units per GPU-hour from the live scheduler, if reachable."""
    try:
        out = subprocess.run(["scontrol", "show", "partition", partition, "--oneliner"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    info: dict = {}
    m = re.search(r"MaxTime=(\S+)", out)
    if m and m.group(1) != "UNLIMITED":
        info["max_time"] = parse_time(m.group(1))
    w = re.search(r"TRESBillingWeights=(\S+)", out)
    d = re.search(r"JobDefaults=(\S+)", out)
    if w and d:
        weights = {k.lower(): v for k, v in (kv.split("=") for kv in w.group(1).split(","))}
        defaults = dict(kv.split("=") for kv in d.group(1).split(","))
        try:
            cpus = float(defaults["DefCpuPerGPU"])
            mem_mb = float(defaults["DefMemPerGPU"])
            mem_w = weights.get("mem", "0")
            mem_units = float(mem_w.rstrip("MG")) * (mem_mb / 1024 if mem_w.endswith("G") else mem_mb)
            info["billing_per_gpu_hour"] = (float(weights.get("cpu", 0)) * cpus + mem_units
                                            + float(weights.get("gres/gpu", 0)))
            info["billing_detail"] = f"{w.group(1)} with scheduler defaults {d.group(1)}"
        except (KeyError, ValueError):
            pass
    return info


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps-per-sec", type=float, required=True, help="measured training throughput")
    p.add_argument("--steps", type=int, required=True, help="training steps still to run")
    p.add_argument("--gpu", choices=sorted(GPU_TYPES), required=True, help="GPU type (selects the partition)")
    p.add_argument("--time-limit", default=None,
                   help="per-job limit, Slurm format or e.g. 12h / 2d (default: the partition maximum)")
    p.add_argument("--seeds", type=int, default=1, help="number of identical runs")
    p.add_argument("--eval-every", type=int, default=0, help="steps between validation passes")
    p.add_argument("--eval-sec", type=float, default=0.0, help="seconds per validation pass")
    p.add_argument("--save-every", type=int, default=0,
                   help="steps between last.pt refreshes (sizes the --signal lead)")
    p.add_argument("--startup-sec", type=float, default=120.0,
                   help="per-segment start-up before the first step (imports, data, resume)")
    p.add_argument("--final-sec", type=float, default=300.0,
                   help="final full val/test report at the end of the run")
    p.add_argument("--margin", type=float, default=0.15,
                   help="safety margin on the single-job time limit suggestion")
    p.add_argument("--price-per-gpu-hour", type=float, default=None,
                   help="optional, in your own units; nothing is assumed when omitted")
    a = p.parse_args(argv)
    if a.steps_per_sec <= 0 or a.steps <= 0:
        p.error("--steps-per-sec and --steps must be positive")

    partition, qos, fallback_max = GPU_TYPES[a.gpu]
    live = partition_info(partition)
    max_time = live.get("max_time", fallback_max)
    limit = parse_time(a.time_limit) if a.time_limit else max_time

    train_sec = a.steps / a.steps_per_sec
    n_evals = a.steps // a.eval_every if a.eval_every else 0
    work_sec = train_sec + n_evals * a.eval_sec + a.final_sec  # excludes per-segment start-up

    # time a segment may give up at its end: the wind-down stops right after a
    # last.pt refresh, so on average half a save interval, at worst a whole one
    save_sec = a.save_every / a.steps_per_sec if a.save_every else 0.0
    lead = round_up(save_sec * 1.5 + a.eval_sec + 180, 60) if a.save_every else None
    usable = limit - a.startup_sec - save_sec
    print(f"GPU type {a.gpu}: partition {partition}, qos {qos}, max walltime {fmt_time(max_time)}"
          f"{'' if 'max_time' in live else ' (scontrol unavailable: documented value)'}")
    print(f"throughput {a.steps_per_sec:g} steps/s, {a.steps:,} steps"
          f"{f', {n_evals} validation passes of {a.eval_sec:g} s' if n_evals else ''}")
    print(f"expected wall-clock (training + evaluation, one run): {fmt_time(work_sec)}"
          f"  = {work_sec / 3600:.1f} h")
    if limit > max_time:
        print(f"WARNING: time limit {fmt_time(limit)} exceeds the partition maximum {fmt_time(max_time)}")
    if usable <= 0:
        print(f"ERROR: a {fmt_time(limit)} limit leaves no usable time after start-up and one checkpoint interval")
        return 1
    segments = max(1, math.ceil(work_sec / usable))
    total_sec = work_sec + segments * a.startup_sec
    print(f"time limit {fmt_time(limit)} per job -> {segments} segment(s) per run"
          f" ({fmt_time(usable)} usable per segment after {a.startup_sec:g} s start-up"
          f"{f' and one {save_sec:.0f} s checkpoint interval' if save_sec else ''})")
    gpu_h = total_sec / 3600
    print(f"GPU-hours, expected use:      {gpu_h:8.1f} per run, {gpu_h * a.seeds:8.1f} for {a.seeds} seed(s)")
    req_h = segments * limit / 3600
    print(f"GPU-hours, requested (limit): {req_h:8.1f} per run, {req_h * a.seeds:8.1f} for {a.seeds} seed(s)"
          f"   <- what admission checks, {limit / 3600:.1f} per pending job")
    single = round_up((work_sec + a.startup_sec) * (1 + a.margin))
    if single <= max_time:
        print(f"single-job suggestion: --time={fmt_time(single)} (expected + {a.margin:.0%}, rounded up to 30 min)")
    else:
        print(f"does not fit one job on {partition} even at the maximum; use segments (CHAIN=1, "
              f"MAX_SEGMENTS>={segments + 1})")
    if lead is not None:
        print(f"last.pt every {a.save_every} steps = {save_sec:.0f} s -> use --signal=B:USR1@{lead} or more")
    if "billing_per_gpu_hour" in live:
        b = live["billing_per_gpu_hour"]
        print(f"scheduler billing units: {b:.1f} per GPU-hour -> {b * gpu_h * a.seeds:,.0f} expected, "
              f"{b * req_h * a.seeds:,.0f} requested ({live['billing_detail']})")
    if a.price_per_gpu_hour is not None:
        print(f"cost at {a.price_per_gpu_hour:g} per GPU-hour: {a.price_per_gpu_hour * gpu_h * a.seeds:,.2f} expected, "
              f"{a.price_per_gpu_hour * req_h * a.seeds:,.2f} if every segment ran to its limit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
