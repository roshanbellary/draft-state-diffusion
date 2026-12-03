#!/usr/bin/env python
"""Cluster spend of this project's SLURM jobs, grouped by experiment.

    python scripts/slurm_costs.py                 # since 2026-11-13, this user
    python scripts/slurm_costs.py --since 2026-11-22 --jobs

Reads ``sacct`` and converts billing to PC: a job's ``billing`` TRES divided
by 1000 is its PC per hour (full B200 = 1.0, b200-mig90 slice = 0.5,
b200-mig45 = 0.25, CPU jobs by their core count), and 1 PC = $1. Jobs are
grouped by job name (``GROUPS``, first match wins); running jobs count their
elapsed time so far. The account-level figure is ``parcc_sreport``.
"""
from __future__ import annotations

import argparse
import getpass
import re
import subprocess
from collections import defaultdict

GROUPS = [  # (label, regex on the job name)
    ("misc (mail watcher, data prep, CPU)", r"mail|^prep-lm1b$|^bash$|^prepare|^prep-owt"),
    ("LM1B training (2 arms, 1M steps)", r"^draft-lm1b"),
    ("LM1B evaluation and extra metrics", r"^eval-(draft|lm1b|mdlm)"),
    ("teacher-draft pilot and benchmark", r"^td-lm1b|^bench"),
    ("OWT round-2 training", r"^td-r2-"),
    ("OWT round-2 evaluation and ablations", r"^owt-.*rho"),
    ("OWT correction diagnostics", r"^diag-"),
    ("OWT round-1 training (4 arms)", r"^td-"),
    ("OWT round-1 arm evaluation and ablations", r"^owt-.*(control|teacher|uniform|arm-smoke)"),
    ("OWT E0 baselines (incl. pilots, reruns)", r"^owt"),
]


def group_of(name: str) -> str:
    for label, pat in GROUPS:
        if re.search(pat, name):
            return label
    return f"other: {name}"


def read_jobs(since: str, user: str):
    out = subprocess.run(["sacct", "-u", user, "-S", since, "-X", "-n", "-P", "-o",
                          "JobID,JobName,Partition,State,ElapsedRaw,AllocTRES"],
                         check=True, capture_output=True, text=True).stdout
    for line in out.splitlines():
        job, name, part, state, elapsed, tres = line.split("|")
        m = re.search(r"billing=(\d+)", tres)
        if not m or not elapsed:
            continue
        hours = int(elapsed) / 3600
        yield {"job": job, "name": name, "partition": part, "state": state.split()[0], "hours": hours,
               "pc": int(m.group(1)) / 1000 * hours}


def main(argv=None) -> float:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--since", default="2026-11-13")
    p.add_argument("--user", default=getpass.getuser())
    p.add_argument("--jobs", action="store_true", help="also list every job")
    p.add_argument("--markdown", action="store_true")
    a = p.parse_args(argv)
    jobs = list(read_jobs(a.since, a.user))
    agg = defaultdict(lambda: [0, 0.0, 0.0])
    for j in jobs:
        g = agg[group_of(j["name"])]
        g[0] += 1
        g[1] += j["hours"]
        g[2] += j["pc"]
    order = [label for label, _ in GROUPS if label in agg] + sorted(k for k in agg if k.startswith("other"))
    total = sum(v[2] for v in agg.values())
    if a.markdown:
        print("| experiment | jobs | job-hours | PC ($) |\n|---|---|---|---|")
        for k in order:
            print(f"| {k} | {agg[k][0]} | {agg[k][1]:.1f} | {agg[k][2]:.1f} |")
        print(f"| **total since {a.since}** | {len(jobs)} | {sum(v[1] for v in agg.values()):.1f} | **{total:.1f}** |")
    else:
        for k in order:
            print(f"{k:44s} jobs={agg[k][0]:3d}  hours={agg[k][1]:7.1f}  PC={agg[k][2]:7.1f}")
        print(f"{'TOTAL since ' + a.since:44s} jobs={len(jobs):3d}  hours={sum(v[1] for v in agg.values()):7.1f}  PC={total:7.1f}")
    if a.jobs:
        for j in jobs:
            print(f"  {j['job']:>10s} {j['name']:36s} {j['partition']:11s} {j['state']:10s} {j['hours']:6.2f} h  {j['pc']:6.2f} PC")
    return total


if __name__ == "__main__":
    main()
