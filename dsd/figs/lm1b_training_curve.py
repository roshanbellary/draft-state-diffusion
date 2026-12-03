"""Held-out perplexity over training for the two draft-state arms on LM1B.

Regenerate (from dsd/):
    ../text8/.venv/bin/python figs/extract_lm1b.py
    uv run --no-project --with matplotlib --with numpy python figs/lm1b_training_curve.py

Reads figs/lm1b_monitor.csv: the monitor curve the trainer logs every 10k
steps (EMA weights, a fixed subset of 10,000 test sentences, one seed per arm).
Both arms use the same batch size, sequence length and model, so optimizer
steps are a fair x-axis. MDLM's published 1M-step test perplexity is drawn as
a grey reference; it was not rerun here.
"""

import csv
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orx_figstyle import BASELINE, COLUMN, band, figure, label_ends, save, si_ticks, use_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "lm1b_monitor.csv")
MDLM_PPL = 27.04  # Sahoo et al. 2024, LM1B, 1M steps (literature value)
ORDER = ["uniform", "spiked p=0.5"]


def load(path):
    raw = defaultdict(lambda: defaultdict(list))
    with open(path) as handle:
        for row in csv.DictReader(handle):
            raw[row["variant"]][row["seed"]].append((float(row["step"]), float(row["ppl"])))
    series = {}
    for variant, seeds in raw.items():
        curves = [sorted(points) for points in seeds.values()]
        grid = np.array([step for step, _ in curves[0]])
        runs = np.stack([np.interp(grid, [s for s, _ in c], [v for _, v in c]) for c in curves])
        series[variant] = (grid, runs)
    return series


def main():
    use_style()
    series = load(DATA)

    fig, ax = figure(width=COLUMN, ratio=0.74)
    lines, labels = [], []
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # one seed per arm; stated in the caption
        for variant in ORDER:
            steps, runs = series[variant]
            lines.append(band(ax, steps, runs))
            labels.append(variant)
    last = max(series[v][0][-1] for v in ORDER)
    (ref,) = ax.plot([0, last], [MDLM_PPL, MDLM_PPL], color=BASELINE, linestyle=(0, (4, 2)), linewidth=0.9)
    lines.append(ref)
    labels.append("MDLM (published)")

    ax.set_yscale("log")
    ax.set_ylim(24, 120)
    ax.set_yticks([25, 30, 40, 50, 70, 100])
    ax.set_yticks([], minor=True)
    ax.set_xlabel("Optimizer steps (batch 512)")
    ax.set_ylabel("Test perplexity bound (log scale)")
    label_ends(ax, lines, labels)
    ax.set_xticks([0, 250_000, 500_000, 750_000, 1_000_000])  # the labels sit past the last step
    si_ticks(ax, "x")
    ax.yaxis.set_major_formatter("{x:g}")

    save(fig, os.path.join(HERE, "lm1b_training_curve"))


if __name__ == "__main__":
    main()
