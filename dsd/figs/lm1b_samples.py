"""Sample quality against the number of network calls, both draft-state arms.

Regenerate (from dsd/):
    ../text8/.venv/bin/python figs/extract_lm1b.py
    uv run --no-project --with matplotlib --with numpy python figs/lm1b_samples.py

Reads figs/lm1b_samples.csv (from results/lm1b/<arm>.json, written by
scripts/eval_lm1b.py): per NFE, the generative perplexity of the samples under
GPT-2 Large, the mean unigram entropy per sample, and the fraction of review
steps that changed the drafted token. One trained model per arm and one
sampling seed, so there are no intervals.
"""

import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orx_figstyle import TEXT, figure_grid, panel_labels, save, use_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "lm1b_samples.csv")
ORDER = ["uniform", "spiked p=0.5"]
PANELS = [("gen_ppl", "Gen. perplexity (GPT-2 Large)"),
          ("unigram_entropy", "Unigram entropy (nats)"),
          ("changed_frac", "Reviews changing the draft")]


def load(path):
    rows = defaultdict(list)
    with open(path) as handle:
        for row in csv.DictReader(handle):
            rows[row["variant"]].append(row)
    return {v: sorted(r, key=lambda x: int(x["nfe"])) for v, r in rows.items()}


def main():
    use_style()
    data = load(DATA)
    fig, axes = figure_grid(1, 3, width=TEXT, ratio=0.36)
    handles = []
    for ax, (key, ylabel) in zip(axes, PANELS):
        handles = []
        for variant in ORDER:
            rows = [r for r in data[variant] if r[key] != ""]
            (line,) = ax.plot([int(r["nfe"]) for r in rows], [float(r[key]) for r in rows],
                              marker="o", markersize=2.5, label=variant)
            handles.append(line)
        ax.set_xscale("log", base=2)
        nfes = sorted({int(r["nfe"]) for v in ORDER for r in data[v]})
        ax.set_xticks(nfes)
        ax.set_xticks([], minor=True)
        ax.xaxis.set_major_formatter("{x:g}")
        ax.set_xlabel("Network calls (NFE)")
        ax.set_ylabel(ylabel)
    panel_labels(axes)
    fig.legend(handles=handles, loc="outside lower center", ncols=len(ORDER))
    save(fig, os.path.join(HERE, "lm1b_samples"))


if __name__ == "__main__":
    main()
