"""Consolidated draft-state results: one registry, paper figures and tables.

    python scripts/paper_figures.py                       # from dsd/; writes docs/figures/*.png, docs/figures/tables.md
    python scripts/paper_figures.py --results-dir results/owt   # on the cluster: raw JSONs override the registry

Every number in REGISTRY is transcribed from a committed record (the `src` field names it). The raw
files those records were generated from (`results/owt/<name>/T<T>_seed<seed>.json`) are gitignored and
live on the cluster. When `--results-dir` holds JSONs for a series name, they replace the transcribed
values (seeds averaged). The runs queued on 2026-11-28 and 2026-11-30 (repeated-review strength sweep,
ReMDM strength sweep, round-1 arms and the hidden rho = 0.5 arm under repeated review, training seeds,
round-3 copy process) are transcribed from the progress log on branch `draft-lm1b` (R5-R7 below).

Metrics on OpenWebText (length 1024, nucleus 0.9 in bf16 on upstream's shape, 5,000 samples unless a
series says otherwise): gen-PPL under GPT-2 Large, unigram entropy, MAUVE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TS = [32, 64, 128, 256, 512, 1024]
N = None

# Fixed categorical order (validated default palette, light mode); baselines are neutral inks.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, GRAY, LIGHT = "#1f1f1f", "#7a7a7a", "#b5b5b5"

R1 = "dsd/docs/results_owt_round1.md"
R2 = "brainstorming/11-progress-log.md @ origin/runs-r3, entry 2026-11-26"
R3 = "brainstorming/11-progress-log.md @ origin/runs-r3, entry 2026-11-28"
R4 = "brainstorming/14-owt-self-renoise-results.md (results/owt_copy_2026-11-30/all.json)"
_DL = "brainstorming/11-progress-log.md @ origin/draft-lm1b, entry "
R5 = _DL + "2026-11-28 (evening): repeated review survives its controls"
R6 = _DL + "2026-12-01: the headline holds across training seeds"
R7 = _DL + "2026-11-30: round-3 samples"


def s(gen, ent=None, mauve=None):
    """Per-T lists aligned with TS -> {T: dict}."""
    out = {}
    for i, T in enumerate(TS):
        g = gen[i] if i < len(gen) else None
        if g is None:
            continue
        out[T] = {"gen_ppl": g,
                  "entropy": ent[i] if ent and i < len(ent) else None,
                  "mauve": mauve[i] if mauve and i < len(mauve) else None}
    return out


# name: eval result name (directory under results/owt).
# kind: baseline | baseline-sweep (ReMDM strengths) | ours (default sampler) | ours-sampler (redraft on
# rho = 0.5) | ours-control (other arms under redraft) | ours-seed (extra seeds / copy + redraft; tables only)
REGISTRY = {
    "mdlm": dict(label="MDLM (released)", kind="baseline", src=R1, style=dict(color=INK, ls="-"),
                 data=s([100.9, 72.7, 60.3, 54.7, 52.4, 51.1], [5.598, 5.549, 5.506, 5.482, 5.467, 5.454],
                        [0.007, 0.010, 0.016, 0.024, 0.035, 0.039])),
    "td-mdlm-control": dict(label="MDLM control (20k ft)", kind="baseline", src=R1, style=dict(color=INK, ls=":"),
                            data=s([108.4, 77.4, 64.1, 58.0, 54.9, 53.3], [5.604, 5.556, 5.515, 5.490, 5.468, 5.453],
                                   [0.007, 0.010, 0.018, 0.019, 0.029, 0.028])),
    "remdm": dict(label="ReMDM (η=0.04)", kind="baseline", src=R1, style=dict(color=GRAY, ls="--"),
                  data=s([94.6, 60.9, 42.7, 30.7, 21.7, 28.7], [5.579, 5.506, 5.427, 5.335, 5.205, 5.368],
                         [0.007, 0.019, 0.067, 0.193, 0.345, 0.387])),
    "proseco": dict(label="ProSeCo", kind="baseline", src=R1, style=dict(color=LIGHT, ls="--"),
                    data=s([118.4, 40.8, 23.0, 16.5, 13.3, 10.9], [5.634, 5.541, 5.450, 5.367, 5.298, 5.221],
                           [0.006, 0.037, 0.311, 0.602, 0.653, 0.615])),
    # --- forward processes (single review per draft, the default sampler) ---
    "td-teacher-visible": dict(label="teacher, visible, ρ=0.25", kind="ours", src=R1, style=dict(color=C[0]),
                               process="teacher kernel, visible tag, ρ=0.25",
                               data=s([111.4, 86.4, 75.4, 70.2, 68.5, 67.3], [5.618, 5.581, 5.553, 5.535, 5.519, 5.506],
                                      [0.006, 0.008, 0.011, 0.014, 0.015, 0.017])),
    "td-teacher-hidden": dict(label="teacher, hidden, ρ=0.25", kind="ours", src=R1, style=dict(color=C[1]),
                              process="teacher kernel, hidden tag, ρ=0.25",
                              data=s([145.6, 112.2, 97.4, 89.8, 86.9, 85.8], [5.624, 5.590, 5.564, 5.542, 5.529, 5.520],
                                     [0.005, 0.006, 0.007, 0.008, 0.008, 0.008])),
    "td-uniform-visible": dict(label="uniform, visible, ρ=0.25", kind="ours", src=R1, style=dict(color=C[2]),
                               process="uniform kernel, visible tag, ρ=0.25",
                               data=s([181.9, 152.8, 140.4, 135.4, 132.5, 132.3], [5.651, 5.641, 5.631, 5.629, 5.625, 5.621],
                                      [0.005, 0.005, 0.006, 0.006, 0.006, 0.006])),
    "td-teacher-visible-rho050": dict(label="teacher, visible, ρ=0.5", kind="ours", src=R2 + "; " + R3 + "; " + R7,
                                      style=dict(color=C[3]), process="teacher kernel, visible tag, ρ=0.5",
                                      data=s([98.4, 79.5, 70.6, 66.7, 64.6, 63.8],
                                             [5.575, 5.550, 5.528, 5.509, 5.495, 5.488],
                                             [0.006, 0.008, 0.012, 0.014, 0.014, 0.017])),
    "td-teacher-visible-rho-mixed": dict(label="teacher, visible, ρ~U[0,1)", kind="ours", src=R2 + "; " + R3,
                                         style=dict(color=C[4]), process="teacher kernel, visible tag, ρ per sequence",
                                         data=s([102.3, 81.1, 72.8, 68.9, N, 65.7], [5.555, 5.535, 5.523],
                                                [0.006, 0.008, 0.011])),
    "self_g2": dict(label="copy, self re-noise g=2 (1k samples)", kind="ours", src=R4, style=dict(color=C[7]),
                    process="copy process, self re-noise g=2",
                    data=s([315.4, 205.4, 158.4, 145.7], [5.70, 5.64, 5.58, 5.57], [0.005, 0.006, 0.008, 0.011])),
    "td-copy-g05": dict(label="copy, uniform re-noise g=0.5", kind="ours", src=R7, style=dict(color=C[7], ls="--"),
                        process="copy process, uniform re-noise g=0.5 (round 3)",
                        data=s([113.2, 86.0, 74.2, 69.0, 66.0, 65.3], [5.574, 5.550, 5.527, 5.507, 5.496, 5.491],
                               [0.006, 0.007, 0.010, 0.014, 0.015, 0.015])),
    "td-copy-g2": dict(label="copy, uniform re-noise g=2", kind="ours", src=R7, style=dict(color=C[7], ls=":"),
                       process="copy process, uniform re-noise g=2 (round 3)",
                       data=s([98.8, 83.7, 76.2, 72.9, 71.8, 70.9], [5.536, 5.528, 5.511, 5.500, 5.496, 5.495],
                              [0.006, 0.007, 0.008, 0.010, 0.011, 0.011])),
    # --- best forward process + repeated review (sampler) ---
    "td-teacher-visible-rho050-redraft002": dict(label="ρ=0.5 + redraft η=0.02", kind="ours-sampler", src=R3,
                                                 style=dict(color=C[3], alpha=0.35),
                                                 data=s([89.2, 65.3, 50.4, 37.7], [5.564, 5.528, 5.488, 5.442],
                                                        [0.007, 0.013, 0.037, 0.176])),
    "td-teacher-visible-rho050-redraft005": dict(label="ρ=0.5 + redraft η=0.05", kind="ours-sampler", src=R3,
                                                 style=dict(color=C[3], alpha=0.6),
                                                 data=s([79.0, 52.9, 36.7, 26.0], [5.549, 5.502, 5.450, 5.385],
                                                        [0.009, 0.020, 0.114, 0.458])),
    # T <= 256: mean of 3 sampling seeds (R5); T = 512 / 1024: sampling seed 1 (R5)
    "td-teacher-visible-rho050-redraft01": dict(label="ρ=0.5 + redraft η=0.1", kind="ours-sampler", src=R5,
                                                style=dict(color=C[3]),
                                                data=s([67.2, 41.5, 27.6, 19.7, 14.8, 11.5],
                                                       [5.531, 5.473, 5.408, 5.335, 5.258, 5.166],
                                                       [0.011, 0.053, 0.328, 0.608, 0.697, 0.577])),
    # the setting reported in the paper; training seed 0, mean of 3 sampling seeds (R6)
    "td-teacher-visible-rho050-redraft02": dict(label="ρ=0.5 + redraft η=0.2", kind="ours-sampler", src=R6,
                                                style=dict(color=C[6], lw=2.6),
                                                data=s([53.0, 31.4, 20.9, 15.2], [5.501, 5.433, 5.357, 5.270],
                                                       [0.017, 0.178, 0.466, 0.635])),
    "td-teacher-visible-rho050-redraft03": dict(label="ρ=0.5 + redraft η=0.3", kind="ours-sampler", src=R5,
                                                style=dict(color=C[5]),
                                                data=s([45.2, 26.5, 18.1, 13.3], [5.480, 5.403, 5.322, 5.231],
                                                       [0.034, 0.258, 0.531, 0.585])),
    "td-teacher-visible-rho-mixed-redraft01": dict(label="ρ~U + redraft η=0.1", kind="ours-sampler", src=R3,
                                                   style=dict(color=C[4]),
                                                   data=s([77.5, 65.4, 61.5, 56.8])),
    # --- controls under repeated review (round-1 arms at eta = 0.1; hidden rho = 0.5 at 0.1 and 0.2) ---
    "td-teacher-visible-redraft01": dict(label="ρ=0.25 + redraft η=0.1", kind="ours-control", src=R5,
                                         style=dict(color=C[0], ls="--"),
                                         data=s([84.6, 55.3, 39.5, 29.9], [5.589, 5.534, 5.477, 5.423],
                                                [0.008, 0.027, 0.121, 0.335])),
    "td-teacher-hidden-redraft01": dict(label="hidden ρ=0.25 + redraft η=0.1", kind="ours-control", src=R5,
                                        style=dict(color=C[1], ls="--"),
                                        data=s([100.8, 63.3, 45.0, 34.1], [5.594, 5.540, 5.489, 5.435],
                                               [0.007, 0.017, 0.072, 0.258])),
    "td-uniform-visible-redraft01": dict(label="uniform ρ=0.25 + redraft η=0.1", kind="ours-control", src=R5,
                                         style=dict(color=C[2], ls="--"),
                                         data=s([153.3, 117.6, 97.4, 84.9], [5.617, 5.592, 5.565, 5.538],
                                                [0.005, 0.006, 0.007, 0.007])),
    "td-teacher-hidden-rho050-redraft01": dict(label="hidden ρ=0.5 + redraft η=0.1", kind="ours-control", src=R6,
                                               style=dict(color=C[1], ls="-."),
                                               data=s([91.4, 51.8, 32.7, 22.9], [5.533, 5.477, 5.417, 5.348],
                                                      [0.006, 0.022, 0.176, 0.439])),
    "td-teacher-hidden-rho050-redraft02": dict(label="hidden ρ=0.5 + redraft η=0.2", kind="ours-control", src=R6,
                                               style=dict(color=C[1], ls="-"),
                                               data=s([65.6, 36.6, 24.1, 17.7], [5.501, 5.437, 5.367, 5.288],
                                                      [0.009, 0.114, 0.387, 0.534])),
    # --- training seeds 1 and 2 of rho = 0.5 visible, eta = 0.2, sampling seed 1 (R6); tables only ---
    "td-teacher-visible-rho050-tseed1-redraft02": dict(label="ρ=0.5 + η=0.2, training seed 1", kind="ours-seed",
                                                       src=R6, style=dict(color=C[6]),
                                                       data=s([53.4, 31.5, 20.9, 15.3], [5.503, 5.436, 5.360, 5.277],
                                                              [0.022, 0.185, 0.559, 0.599])),
    "td-teacher-visible-rho050-tseed2-redraft02": dict(label="ρ=0.5 + η=0.2, training seed 2", kind="ours-seed",
                                                       src=R6, style=dict(color=C[6]),
                                                       data=s([53.1, 31.3, 21.1, 15.3], [5.499, 5.433, 5.357, 5.271],
                                                              [0.017, 0.172, 0.495, 0.668])),
    # --- copy process (round 3) with repeated review, eta = 0.2, sampling seed 1 (R6); gen-PPL only ---
    "td-copy-g05-redraft02": dict(label="copy g=0.5 + redraft η=0.2", kind="ours-seed", src=R6,
                                  style=dict(color=C[7]), data=s([110.5, 84.0, 72.6, 67.4])),
    "td-copy-g2-redraft02": dict(label="copy g=2 + redraft η=0.2", kind="ours-seed", src=R6,
                                 style=dict(color=C[7]), data=s([95.0, 79.5, 73.1, 68.8])),
    # --- ReMDM (max-cap) on the released MDLM at higher strengths (R5) ---
    "remdm-eta01": dict(label="ReMDM η=0.1", kind="baseline-sweep", src=R5, style=dict(color=GRAY, ls="-."),
                        data=s([100.9, 60.8, 39.8, 25.8], [5.563, 5.467, 5.354, 5.200], [0.007, 0.015, 0.040, 0.133])),
    "remdm-eta02": dict(label="ReMDM η=0.2", kind="baseline-sweep", src=R5, style=dict(color=GRAY, ls=(0, (1, 1))),
                        data=s([140.6, 83.6, 48.9, 23.3], [5.557, 5.433, 5.217, 4.710], [0.005, 0.008, 0.013, 0.021])),
    "remdm-eta03": dict(label="ReMDM η=0.3", kind="baseline-sweep", src=R5,
                        style=dict(color=GRAY, ls=(0, (3, 1, 1, 1))),
                        data=s([229.5, 141.6, 58.9, 9.1], [5.588, 5.407, 4.754, 2.998], [0.005, 0.006, 0.007, 0.009])),
}

# Validation likelihood (bound) per forward process, nats/token -> PPL upper bound.
VAL_PPL = [  # (label, PPL<=, src)
    ("MDLM control", 23.04, R1), ("uniform, visible, ρ=0.25", 29.47, R1),
    ("teacher, visible, ρ=0.25", 39.10, R1), ("teacher, hidden, ρ=0.25", 41.35, R1),
    ("teacher, visible, ρ=0.5", 58.80, R2), ("teacher, visible, ρ~U[0,1)", 61.54, R2),
]

# text8, copy process from scratch (brainstorming/13; results/copy_sweep_2026-11-28/all.json).
TEXT8_NFE = [8, 16, 32, 64, 256]
TEXT8 = {"MDLM": [4.07, 3.62, 3.33, 3.21, 3.07], "g=0": [4.33, 3.81, 3.45, 3.23, 3.05],
         "g=0.25": [3.73, 3.34, 3.12, 3.01, 2.91], "g=0.5": [3.61, 3.25, 3.07, 2.98, 2.89],
         "g=1": [3.69, 3.40, 3.23, 3.18, 3.12], "g=2": [3.90, 3.45, 3.30, 3.22, 3.17],
         "g=4": [4.43, 3.73, 3.53, 3.47, 3.41]}
TEXT8_BOUND = {"MDLM": 2.022, "g=0": 1.996, "g=0.25": 2.010, "g=0.5": 2.041, "g=1": 2.143, "g=2": 2.164, "g=4": 2.238}

# LM1B from scratch (brainstorming/09): gen-PPL, 3 seeds x 1,024 samples, mean, length-conditioned.
LM1B_NFE = [8, 16, 32, 128]
LM1B = {"MDLM (third-party ckpt)": [495, 333, 261, 225], "uniform kernel": [595, 379, 302, 257],
        "spiked kernel p=0.5": [466, 355, 309, 274]}


def load_raw(results_dir: Path | None) -> None:
    if results_dir is None or not results_dir.is_dir():
        return
    for name, e in REGISTRY.items():
        d = results_dir / name
        files = sorted(d.glob("T*_seed*.json")) if d.is_dir() else []
        if not files:
            continue
        by_T: dict[int, list] = {}
        for f in files:
            r = json.loads(f.read_text())
            by_T.setdefault(int(r["T"]), []).append(r)
        data = {}
        for T, rs in by_T.items():
            row = {}
            for k in ("gen_ppl", "entropy", "mauve"):
                v = [r[k] for r in rs if r.get(k) is not None]
                row[k] = float(np.mean(v)) if v else None
            row["seeds"] = len(rs)
            data[T] = row
        e["data"], e["src"], e["pending"] = data, f"raw: {d}", False


def shown(kinds):
    return [(n, e) for n, e in REGISTRY.items() if e["kind"] in kinds and not e.get("pending") and e.get("data")]


def line(ax, e, key):
    pts = [(T, v[key]) for T, v in sorted(e["data"].items()) if v.get(key) is not None]
    if not pts:
        return
    x, y = zip(*pts)
    st = dict(lw=2, marker="o", ms=4)
    st.update(e["style"])
    ax.plot(x, y, label=e["label"], **st)


def setup(ax, ylabel, logy=False):
    ax.set_xscale("log", base=2)
    ax.set_xticks(TS, [str(t) for t in TS])
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("sampling steps T")
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#e6e6e6", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def figures(out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#888", "legend.frameon": False})
    made = []

    def save(fig, name):
        fig.tight_layout(rect=(0, 0.13 if fig.legends else 0, 1, 1))
        fig.savefig(out / name, dpi=180, bbox_inches="tight")
        plt.close(fig)
        made.append(name)

    # 1. forward processes vs MDLM: gen-PPL and MAUVE over T
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, key, lab, lg in ((axs[0], "gen_ppl", "gen-PPL (GPT-2 L, lower better)", True),
                             (axs[1], "mauve", "MAUVE (higher better)", True)):
        for _, e in shown({"baseline", "ours"}):
            line(ax, e, key)
        setup(ax, lab, lg)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("OpenWebText: draft-state forward processes vs MDLM (default sampler, one review per draft)")
    save(fig, "owt_forward_processes.png")

    # 2. best process + repeated review: strength sweeps of redraft and ReMDM against the baselines
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
    keep = ["mdlm", "proseco", "remdm", "remdm-eta01", "remdm-eta02", "remdm-eta03", "td-teacher-visible-rho050",
            "td-teacher-visible-rho050-redraft002", "td-teacher-visible-rho050-redraft005",
            "td-teacher-visible-rho050-redraft01", "td-teacher-visible-rho050-redraft02",
            "td-teacher-visible-rho050-redraft03"]
    for ax, key, lab in ((axs[0], "gen_ppl", "gen-PPL (lower better)"), (axs[1], "mauve", "MAUVE (higher better)"),
                         (axs[2], "entropy", "unigram entropy (data 5.44)")):
        for n in keep:
            e = dict(REGISTRY[n])
            if n == "td-teacher-visible-rho050":  # same color as the eta = 0.1 curve; dashed = no redraft
                e["style"] = dict(e["style"], ls="--")
                e["label"] = "ρ=0.5, no redraft"
            line(ax, e, key)
        setup(ax, lab, key != "entropy")
    axs[2].axhline(5.441, color=GRAY, lw=1, ls=":")
    axs[2].set_ylim(4.9, 5.7)
    axs[2].annotate("ReMDM η=0.2 / 0.3 fall to\n4.71 / 3.00 at T=256", (0.98, 0.03), xycoords="axes fraction",
                    fontsize=8, color="#555", ha="right")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Repeated review (redraft) on teacher, visible, ρ=0.5 and ReMDM on released MDLM, by strength η")
    save(fig, "owt_best_with_redraft.png")

    # 3. quality-diversity: gen-PPL vs entropy (main-text figure, one column wide)
    qd = [("mdlm", None), ("remdm", None), ("remdm-eta01", None), ("remdm-eta02", None), ("remdm-eta03", None),
          ("proseco", dict(color="#9a9a9a", ls="--")), ("td-teacher-visible-rho050", dict(ls="--", alpha=0.8, label="ρ=0.5, no redraft")),
          ("td-teacher-visible-rho050-redraft01", None), ("td-teacher-visible-rho050-redraft02", None),
          ("td-teacher-visible-rho050-redraft03", None), ("td-teacher-hidden-rho050-redraft02", dict(color=C[7], ls="--"))]
    with plt.rc_context({"font.size": 7.5}):
        fig, ax = plt.subplots(figsize=(3.4, 3.1))
        for n, over in qd:
            e = REGISTRY[n]
            pts = [(v["entropy"], v["gen_ppl"]) for T, v in sorted(e["data"].items()) if v.get("entropy")]
            if len(pts) < 2:
                continue
            x, y = zip(*pts)
            st = dict(lw=1.3, marker="o", ms=2.5)
            st.update(e["style"])
            st.update(over or {})
            label = st.pop("label", e["label"])
            st["lw"] = min(st.get("lw", 1.3), 1.8)
            ax.plot(x, y, label=label, **st)
        ax.axvline(5.441, color=GRAY, lw=0.8, ls=":")
        ax.set_xlim(5.15, 5.66)
        ax.set_ylim(9, 240)
        ax.set_yscale("log")
        ax.set_yticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
        ax.set_xlabel("unigram entropy (data 5.44, dotted)")
        ax.set_ylabel("gen-PPL (GPT-2 Large)")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.annotate("ReMDM η=0.2/0.3 leave\nthe frame at T=256\n(entropy 4.71 / 3.00)", (0.98, 0.03),
                    xycoords="axes fraction", fontsize=6.5, color="#555", ha="right")
        ax.legend(fontsize=6.3, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2, handlelength=2.4,
                  columnspacing=0.8)
        fig.savefig(out / "owt_quality_diversity.png", dpi=220, bbox_inches="tight")
        plt.close(fig)
        made.append("owt_quality_diversity.png")

    # 4. validation bound per forward process
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    labs, vals = [v[0] for v in VAL_PPL], [v[1] for v in VAL_PPL]
    colors = [INK, C[2], C[0], C[1], C[3], C[4]]  # same entity colors as the line figures
    ax.barh(labs[::-1], vals[::-1], color=colors[::-1], height=0.6)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.6, i, f"{v:.1f}", va="center", fontsize=9)
    ax.set_xlabel("validation PPL upper bound (OWT, 20k ft steps)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    save(fig, "owt_val_ppl.png")

    # 5. text8 copy process sweep
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    col = {"MDLM": INK, "g=0": C[0], "g=0.25": C[1], "g=0.5": C[2], "g=1": C[3], "g=2": C[4], "g=4": C[6]}
    for k, v in TEXT8.items():
        axs[0].plot(TEXT8_NFE, v, marker="o", ms=4, lw=2, color=col[k], label=k,
                    ls="-" if k != "MDLM" else "--")
    axs[0].set_xscale("log", base=2)
    axs[0].set_xticks(TEXT8_NFE, [str(t) for t in TEXT8_NFE])
    axs[0].set_xlabel("NFE")
    axs[0].set_ylabel("AR-judge bits/char of samples (lower better)")
    axs[0].legend(fontsize=8)
    axs[0].grid(True, color="#e6e6e6")
    ks = list(TEXT8_BOUND)
    axs[1].bar(ks, [TEXT8_BOUND[k] for k in ks], color=[col[k] for k in ks], width=0.6)
    axs[1].set_ylim(1.9, 2.3)
    axs[1].set_ylabel("test bound, bits/char (lower better)")
    for a in axs:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle("text8 from scratch: copy process, re-noise rate g (one seed, 10k steps)")
    save(fig, "text8_copy_sweep.png")

    # 6. LM1B from scratch
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for (k, v), c in zip(LM1B.items(), [INK, C[2], C[5]]):
        ax.plot(LM1B_NFE, v, marker="o", ms=4, lw=2, color=c, label=k, ls="--" if "MDLM" in k else "-")
    ax.set_xscale("log", base=2)
    ax.set_xticks(LM1B_NFE, [str(t) for t in LM1B_NFE])
    ax.set_xlabel("NFE")
    ax.set_ylabel("gen-PPL (GPT-2 L)")
    ax.legend(fontsize=8)
    ax.grid(True, color="#e6e6e6")
    ax.set_title("LM1B from scratch, 1M steps (MDLM ckpt confounded)")
    save(fig, "lm1b_kernels.png")
    return made


# --------------------------------------------------------------------------
# DNA / codons (branch bio-modalities): seed means transcribed from scripts/bio_summary.py
# (results/bio, gitignored; runs of 2026-12-01). Only the plotted series and keys are kept.
# --------------------------------------------------------------------------
BIO = {'dna': {'models': {'mdlm_control': {'cells': {'16|0.1': {'judge_bits_all': 1.9102,
                                                          'kmer_js_6': 0.0093,
                                                          'gc_w1': 0.0088,
                                                          'kmer_entropy_6': 11.6375,
                                                          'judge_bits_all_sd': 0.0024,
                                                          'kmer_js_6_sd': 0.0002,
                                                          'gc_w1_sd': 0.0012,
                                                          'kmer_entropy_6_sd': 0.0063},
                                               '32|0.1': {'judge_bits_all': 1.8935,
                                                          'kmer_js_6': 0.0082,
                                                          'gc_w1': 0.0098,
                                                          'kmer_entropy_6': 11.6058,
                                                          'judge_bits_all_sd': 0.0016,
                                                          'kmer_js_6_sd': 0.0003,
                                                          'gc_w1_sd': 0.0003,
                                                          'kmer_entropy_6_sd': 0.0024},
                                               '64|0.1': {'judge_bits_all': 1.8736,
                                                          'kmer_js_6': 0.0076,
                                                          'gc_w1': 0.0143,
                                                          'kmer_entropy_6': 11.582,
                                                          'judge_bits_all_sd': 0.0029,
                                                          'kmer_js_6_sd': 0.0006,
                                                          'gc_w1_sd': 0.0035,
                                                          'kmer_entropy_6_sd': 0.0088},
                                               '128|0.1': {'judge_bits_all': 1.8678,
                                                           'kmer_js_6': 0.007,
                                                           'gc_w1': 0.0128,
                                                           'kmer_entropy_6': 11.5911,
                                                           'judge_bits_all_sd': 0.0038,
                                                           'kmer_js_6_sd': 0.0003,
                                                           'gc_w1_sd': 0.0004,
                                                           'kmer_entropy_6_sd': 0.005},
                                               '256|0.1': {'judge_bits_all': 1.8614,
                                                           'kmer_js_6': 0.0067,
                                                           'gc_w1': 0.0115,
                                                           'kmer_entropy_6': 11.5979,
                                                           'judge_bits_all_sd': 0.0021,
                                                           'kmer_js_6_sd': 0.0001,
                                                           'gc_w1_sd': 0.0017,
                                                           'kmer_entropy_6_sd': 0.0044},
                                               '16|0.0': {'judge_bits_all': 1.909,
                                                          'kmer_js_6': 0.0088,
                                                          'gc_w1': 0.0143,
                                                          'kmer_entropy_6': 11.626,
                                                          'judge_bits_all_sd': 0.0006,
                                                          'kmer_js_6_sd': 0.0002,
                                                          'gc_w1_sd': 0.0022,
                                                          'kmer_entropy_6_sd': 0.0045},
                                               '32|0.0': {'judge_bits_all': 1.8848,
                                                          'kmer_js_6': 0.0072,
                                                          'gc_w1': 0.0078,
                                                          'kmer_entropy_6': 11.5952,
                                                          'judge_bits_all_sd': 0.0014,
                                                          'kmer_js_6_sd': 0.0001,
                                                          'gc_w1_sd': 0.0015,
                                                          'kmer_entropy_6_sd': 0.002},
                                               '64|0.0': {'judge_bits_all': 1.8645,
                                                          'kmer_js_6': 0.0058,
                                                          'gc_w1': 0.007,
                                                          'kmer_entropy_6': 11.5792,
                                                          'judge_bits_all_sd': 0.0069,
                                                          'kmer_js_6_sd': 0.0004,
                                                          'gc_w1_sd': 0.0028,
                                                          'kmer_entropy_6_sd': 0.007},
                                               '128|0.0': {'judge_bits_all': 1.8469,
                                                           'kmer_js_6': 0.0051,
                                                           'gc_w1': 0.0071,
                                                           'kmer_entropy_6': 11.5672,
                                                           'judge_bits_all_sd': 0.0037,
                                                           'kmer_js_6_sd': 0.0002,
                                                           'gc_w1_sd': 0.0018,
                                                           'kmer_entropy_6_sd': 0.0048},
                                               '256|0.0': {'judge_bits_all': 1.8303,
                                                           'kmer_js_6': 0.0043,
                                                           'gc_w1': 0.0071,
                                                           'kmer_entropy_6': 11.5639,
                                                           'judge_bits_all_sd': 0.0037,
                                                           'kmer_js_6_sd': 0.0003,
                                                           'gc_w1_sd': 0.0025,
                                                           'kmer_entropy_6_sd': 0.0075}},
                                     'reference': {'judge_bits_all': 1.6444, 'kmer_entropy_6': 11.5595},
                                     'data_baseline': {'judge_bits_all': 1.6449,
                                                       'kmer_js_6': 0.0025,
                                                       'gc_w1': 0.0089,
                                                       'kmer_entropy_6': 11.5402}},
                    'mdlm_stage1': {'cells': {'16|0.0': {'judge_bits_all': 1.9053,
                                                         'kmer_js_6': 0.0085,
                                                         'gc_w1': 0.0155,
                                                         'kmer_entropy_6': 11.6437,
                                                         'judge_bits_all_sd': 0.0017,
                                                         'kmer_js_6_sd': 0.0004,
                                                         'gc_w1_sd': 0.0018,
                                                         'kmer_entropy_6_sd': 0.0017},
                                              '32|0.0': {'judge_bits_all': 1.8745,
                                                         'kmer_js_6': 0.0062,
                                                         'gc_w1': 0.0073,
                                                         'kmer_entropy_6': 11.6084,
                                                         'judge_bits_all_sd': 0.0038,
                                                         'kmer_js_6_sd': 0.0002,
                                                         'gc_w1_sd': 0.0015,
                                                         'kmer_entropy_6_sd': 0.0046},
                                              '64|0.0': {'judge_bits_all': 1.8491,
                                                         'kmer_js_6': 0.0047,
                                                         'gc_w1': 0.0045,
                                                         'kmer_entropy_6': 11.5869,
                                                         'judge_bits_all_sd': 0.0041,
                                                         'kmer_js_6_sd': 0.0002,
                                                         'gc_w1_sd': 0.0003,
                                                         'kmer_entropy_6_sd': 0.0038},
                                              '128|0.0': {'judge_bits_all': 1.8313,
                                                          'kmer_js_6': 0.0041,
                                                          'gc_w1': 0.0041,
                                                          'kmer_entropy_6': 11.584,
                                                          'judge_bits_all_sd': 0.0032,
                                                          'kmer_js_6_sd': 0.0002,
                                                          'gc_w1_sd': 0.0009,
                                                          'kmer_entropy_6_sd': 0.0024},
                                              '256|0.0': {'judge_bits_all': 1.8075,
                                                          'kmer_js_6': 0.0033,
                                                          'gc_w1': 0.0043,
                                                          'kmer_entropy_6': 11.5727,
                                                          'judge_bits_all_sd': 0.0029,
                                                          'kmer_js_6_sd': 0.0001,
                                                          'gc_w1_sd': 0.0004,
                                                          'kmer_entropy_6_sd': 0.0075}}},
                    'teacher_hidden_rho050': {'cells': {'16|0.1': {'judge_bits_all': 1.9049,
                                                                   'kmer_js_6': 0.0087,
                                                                   'gc_w1': 0.0094,
                                                                   'kmer_entropy_6': 11.6485,
                                                                   'judge_bits_all_sd': 0.0039,
                                                                   'kmer_js_6_sd': 0.0003,
                                                                   'gc_w1_sd': 0.0014,
                                                                   'kmer_entropy_6_sd': 0.003},
                                                        '32|0.1': {'judge_bits_all': 1.8635,
                                                                   'kmer_js_6': 0.006,
                                                                   'gc_w1': 0.0069,
                                                                   'kmer_entropy_6': 11.5917,
                                                                   'judge_bits_all_sd': 0.0063,
                                                                   'kmer_js_6_sd': 0.0001,
                                                                   'gc_w1_sd': 0.0015,
                                                                   'kmer_entropy_6_sd': 0.0105},
                                                        '64|0.1': {'judge_bits_all': 1.8068,
                                                                   'kmer_js_6': 0.0061,
                                                                   'gc_w1': 0.0247,
                                                                   'kmer_entropy_6': 11.5033,
                                                                   'judge_bits_all_sd': 0.0046,
                                                                   'kmer_js_6_sd': 0.001,
                                                                   'gc_w1_sd': 0.0036,
                                                                   'kmer_entropy_6_sd': 0.0184},
                                                        '128|0.1': {'judge_bits_all': 1.7166,
                                                                    'kmer_js_6': 0.0122,
                                                                    'gc_w1': 0.0483,
                                                                    'kmer_entropy_6': 11.4043,
                                                                    'judge_bits_all_sd': 0.0024,
                                                                    'kmer_js_6_sd': 0.0011,
                                                                    'gc_w1_sd': 0.0024,
                                                                    'kmer_entropy_6_sd': 0.0121},
                                                        '256|0.1': {'judge_bits_all': 1.5722,
                                                                    'kmer_js_6': 0.044,
                                                                    'gc_w1': 0.0868,
                                                                    'kmer_entropy_6': 11.0993,
                                                                    'judge_bits_all_sd': 0.0047,
                                                                    'kmer_js_6_sd': 0.002,
                                                                    'gc_w1_sd': 0.0023,
                                                                    'kmer_entropy_6_sd': 0.0171}}},
                    'teacher_visible_rho050': {'cells': {'16|0.1': {'judge_bits_all': 1.8889,
                                                                    'kmer_js_6': 0.0074,
                                                                    'gc_w1': 0.0085,
                                                                    'kmer_entropy_6': 11.6014,
                                                                    'judge_bits_all_sd': 0.0026,
                                                                    'kmer_js_6_sd': 0.0002,
                                                                    'gc_w1_sd': 0.0004,
                                                                    'kmer_entropy_6_sd': 0.0064},
                                                         '32|0.1': {'judge_bits_all': 1.8503,
                                                                    'kmer_js_6': 0.0058,
                                                                    'gc_w1': 0.0089,
                                                                    'kmer_entropy_6': 11.5578,
                                                                    'judge_bits_all_sd': 0.002,
                                                                    'kmer_js_6_sd': 0.0003,
                                                                    'gc_w1_sd': 0.0027,
                                                                    'kmer_entropy_6_sd': 0.0133},
                                                         '64|0.1': {'judge_bits_all': 1.8074,
                                                                    'kmer_js_6': 0.0065,
                                                                    'gc_w1': 0.0233,
                                                                    'kmer_entropy_6': 11.4894,
                                                                    'judge_bits_all_sd': 0.0045,
                                                                    'kmer_js_6_sd': 0.0006,
                                                                    'gc_w1_sd': 0.0029,
                                                                    'kmer_entropy_6_sd': 0.0095},
                                                         '128|0.1': {'judge_bits_all': 1.7458,
                                                                     'kmer_js_6': 0.0108,
                                                                     'gc_w1': 0.0448,
                                                                     'kmer_entropy_6': 11.4197,
                                                                     'judge_bits_all_sd': 0.0096,
                                                                     'kmer_js_6_sd': 0.0003,
                                                                     'gc_w1_sd': 0.0009,
                                                                     'kmer_entropy_6_sd': 0.0069},
                                                         '256|0.1': {'judge_bits_all': 1.6444,
                                                                     'kmer_js_6': 0.0354,
                                                                     'gc_w1': 0.0875,
                                                                     'kmer_entropy_6': 11.2107,
                                                                     'judge_bits_all_sd': 0.0042,
                                                                     'kmer_js_6_sd': 0.002,
                                                                     'gc_w1_sd': 0.0031,
                                                                     'kmer_entropy_6_sd': 0.0149},
                                                         '16|0.0': {'judge_bits_all': 1.8997,
                                                                    'kmer_js_6': 0.0079,
                                                                    'gc_w1': 0.0135,
                                                                    'kmer_entropy_6': 11.6219,
                                                                    'judge_bits_all_sd': 0.0011,
                                                                    'kmer_js_6_sd': 0.0001,
                                                                    'gc_w1_sd': 0.0012,
                                                                    'kmer_entropy_6_sd': 0.0048},
                                                         '32|0.0': {'judge_bits_all': 1.8756,
                                                                    'kmer_js_6': 0.0064,
                                                                    'gc_w1': 0.0088,
                                                                    'kmer_entropy_6': 11.5953,
                                                                    'judge_bits_all_sd': 0.0066,
                                                                    'kmer_js_6_sd': 0.0002,
                                                                    'gc_w1_sd': 0.002,
                                                                    'kmer_entropy_6_sd': 0.0073},
                                                         '64|0.0': {'judge_bits_all': 1.8481,
                                                                    'kmer_js_6': 0.005,
                                                                    'gc_w1': 0.0055,
                                                                    'kmer_entropy_6': 11.5793,
                                                                    'judge_bits_all_sd': 0.004,
                                                                    'kmer_js_6_sd': 0.0003,
                                                                    'gc_w1_sd': 0.0011,
                                                                    'kmer_entropy_6_sd': 0.0072},
                                                         '128|0.0': {'judge_bits_all': 1.8357,
                                                                     'kmer_js_6': 0.0045,
                                                                     'gc_w1': 0.0072,
                                                                     'kmer_entropy_6': 11.5689,
                                                                     'judge_bits_all_sd': 0.0022,
                                                                     'kmer_js_6_sd': 0.0001,
                                                                     'gc_w1_sd': 0.0017,
                                                                     'kmer_entropy_6_sd': 0.0042},
                                                         '256|0.0': {'judge_bits_all': 1.8255,
                                                                     'kmer_js_6': 0.004,
                                                                     'gc_w1': 0.0055,
                                                                     'kmer_entropy_6': 11.5739,
                                                                     'judge_bits_all_sd': 0.0073,
                                                                     'kmer_js_6_sd': 0.0003,
                                                                     'gc_w1_sd': 0.0025,
                                                                     'kmer_entropy_6_sd': 0.009}}}}},
 'codon': {'models': {'mdlm_control': {'cells': {'16|0.1': {'judge_bits_content': 4.4392,
                                                            'well_formed': 0.0078,
                                                            'length_mean': 18.8066,
                                                            'pairwise_identity': 0.037,
                                                            'judge_bits_content_sd': 0.1613,
                                                            'well_formed_sd': 0.0028,
                                                            'length_mean_sd': 0.406,
                                                            'pairwise_identity_sd': 0.001},
                                                 '32|0.1': {'judge_bits_content': 4.6516,
                                                            'well_formed': 0.5033,
                                                            'length_mean': 37.9753,
                                                            'pairwise_identity': 0.0463,
                                                            'judge_bits_content_sd': 0.0306,
                                                            'well_formed_sd': 0.0223,
                                                            'length_mean_sd': 2.5158,
                                                            'pairwise_identity_sd': 0.0025},
                                                 '64|0.1': {'judge_bits_content': 4.9728,
                                                            'well_formed': 0.877,
                                                            'length_mean': 79.5397,
                                                            'pairwise_identity': 0.0333,
                                                            'judge_bits_content_sd': 0.0556,
                                                            'well_formed_sd': 0.0115,
                                                            'length_mean_sd': 2.9508,
                                                            'pairwise_identity_sd': 0.0027},
                                                 '128|0.1': {'judge_bits_content': 5.1264,
                                                             'well_formed': 0.9147,
                                                             'length_mean': 151.1875,
                                                             'pairwise_identity': 0.0258,
                                                             'judge_bits_content_sd': 0.0072,
                                                             'well_formed_sd': 0.004,
                                                             'length_mean_sd': 6.3527,
                                                             'pairwise_identity_sd': 0.0018},
                                                 '256|0.1': {'judge_bits_content': 5.2306,
                                                             'well_formed': 0.929,
                                                             'length_mean': 239.1686,
                                                             'pairwise_identity': 0.0182,
                                                             'judge_bits_content_sd': 0.014,
                                                             'well_formed_sd': 0.006,
                                                             'length_mean_sd': 9.3309,
                                                             'pairwise_identity_sd': 0.0012},
                                                 '16|0.0': {'judge_bits_content': 4.4557,
                                                            'well_formed': 0.0,
                                                            'length_mean': 17.2051,
                                                            'pairwise_identity': 0.0172,
                                                            'judge_bits_content_sd': 0.1177,
                                                            'well_formed_sd': 0.0,
                                                            'length_mean_sd': 1.432,
                                                            'pairwise_identity_sd': 0.0005},
                                                 '32|0.0': {'judge_bits_content': 4.5747,
                                                            'well_formed': 0.0,
                                                            'length_mean': 37.2604,
                                                            'pairwise_identity': 0.0236,
                                                            'judge_bits_content_sd': 0.0379,
                                                            'well_formed_sd': 0.0,
                                                            'length_mean_sd': 1.6681,
                                                            'pairwise_identity_sd': 0.0004},
                                                 '64|0.0': {'judge_bits_content': 4.9679,
                                                            'well_formed': 0.0117,
                                                            'length_mean': 74.9303,
                                                            'pairwise_identity': 0.0246,
                                                            'judge_bits_content_sd': 0.0567,
                                                            'well_formed_sd': 0.0028,
                                                            'length_mean_sd': 1.8321,
                                                            'pairwise_identity_sd': 0.0},
                                                 '128|0.0': {'judge_bits_content': 5.0515,
                                                             'well_formed': 0.1152,
                                                             'length_mean': 137.0879,
                                                             'pairwise_identity': 0.0204,
                                                             'judge_bits_content_sd': 0.0362,
                                                             'well_formed_sd': 0.0042,
                                                             'length_mean_sd': 5.9795,
                                                             'pairwise_identity_sd': 0.0006},
                                                 '256|0.0': {'judge_bits_content': 5.2144,
                                                             'well_formed': 0.3796,
                                                             'length_mean': 222.4785,
                                                             'pairwise_identity': 0.0179,
                                                             'judge_bits_content_sd': 0.0225,
                                                             'well_formed_sd': 0.0267,
                                                             'length_mean_sd': 5.4503,
                                                             'pairwise_identity_sd': 0.0006}},
                                       'reference': {'judge_bits_content': 5.2977,
                                                     'well_formed': 0.8687,
                                                     'length_mean': 513.7631},
                                       'data_baseline': {'judge_bits_content': 5.3164,
                                                         'well_formed': 0.8809,
                                                         'length_mean': 511.5898,
                                                         'pairwise_identity': 0.0149}},
                      'mdlm_stage1': {'cells': {'16|0.0': {'judge_bits_content': 4.6384,
                                                           'well_formed': 0.0,
                                                           'length_mean': 17.9805,
                                                           'pairwise_identity': 0.0166,
                                                           'judge_bits_content_sd': 0.0246,
                                                           'well_formed_sd': 0.0,
                                                           'length_mean_sd': 1.5209,
                                                           'pairwise_identity_sd': 0.0001},
                                                '32|0.0': {'judge_bits_content': 4.5607,
                                                           'well_formed': 0.0,
                                                           'length_mean': 38.9714,
                                                           'pairwise_identity': 0.0214,
                                                           'judge_bits_content_sd': 0.0072,
                                                           'well_formed_sd': 0.0,
                                                           'length_mean_sd': 1.7805,
                                                           'pairwise_identity_sd': 0.0014},
                                                '64|0.0': {'judge_bits_content': 4.9451,
                                                           'well_formed': 0.0091,
                                                           'length_mean': 78.3197,
                                                           'pairwise_identity': 0.0238,
                                                           'judge_bits_content_sd': 0.0223,
                                                           'well_formed_sd': 0.0009,
                                                           'length_mean_sd': 1.1962,
                                                           'pairwise_identity_sd': 0.0001},
                                                '128|0.0': {'judge_bits_content': 4.9952,
                                                            'well_formed': 0.0964,
                                                            'length_mean': 141.4798,
                                                            'pairwise_identity': 0.0195,
                                                            'judge_bits_content_sd': 0.0572,
                                                            'well_formed_sd': 0.0024,
                                                            'length_mean_sd': 7.2052,
                                                            'pairwise_identity_sd': 0.0004},
                                                '256|0.0': {'judge_bits_content': 5.2271,
                                                            'well_formed': 0.3581,
                                                            'length_mean': 232.8418,
                                                            'pairwise_identity': 0.0178,
                                                            'judge_bits_content_sd': 0.0399,
                                                            'well_formed_sd': 0.0202,
                                                            'length_mean_sd': 5.3522,
                                                            'pairwise_identity_sd': 0.0006}}},
                      'teacher_hidden_rho050': {'cells': {'16|0.1': {'judge_bits_content': 3.5307,
                                                                     'well_formed': 0.2793,
                                                                     'length_mean': 13.8477,
                                                                     'pairwise_identity': 0.103,
                                                                     'judge_bits_content_sd': 0.1247,
                                                                     'well_formed_sd': 0.0226,
                                                                     'length_mean_sd': 0.9432,
                                                                     'pairwise_identity_sd': 0.0066},
                                                          '32|0.1': {'judge_bits_content': 3.917,
                                                                     'well_formed': 0.502,
                                                                     'length_mean': 29.5189,
                                                                     'pairwise_identity': 0.0697,
                                                                     'judge_bits_content_sd': 0.049,
                                                                     'well_formed_sd': 0.0166,
                                                                     'length_mean_sd': 1.3986,
                                                                     'pairwise_identity_sd': 0.0179},
                                                          '64|0.1': {'judge_bits_content': 4.3372,
                                                                     'well_formed': 0.6654,
                                                                     'length_mean': 53.8242,
                                                                     'pairwise_identity': 0.0486,
                                                                     'judge_bits_content_sd': 0.063,
                                                                     'well_formed_sd': 0.0136,
                                                                     'length_mean_sd': 4.2491,
                                                                     'pairwise_identity_sd': 0.0076},
                                                          '128|0.1': {'judge_bits_content': 4.691,
                                                                      'well_formed': 0.7747,
                                                                      'length_mean': 92.3965,
                                                                      'pairwise_identity': 0.0379,
                                                                      'judge_bits_content_sd': 0.2011,
                                                                      'well_formed_sd': 0.0122,
                                                                      'length_mean_sd': 1.7173,
                                                                      'pairwise_identity_sd': 0.0101},
                                                          '256|0.1': {'judge_bits_content': 4.8021,
                                                                      'well_formed': 0.821,
                                                                      'length_mean': 147.9707,
                                                                      'pairwise_identity': 0.025,
                                                                      'judge_bits_content_sd': 0.0294,
                                                                      'well_formed_sd': 0.004,
                                                                      'length_mean_sd': 7.0486,
                                                                      'pairwise_identity_sd': 0.0053}}},
                      'teacher_visible_rho050': {'cells': {'16|0.1': {'judge_bits_content': 4.0712,
                                                                      'well_formed': 0.39,
                                                                      'length_mean': 14.1497,
                                                                      'pairwise_identity': 0.1222,
                                                                      'judge_bits_content_sd': 0.2287,
                                                                      'well_formed_sd': 0.0145,
                                                                      'length_mean_sd': 0.2677,
                                                                      'pairwise_identity_sd': 0.0099},
                                                           '32|0.1': {'judge_bits_content': 4.1406,
                                                                      'well_formed': 0.571,
                                                                      'length_mean': 28.8457,
                                                                      'pairwise_identity': 0.0774,
                                                                      'judge_bits_content_sd': 0.1214,
                                                                      'well_formed_sd': 0.0223,
                                                                      'length_mean_sd': 0.4171,
                                                                      'pairwise_identity_sd': 0.0153},
                                                           '64|0.1': {'judge_bits_content': 4.4717,
                                                                      'well_formed': 0.7129,
                                                                      'length_mean': 53.1335,
                                                                      'pairwise_identity': 0.0501,
                                                                      'judge_bits_content_sd': 0.0838,
                                                                      'well_formed_sd': 0.0152,
                                                                      'length_mean_sd': 3.1464,
                                                                      'pairwise_identity_sd': 0.0037},
                                                           '128|0.1': {'judge_bits_content': 4.7374,
                                                                       'well_formed': 0.7773,
                                                                       'length_mean': 91.7116,
                                                                       'pairwise_identity': 0.0354,
                                                                       'judge_bits_content_sd': 0.0722,
                                                                       'well_formed_sd': 0.0219,
                                                                       'length_mean_sd': 3.4515,
                                                                       'pairwise_identity_sd': 0.0016},
                                                           '256|0.1': {'judge_bits_content': 4.5793,
                                                                       'well_formed': 0.7988,
                                                                       'length_mean': 150.1836,
                                                                       'pairwise_identity': 0.0271,
                                                                       'judge_bits_content_sd': 0.0978,
                                                                       'well_formed_sd': 0.0112,
                                                                       'length_mean_sd': 7.5343,
                                                                       'pairwise_identity_sd': 0.0057},
                                                           '16|0.0': {'judge_bits_content': 4.3041,
                                                                      'well_formed': 0.3743,
                                                                      'length_mean': 15.5234,
                                                                      'pairwise_identity': 0.1066,
                                                                      'judge_bits_content_sd': 0.2105,
                                                                      'well_formed_sd': 0.0144,
                                                                      'length_mean_sd': 0.6496,
                                                                      'pairwise_identity_sd': 0.0276},
                                                           '32|0.0': {'judge_bits_content': 4.6814,
                                                                      'well_formed': 0.5638,
                                                                      'length_mean': 31.737,
                                                                      'pairwise_identity': 0.0587,
                                                                      'judge_bits_content_sd': 0.068,
                                                                      'well_formed_sd': 0.0208,
                                                                      'length_mean_sd': 1.1298,
                                                                      'pairwise_identity_sd': 0.0098},
                                                           '64|0.0': {'judge_bits_content': 4.9262,
                                                                      'well_formed': 0.6842,
                                                                      'length_mean': 53.0697,
                                                                      'pairwise_identity': 0.0452,
                                                                      'judge_bits_content_sd': 0.0813,
                                                                      'well_formed_sd': 0.0161,
                                                                      'length_mean_sd': 2.5256,
                                                                      'pairwise_identity_sd': 0.0075},
                                                           '128|0.0': {'judge_bits_content': 5.1769,
                                                                       'well_formed': 0.7663,
                                                                       'length_mean': 94.5775,
                                                                       'pairwise_identity': 0.0309,
                                                                       'judge_bits_content_sd': 0.0376,
                                                                       'well_formed_sd': 0.022,
                                                                       'length_mean_sd': 1.1101,
                                                                       'pairwise_identity_sd': 0.0032},
                                                           '256|0.0': {'judge_bits_content': 5.2458,
                                                                       'well_formed': 0.8008,
                                                                       'length_mean': 161.3626,
                                                                       'pairwise_identity': 0.0242,
                                                                       'judge_bits_content_sd': 0.0399,
                                                                       'well_formed_sd': 0.0253,
                                                                       'length_mean_sd': 3.2182,
                                                                       'pairwise_identity_sd': 0.001}}}}}}
BIO_SRC = "dsd/docs/paper_results.md, section 5 (scripts/bio_summary.py over results/bio, 3 sampling seeds)"
BIO_TS = [16, 32, 64, 128, 256]
BIO_SERIES = (  # (model, eta, label, color, linestyle)
    ("teacher_visible_rho050", 0.1, "draft-state, redraft η=0.1", C[2], "-"),
    ("teacher_visible_rho050", 0.0, "draft-state, default sampler", C[2], "--"),
    ("teacher_hidden_rho050", 0.1, "hidden tag, redraft η=0.1", C[3], "-"),
    ("mdlm_control", 0.1, "MDLM control, ReMDM η=0.1", INK, "-"),
    ("mdlm_control", 0.0, "MDLM control, ancestral", INK, "--"),
    ("mdlm_stage1", 0.0, "MDLM stage 1, ancestral", C[0], ":"),
)
BIO_PANELS = {"dna": (("judge_bits_all", "AR-judge bits/bp of samples (data = dotted; below = collapse)"),
                      ("kmer_js_6", "6-mer spectrum JS vs held-out (lower better)"),
                      ("gc_w1", "GC-content W1 vs held-out (lower better)"),
                      ("kmer_entropy_6", "6-mer entropy, bits (diversity; data = dotted)")),
              "codon": (("judge_bits_content", "AR-judge bits per codon (data = dotted; below = over-concentrated)"),
                        ("well_formed", "well-formed genes (ATG…stop, EOS, PAD)"),
                        ("length_mean", "mean gene length, codons (data ≈ ref)"),
                        ("pairwise_identity", "pairwise identity between samples (data ≈ ref)"))}


def bio_figures(out: Path, bio: dict) -> list[str]:
    """Quality against sampling steps per modality, draft-state vs control, each next to diversity."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    made = []
    for mod, d in bio.items():
        panels = BIO_PANELS[mod]
        fig, axs = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.6))
        for ax, (key, lab) in zip(axs, panels):
            for model, eta, label, color, ls in BIO_SERIES:
                cells = (d["models"].get(model) or {}).get("cells", {})
                pts = [(T, cells[f"{T}|{eta}"][key], cells[f"{T}|{eta}"].get(f"{key}_sd", 0.0))
                       for T in BIO_TS if f"{T}|{eta}" in cells and cells[f"{T}|{eta}"].get(key) is not None]
                if pts:
                    x, y, e = zip(*pts)
                    ax.errorbar(x, y, yerr=e, label=label, color=color, ls=ls, lw=2, marker="o", ms=4, capsize=2)
            anym = next(iter(d["models"].values()), {})
            refv = (anym.get("reference") or {}).get(key)
            basev = (anym.get("data_baseline") or {}).get(key)
            ref_line = basev if basev is not None else refv
            if ref_line is not None:
                ax.axhline(ref_line, color=GRAY, lw=1, ls=":", label="held-out data")
            ax.set_xscale("log", base=2)
            ax.set_xticks(BIO_TS, [str(t) for t in BIO_TS])
            ax.set_xlabel("sampling steps T (= NFE − 1)")
            ax.set_ylabel(lab)
            ax.grid(True, color="#e6e6e6", lw=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.04))
        name = {"dna": "hg38 DNA (1024 bp)", "codon": "human CDS codons (1024 tokens)"}[mod]
        fig.suptitle(f"{name}: draft-state vs matched MDLM control (one training seed, mean ± sd over 3 sampling seeds)")
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(out / f"bio_{mod}_quality_vs_steps.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        made.append(f"bio_{mod}_quality_vs_steps.png")
    return made


def fmt(v, f):
    return "–" if v is None else f % v


def tables() -> str:
    out = ["# Consolidated tables (generated by `scripts/paper_figures.py`)\n"]
    for key, f, title in (("gen_ppl", "%.1f", "gen-PPL"), ("mauve", "%.3f", "MAUVE"), ("entropy", "%.3f", "entropy")):
        rows = shown({"baseline", "baseline-sweep", "ours", "ours-sampler", "ours-control", "ours-seed"})
        out.append(f"\n## OpenWebText {title}\n")
        out.append("| series | " + " | ".join(f"T={T}" for T in TS) + " |")
        out.append("|---|" + "---|" * len(TS))
        for n, e in rows:
            out.append(f"| {e['label']} | " + " | ".join(fmt(e["data"].get(T, {}).get(key), f) for T in TS) + " |")
    out.append("\n## Sources\n")
    for n, e in REGISTRY.items():
        out.append(f"- `{n}`: {e['src']}")
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=None, help="results/owt on the cluster")
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    p.add_argument("--bio-summary", type=Path, default=None,
                   help="JSON from scripts/bio_summary.py --json (replaces the transcribed BIO dict)")
    a = p.parse_args(argv)
    load_raw(a.results_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    made = figures(a.out)
    bio = json.loads(a.bio_summary.read_text()) if a.bio_summary else BIO
    if bio:
        made += bio_figures(a.out, bio)
    (a.out / "tables.md").write_text(tables())
    print("wrote", ", ".join(made), "and tables.md to", a.out)


if __name__ == "__main__":
    main()
