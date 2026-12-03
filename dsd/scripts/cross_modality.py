"""Cross-modality headline: draft-state vs MDLM on OpenWebText, DNA and codons.

    python scripts/cross_modality.py                          # from dsd/; uses docs/figures/bio_headline.json
    python scripts/cross_modality.py --bio-results results/bio  # recompute the bio cells from the raw JSONs

Two comparisons per modality and step budget T, both at equal network calls:

1. default vs default: draft-state (teacher, visible, rho = 0.5) with one review per draft against the
   matched MDLM control with the ancestral sampler;
2. best vs best: each method gets its best remasking strength eta in {0, 0.05, 0.1, 0.2} (draft-state:
   redraft; MDLM: ReMDM max-cap, best of the stage-1 and control checkpoints). "Best" is chosen on a
   *distributional* metric that collapse cannot improve: 6-mer spectrum JS for DNA, well-formed share
   for codons. The quality and diversity numbers at the chosen eta are reported beside it.

OpenWebText uses MAUVE, the distributional metric, on sampling seed 1 (the one seed every strength has):
draft-state best over redraft eta in {0.1, 0.2, 0.3} (teacher, visible, rho = 0.5); MDLM best over ReMDM
eta in {0.04 (published), 0.1, 0.2, 0.3} on the released checkpoint, which picks 0.04 at every T. Numbers
transcribed from brainstorming/11-progress-log.md on branch draft-lm1b, entries 2026-11-28 and
2026-11-28 (evening). The eta grids differ between modalities and eta is not the same amount of revision
for redraft (final -> draft, value kept) and ReMDM (unmasked -> mask, value lost).
Writes docs/figures/cross_modality.png and docs/figures/cross_modality.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BIO_TS = [16, 32, 64, 128, 256]
ETAS = [0.0, 0.05, 0.1, 0.2]
DRAFT, CONTROL, STAGE1 = "teacher_visible_rho050", "mdlm_control", "mdlm_stage1"
# modality: (selection key, higher is better?, extra keys to report)
SEL = {"dna": ("kmer_js_6", False, ("judge_bits_all", "kmer_entropy_6", "gc_w1")),
       "codon": ("well_formed", True, ("length_mean", "pairwise_identity", "codon_usage_js", "judge_bits_content"))}


def cell(S, mod, model, T, eta):
    return S[mod]["models"].get(model, {}).get("cells", {}).get(f"{T}|{eta}")


def headline(S: dict) -> dict:
    """Selected cells per modality / T for the four series."""
    out = {}
    for mod, (key, hi, extra) in SEL.items():
        if mod not in S:
            continue
        keep = (key, f"{key}_sd", *extra)
        rows = {}
        for T in BIO_TS:
            def pick(models):
                cands = [(m, e, cell(S, mod, m, T, e)) for m in models for e in ETAS]
                cands = [c for c in cands if c[2] and c[2].get(key) is not None]
                return max(cands, key=lambda c: c[2][key] if hi else -c[2][key])
            r = {}
            for name, (m, e, c) in {
                "draft_default": (DRAFT, 0.0, cell(S, mod, DRAFT, T, 0.0)),
                "mdlm_default": (CONTROL, 0.0, cell(S, mod, CONTROL, T, 0.0)),
                "draft_best": pick([DRAFT]),
                "mdlm_best": pick([CONTROL, STAGE1]),
            }.items():
                r[name] = {"model": m, "eta": e, **{k: c.get(k) for k in keep}}
            rows[str(T)] = r
        ref = S[mod]["models"][DRAFT]
        out[mod] = {"select": key, "higher_better": hi, "rows": rows,
                    "data": {k: (ref.get("data_baseline") or {}).get(k, (ref.get("reference") or {}).get(k))
                             for k in keep if not k.endswith("_sd")}}
    return out


# OpenWebText (5,000 samples, sampling seed 1): (gen-PPL, MAUVE) per T in OWT_TS, per strength
OWT_TS = [32, 64, 128, 256]
OWT_DRAFT_DEFAULT = ([98.4, 79.5, 70.6, 66.7], [0.006, 0.008, 0.012, 0.014])  # rho = 0.5, one review per draft
OWT_MDLM_DEFAULT = ([108.4, 77.4, 64.1, 58.0], [0.007, 0.010, 0.018, 0.019])  # 20k-step control, ancestral
OWT_REDRAFT = {0.1: ([67.1, 41.3, 27.6, 19.6], [0.011, 0.055, 0.354, 0.616]),
               0.2: ([52.9, 31.4, 20.9, 15.2], [0.016, 0.181, 0.535, 0.633]),
               0.3: ([45.2, 26.5, 18.1, 13.3], [0.034, 0.258, 0.531, 0.585])}
OWT_REMDM = {0.04: ([94.6, 60.9, 42.7, 30.7], [0.007, 0.019, 0.067, 0.193]),
             0.1: ([100.9, 60.8, 39.8, 25.8], [0.007, 0.015, 0.040, 0.133]),
             0.2: ([140.6, 83.6, 48.9, 23.3], [0.005, 0.008, 0.013, 0.021]),
             0.3: ([229.5, 141.6, 58.9, 9.1], [0.005, 0.006, 0.007, 0.009])}


def owt_best(sweep: dict) -> tuple[list, list, list]:
    """Per T, the strength with the highest MAUVE (ties: the smaller eta)."""
    gen, mau, etas = [], [], []
    for i in range(len(OWT_TS)):
        eta = max(sorted(sweep), key=lambda e: (sweep[e][1][i], -e))
        gen.append(sweep[eta][0][i]), mau.append(sweep[eta][1][i]), etas.append(eta)
    return gen, mau, etas


_dg, _dm, OWT_DRAFT_ETA = owt_best(OWT_REDRAFT)
_mg, _mm, OWT_MDLM_ETA = owt_best(OWT_REMDM)
OWT = {"draft_default": OWT_DRAFT_DEFAULT[1], "draft_best": _dm, "mdlm_default": OWT_MDLM_DEFAULT[1], "mdlm_best": _mm}
OWT_GEN = {"draft_default": OWT_DRAFT_DEFAULT[0], "draft_best": _dg, "mdlm_default": OWT_MDLM_DEFAULT[0],
           "mdlm_best": _mg}

STY = {"draft_best": dict(color="#257de0", ls="-", label="draft-state, best redraft η"),
       "draft_default": dict(color="#257de0", ls="--", label="draft-state, one review per draft"),
       "mdlm_best": dict(color="#1f1f1f", ls="-", label="MDLM, best ReMDM η"),
       "mdlm_default": dict(color="#1f1f1f", ls="--", label="MDLM control, ancestral")}


def figure(H: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#888", "legend.frameon": False})
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.0))
    panels = [(axs[0], "(a) OpenWebText: MAUVE (higher better)", OWT_TS, {k: v for k, v in OWT.items()}, True)]
    for ax, mod, title in ((axs[1], "dna", "(b) hg38 DNA: 6-mer JS vs held-out (lower better)"),
                           (axs[2], "codon", "(c) human CDS: well-formed genes (higher better)")):
        if mod in H:
            k = H[mod]["select"]
            panels.append((ax, title, BIO_TS,
                           {s: [H[mod]["rows"][str(T)][s][k] for T in BIO_TS] for s in STY}, mod == "dna"))
    for ax, title, ts, series, logy in panels:
        for s, st in STY.items():
            ax.plot(ts, series[s], marker="o", ms=4, lw=2, **st)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ts, [str(t) for t in ts])
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("sampling steps T (NFE ≤ T + 1)")
        ax.set_title(title, fontsize=12)
        ax.grid(True, color="#e6e6e6", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax, mod in ((axs[1], "dna"), (axs[2], "codon")):
        if mod in H:
            ax.axhline(H[mod]["data"][H[mod]["select"]], color="#7a7a7a", lw=1, ls=":")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=12, handlelength=3.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "cross_modality.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def table(H: dict) -> str:
    f = lambda v, p=3: "–" if v is None else (f"{v:.{p}f}" if abs(v) < 100 else f"{v:.0f}")
    L = ["# Cross-modality headline (generated by `scripts/cross_modality.py`)", ""]
    L += ["## OpenWebText (gen-PPL / MAUVE)", "", "| T | MDLM control | draft-state | MDLM best (ReMDM, η ∈ {.04,.1,.2,.3}) | draft-state best (redraft, η ∈ {.1,.2,.3}) |",
          "|---|---|---|---|---|"]
    for i, T in enumerate(OWT_TS):
        tag = {"mdlm_best": f" (η={OWT_MDLM_ETA[i]})", "draft_best": f" (η={OWT_DRAFT_ETA[i]})"}
        L.append(f"| {T} | " + " | ".join(f"{OWT_GEN[s][i]:.1f} / {OWT[s][i]:.3f}" + tag.get(s, "")
                                         for s in ("mdlm_default", "draft_default", "mdlm_best", "draft_best")) + " |")
    for mod, name in (("dna", "hg38 DNA"), ("codon", "human CDS codons")):
        if mod not in H:
            continue
        k, extra = H[mod]["select"], SEL[mod][2]
        cols = (k, *extra)
        L += ["", f"## {name}: {' / '.join(cols)} (data: " + " / ".join(f(H[mod]['data'].get(c), 4 if "js" in c else 3) for c in cols) + ")", "",
              "| T | MDLM control, ancestral | draft-state, default | MDLM best η | draft-state best η | winner on " + k + " |",
              "|---|---|---|---|---|---|"]
        for T in BIO_TS:
            r = H[mod]["rows"][str(T)]
            cells = []
            for s in ("mdlm_default", "draft_default", "mdlm_best", "draft_best"):
                c = r[s]
                tag = f" ({'stage 1' if c['model'] == STAGE1 else 'ctrl'}, η={c['eta']})" if s == "mdlm_best" else \
                    (f" (η={c['eta']})" if s == "draft_best" else "")
                cells.append(" / ".join(f(c.get(x), 4 if "js" in x else 3) for x in cols) + tag)
            a, b = r["draft_best"][k], r["mdlm_best"][k]
            sd = max(r["draft_best"].get(f"{k}_sd") or 0, r["mdlm_best"].get(f"{k}_sd") or 0)
            better = (a > b) if H[mod]["higher_better"] else (a < b)
            win = "tie (within 2 sd)" if abs(a - b) <= 2 * sd else ("draft-state" if better else "MDLM")
            L.append(f"| {T} | " + " | ".join(cells) + f" | {win} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bio-results", type=Path, default=None, help="results/bio (raw, gitignored)")
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    a = p.parse_args(argv)
    hj = a.out / "bio_headline.json"
    if a.bio_results:
        from bio_summary import summarize
        H = headline(summarize(a.bio_results))
        hj.write_text(json.dumps(H, indent=1))
    else:
        H = json.loads(hj.read_text())
    figure(H, a.out)
    (a.out / "cross_modality.md").write_text(table(H))
    print(f"wrote {a.out}/cross_modality.png, cross_modality.md, bio_headline.json")


if __name__ == "__main__":
    main()
