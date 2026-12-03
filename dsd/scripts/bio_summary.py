"""Aggregate the DNA / codon evaluation JSONs (``scripts/eval_bio.py``) over sampling seeds.

    python scripts/bio_summary.py --results-dir results/bio            # markdown tables to stdout
    python scripts/bio_summary.py --results-dir results/bio --json BIO  # the dict paper_figures.py transcribes

For each modality and model: mean and sd over seeds of every metric, per (T, eta), plus the reference
(held-out) values, the data-vs-data baseline and the training-report bounds (``--ckpt-dir``).
Every quality number is printed next to a diversity number.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = ("teacher_visible_rho050", "teacher_hidden_rho050", "mdlm_control", "mdlm_stage1")
LABELS = {"teacher_visible_rho050": "draft-state (teacher, visible, ρ=0.5)",
          "teacher_hidden_rho050": "draft-state, hidden tag (ρ=0.5)",
          "mdlm_control": "MDLM control (same ft steps)", "mdlm_stage1": "MDLM stage 1"}
# headline quality / diversity per modality
HEAD = {"dna": ("judge_bits_all", "kmer_js_6", "pairwise_identity", "unigram_entropy"),
        "codon": ("judge_bits_content", "well_formed", "length_mean", "pairwise_identity")}
# codons: per-codon judge bits (content positions up to EOS) next to gene length; total bits per gene
# (judge_seq_bits) is not comparable across models whose genes differ in length
EXTRA = {"dna": ("gc_w1", "train_overlap", "unique_rows_frac"),
         "codon": ("well_formed", "no_internal_stop", "tail_codon_frac", "codon_usage_js", "length_mean", "length_w1",
                   "train_overlap", "unique_rows_frac")}


def aggregate(path: Path) -> dict:
    r = json.loads(path.read_text())
    by = defaultdict(list)
    for c in r.get("cells", []):
        by[(c["T"], c["eta"])].append(c)
    cells = {}
    for (T, eta), cs in sorted(by.items()):
        keys = [k for k, v in cs[0].items() if isinstance(v, (int, float)) and k not in ("T", "eta", "seed")]
        cells[f"{T}|{eta}"] = {"T": T, "eta": eta, "seeds": len(cs),
                               **{k: float(np.nanmean([c[k] for c in cs])) for k in keys},
                               **{f"{k}_sd": float(np.nanstd([c[k] for c in cs])) for k in keys}}
    return {"name": r.get("name"), "kind": r.get("kind"), "reference": r.get("reference"),
            "data_baseline": r.get("data_baseline"), "cells": cells}


def bounds(ckpt_dir: Path, mod: str) -> dict:
    out = {}
    for m, d in (("mdlm_stage1", f"mdlm_{mod}"), *((a, f"td_{mod}_{a}") for a in MODELS[:3])):
        f = ckpt_dir / d / "report.json"
        if not f.exists():
            f = ckpt_dir / f"{d}.json"  # flat copies fetched off the VM (results/bio/reports)
        if f.exists():
            rep = json.loads(f.read_text())
            out[m] = {"valid_bits_per_token": rep.get("valid_nelbo_bpc"), "test_bits_per_token": rep.get("test_nelbo_bpc"),
                      "selected_step": rep.get("selected_step")}
    return out


def summarize(results_dir: Path, ckpt_dir: Path | None = None) -> dict:
    out = {}
    for mod_dir in sorted(p for p in results_dir.iterdir() if p.is_dir() and p.name in HEAD):
        mod = mod_dir.name
        out[mod] = {"models": {m: aggregate(mod_dir / f"{m}.json") for m in MODELS if (mod_dir / f"{m}.json").exists()}}
        if ckpt_dir:
            out[mod]["bounds"] = bounds(ckpt_dir, mod)
    return out


def tables(S: dict) -> str:
    lines = []
    for mod, d in S.items():
        q, js, div, ent = HEAD[mod]
        lines.append(f"\n## {mod}: {q} / {js} / {div} / {ent} (mean over seeds)\n")
        anyref = next(iter(d["models"].values()), {})
        ref, base = anyref.get("reference") or {}, anyref.get("data_baseline") or {}
        lines.append(f"held-out data: {q} {ref.get(q, float('nan')):.4f}, {ent} {ref.get(ent, float('nan')):.3f}; "
                     f"data-vs-data baseline: {js} {base.get(js, float('nan')):.4f}, {div} {base.get(div, float('nan')):.3f}\n")
        Ts = sorted({c["T"] for m in d["models"].values() for c in m["cells"].values()})
        etas = sorted({c["eta"] for m in d["models"].values() for c in m["cells"].values()})
        lines.append("| model | η | " + " | ".join(f"T={T}" for T in Ts) + " |")
        lines.append("|---|---|" + "---|" * len(Ts))
        for m, agg in d["models"].items():
            for eta in etas:
                row = []
                for T in Ts:
                    c = agg["cells"].get(f"{T}|{eta}")
                    row.append("–" if c is None else f"{c[q]:.3f} / {c[js]:.3f} / {c[div]:.3f} / {c[ent]:.2f}")
                lines.append(f"| {LABELS[m]} | {eta:g} | " + " | ".join(row) + " |")
        if d.get("bounds"):
            lines.append("\nbounds (bits/token, final report): " + ", ".join(
                f"{LABELS[m]}: valid {b['valid_bits_per_token']:.4f} / test {b['test_bits_per_token']:.4f}"
                for m, b in d["bounds"].items() if b.get("valid_bits_per_token") is not None))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=Path("results/bio"))
    p.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"),
                   help="checkpoints/ (report.json per run) or a flat folder of <run>.json reports")
    p.add_argument("--json", default=None, help="write the summary dict to this file")
    a = p.parse_args(argv)
    S = summarize(a.results_dir, a.ckpt_dir if a.ckpt_dir.exists() else None)
    if a.json:
        Path(a.json).write_text(json.dumps(S, indent=1))
    print(tables(S))


if __name__ == "__main__":
    main()
