"""Print the OpenWebText evaluation results next to the published numbers.

    python scripts/owt_table.py [--out-dir results/owt] [--markdown]
    python scripts/owt_table.py --compare mdlm remdm proseco td-mdlm-control td-teacher-visible --markdown

Reads ``<out-dir>/<name>/T<T>_seed<seed>.json`` (written by ``eval_owt.py``),
``data.json`` and ``bound_*.json``. Several seeds of one setting are averaged
and their standard deviation is shown.

The default output is one row per (name, step budget). ``--compare`` prints
one table per metric instead, step budgets down and result names across
(all names when none is given), so the fine-tuned arms sit beside the
baselines; metrics that only the draft arms have (reviews that changed the
draft, the score of the first drafts, stage occupancy) follow.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = [("gen-PPL", "gen_ppl", "%.1f"), ("MAUVE", "mauve", "%.3f"), ("entropy", "entropy", "%.3f"),
           ("NFE (network calls per sample)", "nfe_mean", "%.1f")]
ARM_METRICS = [("reviews that changed the draft (fraction)", "changed_frac", "%.3f"),
               ("first drafts: gen-PPL", "drafts.gen_ppl", "%.1f"),
               ("first drafts: entropy", "drafts.entropy", "%.3f"),
               ("draft-stage occupancy (mean over steps)", "sampler_stats.draft_occupancy", "%.3f"),
               ("ablation forward passes per sample", "ablation_forwards_per_sample", "%.1f")]


def get(r: dict, key: str):
    for part in key.split("."):
        r = r.get(part) if isinstance(r, dict) else None
    return r


def cell(rs: list, key: str, fmt: str) -> str:
    v = [get(r, key) for r in rs]
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    return fmt % np.mean(v) + (" ± " + fmt % np.std(v, ddof=1) if len(v) > 1 else "")


def compare(rows: dict, names: list, sep: str, markdown: bool) -> None:
    have = sorted({n for n, _ in rows})
    names = names or have
    missing = [n for n in names if n not in have]
    if missing:
        print(f"no results for: {', '.join(missing)}")
    names = [n for n in names if n in have]
    budgets = sorted({T for n, T in rows if n in names})
    for title, key, fmt in METRICS + ARM_METRICS:
        cols = [n for n in names if any(cell(rows[(n, T)], key, fmt) != "-" for T in budgets if (n, T) in rows)]
        if not cols or ((title, key, fmt) in ARM_METRICS and key == "ablation_forwards_per_sample"
                        and all(cell(rows[(n, T)], key, "%.1f") in ("-", "0.0") for n in cols for T in budgets
                                if (n, T) in rows)):
            continue
        print(f"\n{title}")
        print(sep.join(["T"] + cols))
        if markdown:
            print(sep.join(["---"] * (len(cols) + 1)))
        for T in budgets:
            print(sep.join([str(T)] + [cell(rows[(n, T)], key, fmt) if (n, T) in rows else "-" for n in cols]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="results/owt")
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--compare", nargs="*", default=None, metavar="NAME",
                   help="one table per metric with a column per result name (no names: every result)")
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    sep = " | " if a.markdown else "  "
    for f in sorted(out.glob("bound_*.json")):
        r = json.loads(f.read_text())
        print(f"{f.stem}: val PPL {r['upstream']['ppl']:.2f} (t in [1e-3, 1], upstream protocol), "
              f"{r['full']['ppl']:.2f} (t in (0, 1]); published {r.get('published_ppl')}; {r['blocks']} blocks")
    if (out / "data.json").exists():
        r = json.loads((out / "data.json").read_text())
        print(f"data: gen-PPL {r['gen_ppl']:.2f}, entropy {r['entropy']:.3f}, MAUVE(real vs real) "
              f"{r.get('mauve', float('nan')):.3f}; published {r['published']}; n = {r['num_samples']}")
    rows = defaultdict(list)
    for f in sorted(out.glob("*/T*_seed*.json")):
        r = json.loads(f.read_text())
        if "gen_ppl" in r:
            rows[(r["name"], r["T"])].append(r)
    if a.compare is not None:
        compare(rows, a.compare, sep, a.markdown)
        return
    head = ["name", "T", "seeds", "n", "MAUVE", "gen-PPL", "entropy", "NFE", "samples/s", "published (MAUVE, gen-PPL, entropy)"]
    print(sep.join(head))
    if a.markdown:
        print(sep.join(["---"] * len(head)))
    for (name, T), rs in sorted(rows.items()):
        pub = rs[0].get("published")
        print(sep.join([name, str(T), str(len(rs)), str(rs[0]["num_samples"]), cell(rs, "mauve", "%.3f"),
                        cell(rs, "gen_ppl", "%.1f"), cell(rs, "entropy", "%.3f"), cell(rs, "nfe_mean", "%.1f"),
                        cell(rs, "samples_per_second", "%.3f"),
                        "%.3f, %.1f, %.2f" % (pub["mauve"], pub["gen_ppl"], pub["entropy"]) if pub else "-"]))


if __name__ == "__main__":
    main()
