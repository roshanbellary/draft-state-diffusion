"""Collect the LM1B draft-state measurements the figures plot into tidy CSVs.

    ../text8/.venv/bin/python figs/extract_lm1b.py        # from dsd/

Reads, per arm:
  checkpoints/draft_lm1b_<arm>/report.json   (finished run: monitor history and
                                              the full-test bound), or, while a
                                              run is still going, last.pt
  results/lm1b/<arm>.json                    (evaluation: samples per NFE)

Writes figs/lm1b_monitor.csv, figs/lm1b_final.csv and figs/lm1b_samples.csv.
Every number is copied from those files; nothing is computed except
perplexity = exp(nats) where the source stores bits.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figs"
ARMS = {"uniform": "uniform", "spike_half": "spiked p=0.5"}
LN2 = math.log(2)


def history(arm: str):
    """-> (history list, seed, source, finished)."""
    run = ROOT / "checkpoints" / f"draft_lm1b_{arm}"
    report = run / "report.json"
    if report.exists():
        r = json.loads(report.read_text())
        return r["history"], r["train_cfg"]["seed"], "report.json", r
    import torch  # only needed while a run is in progress

    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    return ck["history"], ck["train_cfg"]["seed"], f"last.pt@{ck['step']}", None


def main():
    monitor, final, samples = [], [], []
    for arm, label in ARMS.items():
        hist, seed, source, report = history(arm)
        for h in hist:
            monitor.append({
                "variant": label, "seed": seed, "step": h["step"],
                "ppl": h["ppl"], "nelbo_nats": h["val_nelbo_bpc"] * LN2,
                "mask_term_nats": h["mask_term_nats"], "draft_term_nats": h["draft_term_nats"],
                "credit_nats": h["credit_nats"], "source": source,
            })
        if report is not None:
            e = report["test_extra"]
            final.append({
                "variant": label, "seed": seed, "step": report["selected_step"], "split": "test (full)",
                "sentences": report["test_blocks"], "tokens": e["tokens"], "ppl": e["ppl"],
                "nelbo_nats": report["test_nelbo_bpc"] * LN2, "uncorrected_nats": e["uncorrected_nats"],
                "mask_term_nats": e["mask_term_nats"], "draft_term_nats": e["draft_term_nats"],
                "credit_nats": e["credit_nats"], "source": "report.json",
            })
        res = ROOT / "results" / "lm1b" / f"{arm}.json"
        if res.exists():
            r = json.loads(res.read_text())
            b = r.get("bound")
            if b:
                final.append({
                    "variant": label, "seed": seed, "step": r["step"], "split": "test (full)",
                    "sentences": b["sequences"], "tokens": b["tokens"], "ppl": b["ppl"],
                    "nelbo_nats": b["nelbo_nats"], "uncorrected_nats": b["uncorrected_nats"],
                    "mask_term_nats": b["mask_term_nats"], "draft_term_nats": b["draft_term_nats"],
                    "credit_nats": b["credit_nats"], "source": f"results/lm1b/{arm}.json",
                })
            for nfe, s in r["samples"].items():
                samples.append({
                    "variant": label, "seed": seed, "nfe": int(nfe), "num_samples": s["num_samples"],
                    "gen_ppl": s.get("gen_ppl", ""), "unigram_entropy": s["unigram_entropy"],
                    "changed_frac": s["changed_frac"],
                })

    for name, rows in (("lm1b_monitor", monitor), ("lm1b_final", final), ("lm1b_samples", samples)):
        path = FIGS / f"{name}.csv"
        if not rows:
            print(f"{path.name}: no data yet")
            continue
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{path.name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
