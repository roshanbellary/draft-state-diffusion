"""Upload a run that finished before tracking existed to Weights & Biases.

    export WANDB_PROJECT=draft-state-diffusion
    python scripts/wandb_backfill.py --run-dir checkpoints/draft_lm1b_uniform \
        --logs slurm/logs/draft-lm1b-uniform-*.out --eval results/lm1b/uniform.json

Creates one ``train`` run from ``<run-dir>/report.json`` (config, monitor
history, final test numbers) and, with ``--logs``, the training curves parsed
from the trainer's ``step ...`` lines in the SLURM logs (several segments are
merged; a step that appears twice keeps the last value). ``--eval`` adds one
``eval`` run from a ``scripts/eval_lm1b.py`` JSON. Nothing in ``run-dir`` is
modified except wandb's own ``wandb/`` directory. Run from ``dsd/``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsd import tracking  # noqa: E402

STEP_LINE = re.compile(r"^step\s+(\d+)\s+(.*?)\s+([\d.]+) it/s\s*$")


def parse_train_lines(paths) -> dict[int, dict]:
    """``step N  name value  name value ...  X it/s`` lines -> {step: metrics}."""
    out = {}
    for path in sorted(paths):
        for line in Path(path).read_text(errors="replace").splitlines():
            m = STEP_LINE.match(line)
            if not m:
                continue
            words = m.group(2).split()
            if len(words) % 2:
                continue
            try:
                metrics = {f"train/{k}": float(v) for k, v in zip(words[::2], words[1::2])}
            except ValueError:
                continue
            metrics["train/it_per_s"] = float(m.group(3))
            out[int(m.group(1))] = metrics
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="checkpoint directory with report.json")
    p.add_argument("--logs", nargs="*", default=[], help="SLURM logs of this run's training segments")
    p.add_argument("--eval", default=None, help="results JSON written by scripts/eval_lm1b.py")
    p.add_argument("--name", default=None, help="run name (default: the run directory's name)")
    a = p.parse_args(argv)
    if not tracking.enabled():
        sys.exit("set WANDB_PROJECT (and run `wandb login`) first")

    run_dir = Path(a.run_dir)
    name = a.name or run_dir.resolve().name
    report = json.loads((run_dir / "report.json").read_text())
    config = {**report.get("train_cfg", {}), "backfilled": True,
              **{k: v for k, v in report.items() if k not in ("history", "train_cfg") and not k.endswith("_extra")}}

    rows = parse_train_lines(a.logs)
    for h in report.get("history", []):
        extra = {k: v for k, v in h.items() if k not in ("step", "val_nelbo_bpc")}
        rows.setdefault(h["step"], {}).update(
            {"monitor/nelbo_bpc": h["val_nelbo_bpc"], **tracking.scalars(extra, "monitor/")})

    tracker = tracking.start(run_dir, config, name=name)
    if not tracker.active:
        sys.exit("could not start a wandb run")
    for step in sorted(rows):
        tracker.log(rows[step], step)
    tracking.log_report(tracker, report)
    tracker.finish()
    print(f"train run '{name}': {len(rows)} steps from {len(a.logs)} log(s) and report.json")

    if a.eval:
        tracking.log_eval_result(json.loads(Path(a.eval).read_text()), run_dir, name=f"eval-{name}",
                                 config={"backfilled": True})
        print(f"eval run 'eval-{name}' from {a.eval}")


if __name__ == "__main__":
    main()
