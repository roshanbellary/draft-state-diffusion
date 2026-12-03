"""Optional Weights & Biases tracking for the training loop and the evaluations.

Tracking is **off unless the environment variable ``WANDB_PROJECT`` is set**
(and ``WANDB_MODE`` is not ``disabled``), so configs, tests and existing
commands behave exactly as before. To turn it on:

    wandb login                                   # once, on a login node
    export WANDB_PROJECT=draft-state-diffusion    # then train / sbatch as usual

The standard wandb variables apply (``WANDB_ENTITY``, ``WANDB_RUN_GROUP``,
``WANDB_TAGS``, ``WANDB_MODE=offline``, ...).

Rules this module keeps:

* Tracking never stops a run. Every wandb call is guarded; if the server
  cannot be reached at start-up the run falls back to offline mode (upload
  later with ``wandb sync <out_dir>/wandb/offline-run-*``), and if that fails
  too, training continues untracked.
* A training run that is resumed (time-limit segments, ``--resume``) continues
  the same wandb run: its id is kept in ``<out_dir>/wandb_run_id.txt``.
* Metrics are plotted against the trainer's own ``step`` (not wandb's internal
  counter), so steps repeated after a resume overwrite instead of erroring.
"""

from __future__ import annotations

import math
import os
import socket
import subprocess
import sys
import uuid
from pathlib import Path

RUN_ID_FILE = "wandb_run_id.txt"


def enabled() -> bool:
    return bool(os.environ.get("WANDB_PROJECT")) and os.environ.get("WANDB_MODE") != "disabled"


def logged_in() -> bool:
    """True if wandb is installed and has credentials (no prompt, no network).
    ``python -m dsd.tracking`` exits 0/1 on this; the SLURM launchers use it."""
    try:
        import wandb
        return bool(wandb.login(prompt=False, verify=False))
    except Exception:
        return False


def _warn(msg: str) -> None:
    print(f"[wandb] {msg}", file=sys.stderr, flush=True)


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip()
    except Exception:
        return None


def scalars(d: dict, prefix: str = "") -> dict:
    """The finite numeric entries of ``d`` (bools excluded), keys prefixed."""
    return {f"{prefix}{k}": v for k, v in d.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}


class Tracker:
    """Disabled tracker: every method is a no-op. ``start`` returns this when
    tracking is off or wandb could not be initialised."""

    active = False

    def log(self, metrics: dict, step: int) -> None:
        pass

    def summary(self, values: dict) -> None:
        pass

    def table(self, key: str, columns: list, rows: list) -> None:
        pass

    def finish(self) -> None:
        pass


class _WandbTracker(Tracker):
    active = True

    def __init__(self, wandb, run, step_key: str):
        self._wandb, self._run, self._step_key = wandb, run, step_key

    def _guard(self, fn, what: str) -> None:
        try:
            fn()
        except Exception as e:  # tracking must never stop a run
            _warn(f"{what} failed ({type(e).__name__}: {e}); continuing")

    def log(self, metrics: dict, step: int) -> None:
        self._guard(lambda: self._run.log({self._step_key: step, **metrics}), "log")

    def summary(self, values: dict) -> None:
        self._guard(lambda: self._run.summary.update(values), "summary update")

    def table(self, key: str, columns: list, rows: list) -> None:
        self._guard(lambda: self._run.log({key: self._wandb.Table(columns=columns, data=rows)}), "table log")

    def finish(self) -> None:
        self._guard(self._run.finish, "finish")


def start(out_dir: str | Path, config: dict | None = None, *, job_type: str = "train", name: str | None = None,
          resumed: bool = False, keep_id: bool = False, step_key: str = "step") -> Tracker:
    """Start (or continue) a wandb run whose files live in ``out_dir/wandb``.

    keep_id  store the run id in ``out_dir/wandb_run_id.txt``; with
             ``resumed=True`` the stored id is reused so the run continues.
    step_key the x-axis of every metric logged through the tracker.
    """
    if not enabled():
        return Tracker()
    try:
        import wandb
    except ImportError:
        _warn("WANDB_PROJECT is set but wandb is not installed; continuing without tracking")
        return Tracker()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    id_path = out_dir / RUN_ID_FILE
    run_id = None
    if keep_id:
        if resumed and id_path.exists():
            run_id = id_path.read_text().strip() or None
        run_id = run_id or uuid.uuid4().hex[:8]
    kwargs = dict(project=os.environ["WANDB_PROJECT"], name=name or out_dir.name, job_type=job_type,
                  dir=str(out_dir), id=run_id, resume="allow" if keep_id else None)

    run = None
    try:
        run = wandb.init(**kwargs)
    except Exception as e:
        _warn(f"init failed ({type(e).__name__}: {e})")
        if os.environ.get("WANDB_MODE") != "offline":
            try:
                run = wandb.init(mode="offline", **kwargs)
                _warn(f"logging offline; upload later with: wandb sync {out_dir}/wandb/offline-run-*")
            except Exception as e2:
                _warn(f"offline init failed too ({type(e2).__name__}: {e2})")
    if run is None:
        _warn("continuing without tracking")
        return Tracker()

    tracker = _WandbTracker(wandb, run, step_key)
    if keep_id:
        tracker._guard(lambda: id_path.write_text(run.id + "\n"), "writing the run id")
    meta = {"git_commit": _git_commit(), "host": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "out_dir": str(out_dir)}
    tracker._guard(lambda: run.config.update({**(config or {}), "run_meta": meta}, allow_val_change=True),
                   "config update")
    tracker._guard(lambda: (run.define_metric(step_key), run.define_metric("*", step_metric=step_key)),
                   "define_metric")
    return tracker


def log_report(tracker: Tracker, report: dict) -> None:
    """Final-report scalars of a training run -> run summary (``final/...``)."""
    values = scalars(report, "final/")
    for key, extra in report.items():
        if key.endswith("_extra") and isinstance(extra, dict):
            values |= scalars(extra, f"final/{key[:-len('_extra')]}_")
    tracker.summary(values)


def log_eval_result(res: dict, out_dir: str | Path, name: str, config: dict | None = None) -> None:
    """One evaluation JSON (``scripts/eval_lm1b.py``) as its own ``eval`` run:
    bound scalars in the summary, sample metrics as curves over NFE."""
    cfg = {k: v for k, v in res.items() if k not in ("bound", "samples")} | (config or {})
    tracker = start(out_dir, cfg, job_type="eval", name=name, step_key="nfe")
    if not tracker.active:
        return
    bound = res.get("bound")
    if isinstance(bound, dict):
        tracker.summary(scalars(bound, "bound/"))
    rows = []
    for nfe, entry in sorted((res.get("samples") or {}).items(), key=lambda kv: int(kv[0])):
        metrics = scalars({k: v for k, v in entry.items() if k != "nfe"}, "samples/")
        tracker.log(metrics, int(nfe))
        tracker.summary({f"{k}@{nfe}": v for k, v in metrics.items()})
        rows += [[int(nfe), text] for text in entry.get("examples", [])]
    if rows:
        tracker.table("samples/examples", ["nfe", "text"], rows)
    tracker.finish()


if __name__ == "__main__":
    sys.exit(0 if logged_in() else 1)
