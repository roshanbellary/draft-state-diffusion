"""Weights & Biases tracking: off by default, never fatal, resumable (offline mode, no network)."""

import importlib.util
import json
from pathlib import Path

import pytest

from dsd import tracking
from dsd.train_mdlm import train

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def offline(monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_PROJECT", "dsd-tests")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")


class Recorder(tracking.Tracker):
    active = True

    def __init__(self):
        self.logs, self.summaries, self.tables, self.finished = [], {}, [], 0

    def log(self, metrics, step):
        self.logs.append((step, metrics))

    def summary(self, values):
        self.summaries |= values

    def table(self, key, columns, rows):
        self.tables.append((key, columns, rows))

    def finish(self):
        self.finished += 1


def test_disabled_without_project(tmp_path, monkeypatch):
    assert not tracking.enabled()
    t = tracking.start(tmp_path / "run", {"a": 1}, keep_id=True)
    assert not t.active and not (tmp_path / "run").exists()
    t.log({"x": 1.0}, 1), t.summary({"y": 2}), t.finish()  # no-ops
    monkeypatch.setenv("WANDB_PROJECT", "p")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert not tracking.enabled()


def test_training_logs_train_monitor_and_final_metrics(tiny_train_cfg, monkeypatch):
    rec, calls = Recorder(), []
    monkeypatch.setattr(tracking, "start", lambda *a, **k: calls.append((a, k)) or rec)
    tiny_train_cfg.log_every = 10
    assert train(tiny_train_cfg, stop_at=20) is None
    assert rec.finished == 1 and calls[0][1]["resumed"] is False and calls[0][1]["keep_id"] is True
    report = train(tiny_train_cfg, resume=True)
    assert calls[1][1]["resumed"] is True and rec.finished == 2
    train_steps = [s for s, m in rec.logs if "train/train_nelbo_bpc" in m]
    assert train_steps == [10, 20, 30, 40]
    assert {"train/lr", "train/it_per_s"} <= set(rec.logs[0][1])
    monitor = {s: m["monitor/nelbo_bpc"] for s, m in rec.logs if "monitor/nelbo_bpc" in m}
    assert monitor == {h["step"]: h["val_nelbo_bpc"] for h in report["history"]}
    assert rec.summaries["final/test_nelbo_bpc"] == report["test_nelbo_bpc"]


def test_tracking_does_not_change_the_run(tiny_train_cfg, tiny_text8, monkeypatch):
    plain = train(tiny_train_cfg)["history"]
    monkeypatch.setattr(tracking, "start", lambda *a, **k: Recorder())
    tiny_train_cfg.out_dir = str(tiny_text8 / "ckpt_tracked")
    assert train(tiny_train_cfg)["history"] == plain


def test_a_failing_backend_never_stops_the_caller(capsys):
    class Broken:
        summary = None

        def log(self, *_):
            raise RuntimeError("network down")

        def finish(self):
            raise RuntimeError("network down")

    t = tracking._WandbTracker(None, Broken(), "step")
    t.log({"x": 1.0}, 1), t.summary({"y": 1}), t.table("k", ["a"], [[1]]), t.finish()
    assert capsys.readouterr().err.count("[wandb]") == 4


def test_offline_run_keeps_its_id_across_resume(tmp_path, offline):
    out = tmp_path / "run"
    t = tracking.start(out, {"lr": 1e-3, "betas": (0.9, 0.999)}, keep_id=True)
    assert t.active
    t.log({"train/loss": 1.0}, 100)
    t.finish()
    run_id = (out / tracking.RUN_ID_FILE).read_text().strip()
    assert run_id and list((out / "wandb").glob("offline-run-*"))

    t = tracking.start(out, {"lr": 1e-3}, keep_id=True, resumed=True)
    t.log({"train/loss": 0.5}, 100)  # a repeated step must not raise
    t.finish()
    assert (out / tracking.RUN_ID_FILE).read_text().strip() == run_id

    tracking.start(out, {}, keep_id=True, resumed=False).finish()  # a fresh start is a new run
    assert (out / tracking.RUN_ID_FILE).read_text().strip() != run_id


def test_eval_result_goes_to_an_eval_run(monkeypatch, tmp_path):
    rec, calls = Recorder(), []
    monkeypatch.setattr(tracking, "start", lambda *a, **k: calls.append(k) or rec)
    res = {"ckpt": "x", "step": 5, "bound": {"ppl": 31.5, "nelbo_nats": 3.45},
           "samples": {"64": {"nfe": 64, "gen_ppl": 250.0, "gen_ppl_model": "gpt2-large", "examples": ["b"]},
                       "16": {"nfe": 16, "gen_ppl": 300.0, "examples": ["a"]}}}
    tracking.log_eval_result(res, tmp_path, name="eval-x")
    assert calls[0]["job_type"] == "eval" and calls[0]["step_key"] == "nfe"
    assert rec.logs == [(16, {"samples/gen_ppl": 300.0}), (64, {"samples/gen_ppl": 250.0})]
    assert rec.summaries["bound/ppl"] == 31.5 and rec.summaries["samples/gen_ppl@64"] == 250.0
    assert rec.tables == [("samples/examples", ["nfe", "text"], [[16, "a"], [64, "b"]])] and rec.finished == 1


def test_backfill_parses_logs_and_report(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("wandb_backfill", ROOT / "scripts" / "wandb_backfill.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    log = tmp_path / "seg1.out"
    log.write_text("git commit: abc\n"
                   "step     100  train_uncorrected_bits 29.7330  mask_term 10.3179  lr 1.20e-05  2.92 it/s\n"
                   "step   10000  monitor_test_nelbo(ema) 6.5464  (monitor only, no selection)\n"
                   "step     200  train_uncorrected_bits 28.6340  mask_term 10.3250  lr 2.40e-05  5.34 it/s\n")
    rows = mod.parse_train_lines([log])
    assert sorted(rows) == [100, 200]
    assert rows[100] == {"train/train_uncorrected_bits": 29.733, "train/mask_term": 10.3179,
                         "train/lr": 1.2e-05, "train/it_per_s": 2.92}

    run = tmp_path / "ckpt"
    run.mkdir()
    (run / "report.json").write_text(json.dumps({
        "test_nelbo_bpc": 4.99, "train_cfg": {"lr": 3e-4}, "test_extra": {"ppl": 31.9},
        "history": [{"step": 200, "val_nelbo_bpc": 6.5, "ppl": 93.4}]}))
    rec = Recorder()
    monkeypatch.setenv("WANDB_PROJECT", "p")
    monkeypatch.setattr(tracking, "start", lambda *a, **k: rec)
    mod.main(["--run-dir", str(run), "--logs", str(log)])
    assert [s for s, _ in rec.logs] == [100, 200]
    assert rec.logs[1][1]["monitor/nelbo_bpc"] == 6.5 and rec.logs[1][1]["monitor/ppl"] == 93.4
    assert rec.summaries == {"final/test_nelbo_bpc": 4.99, "final/test_ppl": 31.9} and rec.finished == 1
