"""Short fine-tuning pilot of the teacher-draft arms on real MDLM weights.

    python scripts/td_lm1b_pilot.py --weights checkpoints/mdlm_lm1b_emoe_baseline/model.safetensors \
        --data-dir data/lm1b --work-dir checkpoints/td_lm1b_pilot --out results/teacher_draft/pilot.json

A SMOKE TEST OF THE PIPELINE, NOT AN EXPERIMENT: a few thousand steps from an
upstream-layout LM1B MDLM checkpoint, on sentence-packed LM1B blocks (the
format that checkpoint was trained on), one seed. It answers "does
fine-tuning from real weights run, stay finite under bf16, open the gate and
move the bound in the right direction", and exercises the bound, the
diagnostics and the sampler on the result.

Steps:
1. pack a slice of the padded LM1B train split and the test split into full
   128-token blocks (``wrap_test`` of ``scripts/eval_mdlm_lm1b.py``);
2. for each arm: step-0 bound and diagnostics, fine-tune, then the same on the
   final EMA weights, plus sampler statistics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dsd.draft_diagnostics import correction_diagnostics  # noqa: E402
from dsd.lm1b_data import VOCAB_SIZE, load_lm1b  # noqa: E402
from dsd.mdlm import make_generator  # noqa: E402
from dsd.teacher_draft import (build_kernel, build_model, estimate_bound, load_frozen_backbone,  # noqa: E402
                               load_teacher_draft, sample)
from dsd.train_teacher_draft import TeacherDraftTrainConfig, train  # noqa: E402
from eval_mdlm_lm1b import MASK_ID, wrap_test  # noqa: E402

ARMS = {"mdlm": ("mdlm", "teacher"), "teacher_visible": ("visible", "teacher"),
        "teacher_hidden": ("hidden", "teacher"), "uniform_visible": ("visible", "uniform")}


def diag_row(r: dict) -> dict:
    return {k: r[k] for k in ("w2c", "c2w", "net_repair", "wrong_final", "wrong_draft")} | {
        "reviewed": r["counts"]["reviewed"]}


def evaluate(model, kernel, test, a, amp) -> dict:
    out = {"bound": estimate_bound(model, kernel, test[: a.eval_blocks], a.eval_batch, 0, a.bound_mc, amp)}
    if model.cfg.arm == "mdlm":
        return out
    kw = dict(batch_size=a.eval_batch, amp=amp, times=(0.25, 0.5, 0.75))
    blocks = test[: a.diag_blocks]
    out["diagnostics"] = {
        "kernel_drafts": diag_row(correction_diagnostics(model, blocks, kernel, drafts="kernel", **kw)),
        "self_drafts": diag_row(correction_diagnostics(model, blocks, kernel, drafts="self", **kw)),
        "self_drafts_final_errors_10pct": diag_row(correction_diagnostics(
            model, blocks, kernel, drafts="self", final_error_rate=0.1, **kw)),
        "kernel_drafts_argmax": diag_row(correction_diagnostics(model, blocks, kernel, drafts="kernel",
                                                                 decide="argmax", **kw)),
    }
    out["sampler"] = {}
    for nfe in (16, 64):
        _, calls, st = sample(model, a.num_samples, 128, nfe, make_generator(nfe, model.device), amp=amp)
        out["sampler"][nfe] = {"calls": calls, "changed_frac": st["changed_frac"]}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--data-dir", default=str(ROOT / "data" / "lm1b"))
    p.add_argument("--work-dir", required=True, help="packed data and checkpoints are written here")
    p.add_argument("--out", required=True)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rho", type=float, default=0.25)
    p.add_argument("--ema-decay", type=float, default=0.99)
    p.add_argument("--train-sentences", type=int, default=2_000_000)
    p.add_argument("--eval-blocks", type=int, default=2048)
    p.add_argument("--diag-blocks", type=int, default=512)
    p.add_argument("--eval-batch", type=int, default=128)
    p.add_argument("--bound-mc", type=int, default=2)
    p.add_argument("--num-samples", type=int, default=256)
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)

    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if a.device == "auto" else a.device))
    amp = device.type == "cuda"
    work = Path(a.work_dir)
    data = work / "data_packed"
    if not (data / "train.npy").exists():
        data.mkdir(parents=True, exist_ok=True)
        train_rows = np.asarray(load_lm1b("train", a.data_dir, mmap=True)[: a.train_sentences])
        np.save(data / "train.npy", wrap_test(train_rows).astype(np.uint16))
        np.save(data / "test.npy", wrap_test(np.asarray(load_lm1b("test", a.data_dir))).astype(np.uint16))
    test = np.load(data / "test.npy")
    print(f"packed blocks: train {len(np.load(data / 'train.npy', mmap_mode='r'))}, test {len(test)}", flush=True)
    teacher = load_frozen_backbone(a.weights, device)

    res = {"note": "pipeline smoke test, one seed, a few thousand steps; not a result",
           "weights": str(Path(a.weights).resolve()), "args": vars(a), "arms": {}}
    for name in a.arms:
        arm, source = ARMS[name]
        cfg = TeacherDraftTrainConfig.from_dict({
            "model": {"arm": arm, "draft_source": source, "rho": a.rho, "mask_id": MASK_ID, "seq_len": 128,
                      "pad_id": None, "backbone": {"vocab_size": VOCAB_SIZE, "hidden_size": 768, "cond_dim": 128,
                                                   "n_blocks": 12, "n_heads": 12, "dropout": 0.1}},
            "init_from": a.weights, "dataset": "lm1b", "data_dir": str(data), "select_best": False,
            "out_dir": str(work / name), "device": str(device), "amp": True, "batch_size": a.batch_size,
            "grad_accum": a.grad_accum, "max_steps": a.steps, "lr": a.lr, "warmup_steps": max(1, a.steps // 10),
            "ema_decay": a.ema_decay, "log_every": 100, "eval_every": max(1, a.steps // 2), "val_blocks": 256,
            "eval_batch_size": a.eval_batch, "final_eval_blocks": 256, "smoke": True})
        kernel = build_kernel(cfg.model, teacher, device)
        entry = {"step0": evaluate(build_model(cfg.model, a.weights).to(device).eval(), kernel, test, a, amp)}
        print(name, "step 0", json.dumps(entry["step0"]["bound"]), flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        report = train(cfg, teacher=teacher)
        entry["train_seconds"] = time.time() - t0
        entry["steps_per_sec_incl_eval"] = a.steps / entry["train_seconds"]
        entry["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None
        entry["history"] = report["history"]
        model, _ = load_teacher_draft(work / name / "final.pt", device)
        entry["final"] = evaluate(model, kernel, test, a, amp)
        if arm == "visible":
            entry["gate_abs_mean"] = float(model.gate.abs().mean())
            entry["gate_mean"] = float(model.gate.mean())
            entry["status_abs_mean"] = float(model.status.abs().mean())
        if hasattr(model, "copy_logit"):
            entry["copy_logit"] = float(model.copy_logit)
        print(name, "final ", json.dumps(entry["final"]["bound"]), flush=True)
        res["arms"][name] = entry
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
