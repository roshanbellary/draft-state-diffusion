"""Training throughput and peak memory of the teacher-draft arms, relative to
the MDLM control. Random weights and random tokens: only the cost is measured.

    python scripts/bench_teacher_draft.py --layout gpt2 --seq-len 1024 --batch-size 32 --steps 30
    python scripts/bench_teacher_draft.py --layout bert --seq-len 128 --batch-size 512 --steps 30

Each step is what ``dsd.train_mdlm.train`` does for one micro-batch: kernel
(two no-gradient teacher passes for the teacher arms), forward, backward,
gradient clipping, AdamW step, EMA update, under bf16 autocast on CUDA.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsd.dit import DiT  # noqa: E402
from dsd.ema import EMA  # noqa: E402
from dsd.mdlm import autocast, make_generator  # noqa: E402
from dsd.teacher_draft import TeacherDraft, TeacherDraftConfig, build_kernel  # noqa: E402

LAYOUTS = {"gpt2": (50258, 50257), "bert": (30522, 103)}
ARMS = [("mdlm", "mdlm", "teacher"), ("uniform_visible", "visible", "uniform"),
        ("teacher_visible", "visible", "teacher"), ("teacher_hidden", "hidden", "teacher")]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", choices=LAYOUTS, default="gpt2")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--rho", type=float, default=0.25)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    device = torch.device(a.device)
    rows, mask = LAYOUTS[a.layout]
    res = {"layout": a.layout, "seq_len": a.seq_len, "batch_size": a.batch_size, "rho": a.rho,
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "arms": {}}
    for name, arm, source in ARMS:
        cfg = TeacherDraftConfig.from_dict({
            "backbone": {"vocab_size": rows, "hidden_size": 768, "cond_dim": 128, "n_blocks": 12, "n_heads": 12,
                         "dropout": 0.1},
            "mask_id": mask, "arm": arm, "draft_source": source, "rho": a.rho, "seq_len": a.seq_len})
        try:
            torch.manual_seed(0)
            model = TeacherDraft(cfg).to(device)
            with torch.no_grad():  # a non-degenerate head, so that the teacher's wrong tokens vary
                model.backbone.output_layer.linear.weight.normal_(std=0.02)
            teacher = DiT(cfg.backbone).to(device)
            teacher.load_state_dict(model.backbone.state_dict())
            kernel = build_kernel(cfg, teacher, device)
            opt = torch.optim.AdamW(model.param_groups(), lr=1e-5)
            ema = EMA(model, 0.9999)
            g = make_generator(0, device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            times = []
            for step in range(a.steps + a.warmup):
                x0 = torch.randint(0, rows - 1, (a.batch_size, a.seq_len), generator=g, device=device)
                x0 = x0 + (x0 >= mask).long()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                with autocast(device, True):
                    loss, _ = model.loss(x0, kernel, g)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ema.update(model)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if step >= a.warmup:
                    times.append(time.time() - t0)
            sec = sum(times) / len(times)
            res["arms"][name] = {"sec_per_step": sec, "steps_per_sec": 1 / sec,
                                 "tokens_per_sec": a.batch_size * a.seq_len / sec,
                                 "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30
                                 if device.type == "cuda" else None, "loss": float(loss)}
        except torch.OutOfMemoryError as e:  # report and go on with the next arm
            res["arms"][name] = {"error": f"out of memory: {str(e)[:120]}"}
        del model, teacher, kernel, opt, ema
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(name, json.dumps(res["arms"][name]), flush=True)
    base = res["arms"]["mdlm"].get("sec_per_step")
    for name, r in res["arms"].items():
        if base and "sec_per_step" in r:
            r["cost_vs_mdlm"] = r["sec_per_step"] / base
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
