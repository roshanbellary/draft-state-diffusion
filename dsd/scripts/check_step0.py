"""Step-0 check of the teacher-draft model on real MDLM weights.

    python scripts/check_step0.py --weights checkpoints/mdlm_lm1b_emoe_baseline/model.safetensors \
        --data-dir data/lm1b [--blocks 256] [--device cpu]

Loads an upstream-layout LM1B MDLM checkpoint twice: with the reference
loader of ``scripts/eval_mdlm_lm1b.py`` and as the backbone of
``dsd.teacher_draft`` models. Reports

1. the largest difference between the visible model's outputs (gate = 0) and
   the reference MDLM's on the same sentences with drafts shown as masks
   (expected: exactly 0), and the same for the hidden model against the
   reference applied to the ids with drafts shown as tokens;
2. the step-0 bound of each arm on wrapped test blocks, next to the MDLM
   NELBO of the same weights: how far the starting point is from MDLM.

MERGE NOTE: the reference loader moves to ``dsd/dsd/upstream_ckpt.py`` in
Stream A; switch the import when the branches are merged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dsd.lm1b_data import VOCAB_SIZE, load_lm1b  # noqa: E402
from dsd.mdlm import make_generator  # noqa: E402
from dsd.teacher_draft import (DRAFT, FINAL, MASK, TeacherDraftConfig, build_kernel, build_model,  # noqa: E402
                               estimate_bound, load_frozen_backbone)
from eval_mdlm_lm1b import MASK_ID, load_model, wrap_test  # noqa: E402


def config(arm: str, source: str, rho: float, pad_id) -> TeacherDraftConfig:
    return TeacherDraftConfig.from_dict({
        "backbone": {"vocab_size": VOCAB_SIZE, "hidden_size": 768, "cond_dim": 128, "n_blocks": 12,
                     "n_heads": 12, "dropout": 0.1},
        "mask_id": MASK_ID, "arm": arm, "draft_source": source, "rho": rho, "seq_len": 128, "pad_id": pad_id})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--data-dir", default=str(ROOT / "data" / "lm1b"))
    p.add_argument("--blocks", type=int, default=256, help="wrapped test blocks for the step-0 bound")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--bound-mc", type=int, default=2)
    p.add_argument("--rho", type=float, default=0.25)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    device = torch.device(a.device)
    amp = device.type == "cuda"

    test = np.asarray(load_lm1b("test", a.data_dir, mmap=True))
    wrapped = wrap_test(test[:20000])[: a.blocks]
    ref = load_model(a.weights, device)
    res = {"weights": str(Path(a.weights).resolve()), "rho": a.rho, "blocks": int(len(wrapped))}

    # 1. output equivalence
    x0 = torch.from_numpy(wrapped[:8]).to(device)
    g = make_generator(0, device)
    d = torch.randint(1000, 20000, x0.shape, generator=g, device=device)
    for arm in ("visible", "hidden"):
        model = build_model(config(arm, "uniform", a.rho, None), a.weights).eval().to(device)
        stage = model.q_stage(x0.shape, torch.full((len(x0),), 0.5, device=device), make_generator(1, device))
        values = torch.where(stage == DRAFT, d, x0)
        with torch.no_grad():
            out = model.logits(values, stage, torch.zeros(len(x0), device=device))
            shown = torch.where(stage == FINAL, x0, MASK_ID) if arm == "visible" else \
                torch.where(stage == MASK, MASK_ID, values)
            want = ref.backbone(shown, torch.zeros(len(x0), device=device))
        want[..., MASK_ID] = float("-inf")
        finite = torch.isfinite(want)
        res[f"{arm}_max_abs_logit_diff"] = float((out[finite] - want[finite]).abs().max())
        res[f"{arm}_bit_identical"] = bool(torch.equal(out, want))
        res[f"{arm}_positions"] = {"mask": int((stage == MASK).sum()), "draft": int((stage == DRAFT).sum()),
                                   "final": int((stage == FINAL).sum())}
        res[f"{arm}_new_params"] = model.num_params() - sum(q.numel() for q in ref.parameters())
        del model

    # 2. step-0 bounds
    teacher = load_frozen_backbone(a.weights, device)
    bounds = {}
    for name, arm, source in (("mdlm", "mdlm", "teacher"), ("teacher_visible", "visible", "teacher"),
                              ("teacher_hidden", "hidden", "teacher"), ("uniform_visible", "visible", "uniform")):
        cfg = config(arm, source, a.rho, None)
        model = build_model(cfg, a.weights).eval().to(device)
        kernel = build_kernel(cfg, teacher, device)
        r = estimate_bound(model, kernel, wrapped, a.batch_size, seed=0, n_mc=a.bound_mc, amp=amp)
        bounds[name] = r
        print(f"{name:16s} B {r['nelbo_nats']:.4f} nats/token (ppl {r['ppl']:.2f})  propose "
              f"{r['mask_term_nats']:.4f}  review {r['draft_term_nats']:.4f}  credit {r['credit_nats']:.4f}",
              flush=True)
        del model
    res["step0_bounds_wrapped_test"] = bounds
    print(json.dumps({k: v for k, v in res.items() if k != "step0_bounds_wrapped_test"}, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
