#!/usr/bin/env python
"""Correction diagnostics of a fine-tuned teacher-draft arm on OpenWebText validation blocks.

    python scripts/diag_td_owt.py --ckpt checkpoints/td_owt_r1_teacher_visible/final.pt --name td-teacher-visible

For held-out text the truth is known, so every review is a repair (W->C), a
damage (C->W), a kept correct draft or a missed wrong one
(``dsd/draft_diagnostics.py``). Reported per forward time t (at time t a
fraction (1 - t)^2 of the positions is final context, 2 t (1 - t) are drafts
and t^2 are masks) and pooled:

    kernel         drafts from the arm's training kernel
    self           the model's own one-call proposals for the draft positions
    *_argmax       the review takes its most likely token instead of sampling
    self_final10   self drafts, with 10% of the final context replaced by wrong
                   tokens (uniform), which never happens in training

``wrong_draft`` of the ``self`` rows is the error rate of the model's own
drafts against the truth as a function of how masked the context is: the
quantity to compare with the wrong-draft rate the review saw in training.
Writes ``results/owt_diag/<name>.json``.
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

from dsd.draft_diagnostics import correction_diagnostics  # noqa: E402
from dsd.owt_data import load_owt  # noqa: E402
from dsd.teacher_draft import build_kernel, load_teacher_draft  # noqa: E402

KEEP = ("reviewed", "wrong_draft", "w2c", "c2w", "net_repair", "wrong_final")


def row(r: dict) -> dict:
    out = {k: r[k] for k in KEEP}
    out["per_time"] = {str(t): {k: v[k] for k in KEEP} for t, v in r["per_time"].items()}
    return out


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="final.pt of a visible / hidden arm")
    p.add_argument("--name", required=True)
    p.add_argument("--teacher", default=str(ROOT / "checkpoints" / "mdlm_owt_official" / "model.safetensors"))
    p.add_argument("--data-dir", default=str(ROOT / "data" / "owt"))
    p.add_argument("--blocks", type=int, default=512)
    p.add_argument("--offset", type=int, default=20000, help="first validation block (away from the monitor subset)")
    p.add_argument("--times", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.75, 0.9, 0.97])
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", default=str(ROOT / "results" / "owt_diag"))
    a = p.parse_args(argv)

    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if a.device == "auto" else a.device))
    amp = device.type == "cuda"
    model, meta = load_teacher_draft(a.ckpt, device)
    cfg = model.cfg
    kernel = build_kernel(cfg, a.teacher, device)
    blocks = load_owt("valid", a.data_dir)[a.offset: a.offset + a.blocks]
    kw = dict(times=tuple(a.times), batch_size=a.batch, seed=a.seed, amp=amp)
    t0 = time.time()
    res = {"name": a.name, "ckpt": str(a.ckpt), "step": meta.get("step"), "arm": cfg.arm,
           "draft_source": cfg.draft_source, "rho": cfg.rho, "rho_dist": cfg.rho_dist,
           "blocks": int(len(blocks)), "offset": a.offset, "times": list(a.times), "seed": a.seed,
           "stage_fractions": {str(t): {"final": (1 - t) ** 2, "draft": 2 * t * (1 - t), "mask": t * t} for t in a.times},
           "learned": {k: float(getattr(model, k).float().mean()) for k in ("gate", "copy_logit") if hasattr(model, k)},
           "rows": {}}
    spec = {"kernel": dict(drafts="kernel"), "kernel_argmax": dict(drafts="kernel", decide="argmax"),
            "self": dict(drafts="self"), "self_argmax": dict(drafts="self", decide="argmax"),
            "self_final10": dict(drafts="self", final_error_rate=0.1)}
    for key, opt in spec.items():
        res["rows"][key] = row(correction_diagnostics(model, blocks, kernel, **opt, **kw))
        r = res["rows"][key]
        print(f"{a.name} {key:14s} wrong_draft {r['wrong_draft']:.3f} w2c {r['w2c']:.3f} c2w {r['c2w']:.3f} "
              f"net {r['net_repair']:+.3f} wrong_final {r['wrong_final']:.3f}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {out / (a.name + '.json')} in {res['seconds']} s")
    return res


if __name__ == "__main__":
    main()
