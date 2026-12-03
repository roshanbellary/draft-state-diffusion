"""Likelihood bounds of every DNA / codon checkpoint with one estimator, several noise seeds.

    python scripts/bio_bounds.py --modality dna --out results/bio/reports/bounds_dna.json

Why: the training reports are not comparable between stages. ``dsd.train_mdlm`` estimates the MDLM
NELBO with diffusion times on [sampling_eps, 1] (1e-3), ``dsd.train_teacher_draft`` on (0, 1]. The
(0, 1e-3) part adds little in expectation but a heavy tail (a rare masked token at tiny t carries
weight 1/t), so one fixed noise seed can sit ~0.01-0.02 bits/token off: the same stage-1 DNA
checkpoint scores 1.5912 with the first estimator and 1.6145 / 1.6051 / 1.5996 with the second
(seeds 0 / 1 / 2). Here every checkpoint is scored by ``teacher_draft.estimate_bound`` (the arms'
estimator; the stage-1 MDLM wrapped as the ``mdlm`` arm), under both time ranges, mean and sd over
``--seeds``, on evenly spaced valid and test rows. The draft-state arms use their own teacher
kernel (the stage-1 MDLM) for the credit, as in training.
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

from dsd import _paths  # noqa: E402,F401
from dsd import codon_data, dna_data  # noqa: E402
from dsd.dit import DiTConfig  # noqa: E402
from dsd.teacher_draft import (TeacherDraft, TeacherDraftConfig, build_kernel, estimate_bound,  # noqa: E402
                               load_backbone_into, load_teacher_draft)

from text8_pipeline.data import subsample_blocks  # noqa: E402

LOADERS = {"dna": dna_data.load_dna, "codon": codon_data.load_codon}
RUNS = (("mdlm_stage1", "mdlm_{m}/best.pt"), ("mdlm_control", "td_{m}_mdlm_control/final.pt"),
        ("teacher_visible_rho050", "td_{m}_teacher_visible_rho050/final.pt"),
        ("teacher_hidden_rho050", "td_{m}_teacher_hidden_rho050/final.pt"))


def stage1_as_arm(path: str, device) -> TeacherDraft:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    mc = raw["model_cfg"]
    bb = mc["backbone"] if isinstance(mc["backbone"], dict) else mc["backbone"].__dict__
    cfg = TeacherDraftConfig(backbone=DiTConfig(**bb), mask_id=int(mc["num_classes"]), arm="mdlm",
                             seq_len=int(mc["seq_len"]), pad_id=None)
    m = TeacherDraft(cfg)
    load_backbone_into(m.backbone, {"path": path, "use_ema": True})
    return m.to(device).eval()


def truncated(model: TeacherDraft, eps: float = 1e-3):
    """Patch the model's evaluation times to stratified [eps, 1] (MDLM's convention)."""
    def sample_eval_t(n, generator=None, device=None):
        device = model.device if device is None else device
        u = (torch.rand(n, generator=generator, device=device) + torch.arange(n, device=device)) / n
        return (1 - eps) * u + eps
    model.sample_eval_t = sample_eval_t
    return model


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", required=True, choices=sorted(LOADERS))
    p.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--data-dir", default=None)
    p.add_argument("--rows", type=int, default=2048, help="evenly spaced rows per split (0 = all)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(a.data_dir) if a.data_dir else ROOT / "data" / a.modality
    splits = {s: np.asarray(LOADERS[a.modality](s, data_dir)) for s in ("valid", "test")}
    splits = {s: subsample_blocks(v, a.rows) if a.rows else v for s, v in splits.items()}
    stage1 = str(Path(a.ckpt_dir) / f"mdlm_{a.modality}" / "best.pt")
    out = {"modality": a.modality, "rows": {s: int(len(v)) for s, v in splits.items()}, "seeds": a.seeds,
           "unit": "bits per token (DNA: per bp; codons: per token incl. BOS/EOS/PAD)", "runs": {}}
    for name, rel in RUNS:
        path = Path(a.ckpt_dir) / rel.format(m=a.modality)
        if not path.exists():
            print(f"skip {name}: {path} missing", flush=True)
            continue
        if name == "mdlm_stage1":
            model = stage1_as_arm(str(path), dev)
        else:
            model, _ = load_teacher_draft(str(path), dev)
        kernel = build_kernel(model.cfg, {"path": stage1, "use_ema": True}, dev) if model.cfg.arm != "mdlm" else None
        res = {}
        for rng_name, patch in (("t_in_0_1", False), ("t_in_1e-3_1", True)):
            if patch:
                truncated(model)
            for split, blocks in splits.items():
                vals = [estimate_bound(model, kernel, blocks, a.batch, s, 1, dev.type == "cuda")["nelbo_bits"]
                        for s in a.seeds]
                res[f"{split}_{rng_name}"] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals)),
                                              "per_seed": [round(v, 5) for v in vals]}
        out["runs"][name] = res
        print(name, {k: round(v["mean"], 4) for k, v in res.items()}, flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
