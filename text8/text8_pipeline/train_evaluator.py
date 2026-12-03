"""Train the autoregressive text8 evaluator.

    python -m text8_pipeline.train_evaluator --config configs/evaluator.yaml
    python -m text8_pipeline.train_evaluator --config configs/evaluator.yaml --resume
    python -m text8_pipeline.train_evaluator --config configs/evaluator_smoke.yaml

Trains on the train split only (random-offset length-256 crops), evaluates on
fixed validation blocks every ``eval_every`` steps, keeps ``best.pt`` (lowest
validation BPC) and ``last.pt`` (for --resume). At the end the best
checkpoint is scored on the full validation and test blocks and
``report.json`` is written next to it. The test split is never used for
selection.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import yaml

from . import DEFAULT_DATA_DIR, PROJECT_ROOT
from .data import load_blocks, load_split, subsample_blocks
from .evaluator import ARTransformer, EvaluatorConfig, save_checkpoint, score_bpc


@dataclass
class TrainConfig:
    model: EvaluatorConfig = field(default_factory=EvaluatorConfig)
    out_dir: str = "checkpoints/evaluator"
    data_dir: str = str(DEFAULT_DATA_DIR)
    seed: int = 0
    device: str = "auto"  # auto | cpu | cuda
    amp: bool = True  # bf16 autocast, CUDA only
    batch_size: int = 256
    max_steps: int = 200_000
    lr: float = 5e-4
    min_lr_ratio: float = 0.05
    warmup_steps: int = 2_000
    weight_decay: float = 0.03
    betas: tuple = (0.9, 0.98)
    grad_clip: float = 1.0
    log_every: int = 100
    eval_every: int = 2_000
    val_blocks: int = 2_000  # evenly spaced validation blocks used for selection (0 = all)
    eval_batch_size: int = 500
    train_chars: int | None = None  # use only the first K train characters (smoke runs)
    final_eval_blocks: int = 0  # blocks of val/test for the final report (0 = all)
    smoke: bool = False  # marks checkpoints as not-for-results

    @staticmethod
    def from_yaml(path: str | Path) -> "TrainConfig":
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        model = EvaluatorConfig(**raw.pop("model", {}))
        known = {f.name for f in fields(TrainConfig)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        if "betas" in raw:
            raw["betas"] = tuple(raw["betas"])
        return TrainConfig(model=model, **raw)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    t = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def train(cfg: TrainConfig, resume: bool = False, stop_at: int | None = None) -> dict | None:
    """Train (or resume) the evaluator. ``stop_at`` ends the run early at that
    step (a multiple of eval_every, so last.pt is current) without writing the
    final report; continue later with ``resume=True``."""
    device = resolve_device(cfg.device)
    out_dir = _resolve(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    train_ids = load_split("train", cfg.data_dir)
    if cfg.train_chars:
        train_ids = train_ids[: cfg.train_chars]
    train_ids = torch.from_numpy(np.ascontiguousarray(train_ids))
    val_all = load_blocks("val", cfg.data_dir, cfg.model.seq_len)
    val_sel = subsample_blocks(val_all, cfg.val_blocks) if cfg.val_blocks else val_all

    model = ARTransformer(cfg.model).to(device)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=tuple(cfg.betas),
    )
    gen = torch.Generator().manual_seed(cfg.seed)  # crop offsets
    step, best_val, history = 0, float("inf"), []

    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        gen.set_state(ck["crop_generator_state"])
        torch.set_rng_state(ck["torch_rng_state"])
        step, best_val, history = ck["step"], ck["best_val_bpc"], ck["history"]
        print(f"resumed from {last_path} at step {step}")

    cfg_dict = asdict(cfg)
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg_dict, f, indent=2)
    print(f"device={device} params={model.num_params():,} train_chars={len(train_ids):,} "
          f"val_blocks={len(val_sel)} smoke={cfg.smoke}")

    L = cfg.model.seq_len
    offsets = torch.arange(L)
    use_amp = cfg.amp and device.type == "cuda"
    model.train()
    t0, run_loss, run_n = time.time(), 0.0, 0
    end_step = cfg.max_steps if stop_at is None else min(cfg.max_steps, stop_at)
    while step < end_step:
        starts = torch.randint(0, len(train_ids) - L + 1, (cfg.batch_size,), generator=gen)
        x = train_ids[starts[:, None] + offsets].long().to(device, non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss = model.nll_bits(x).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        step += 1
        run_loss += loss.item()
        run_n += 1

        if step % cfg.log_every == 0:
            dt = time.time() - t0
            print(f"step {step:>7d}  train_bpc {run_loss / run_n:.4f}  lr {lr_at(step - 1, cfg):.2e}  "
                  f"{run_n / dt:.2f} it/s", flush=True)
            t0, run_loss, run_n = time.time(), 0.0, 0

        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            val_bpc = float(score_bpc(model, val_sel, cfg.eval_batch_size, device, use_amp).mean())
            model.train()
            history.append({"step": step, "val_bpc": val_bpc})
            is_best = val_bpc < best_val
            best_val = min(best_val, val_bpc)
            print(f"step {step:>7d}  val_bpc {val_bpc:.4f}  best {best_val:.4f}"
                  f"{'  *' if is_best else ''}", flush=True)
            common = dict(step=step, val_bpc=val_bpc, train_cfg=cfg_dict)
            if is_best:
                save_checkpoint(best_path, model, **common)
            save_checkpoint(
                last_path, model, optimizer=opt.state_dict(), best_val_bpc=best_val,
                history=history, crop_generator_state=gen.get_state(),
                torch_rng_state=torch.get_rng_state(), **common,
            )
            t0 = time.time()

    if step < cfg.max_steps:
        print(f"stopped at step {step} < max_steps {cfg.max_steps}; rerun with --resume to continue")
        return None

    # final report from the selected (best-validation) checkpoint
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    test_all = load_blocks("test", cfg.data_dir, L)
    n_final = cfg.final_eval_blocks
    val_f = subsample_blocks(val_all, n_final) if n_final else val_all
    test_f = subsample_blocks(test_all, n_final) if n_final else test_all
    report = {
        "smoke": cfg.smoke,
        "selected_step": best["step"],
        "selection_val_bpc": best["val_bpc"],
        "selection_val_blocks": int(len(val_sel)),
        "val_bpc": float(score_bpc(model, val_f, cfg.eval_batch_size, device, use_amp).mean()),
        "val_blocks": int(len(val_f)),
        "test_bpc": float(score_bpc(model, test_f, cfg.eval_batch_size, device, use_amp).mean()),
        "test_blocks": int(len(test_f)),
        "num_params": model.num_params(),
        "history": history,
        "train_cfg": cfg_dict,
        "torch": torch.__version__,
        "device": str(device),
    }
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"selected step {report['selected_step']}: val_bpc {report['val_bpc']:.4f} "
          f"test_bpc {report['test_bpc']:.4f} -> {out_dir / 'report.json'}")
    return report


def main(argv=None) -> dict | None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true", help="continue from <out_dir>/last.pt if present")
    p.add_argument("--seed", type=int, default=None, help="override config seed")
    p.add_argument("--out-dir", default=None, help="override config out_dir")
    p.add_argument("--max-steps", type=int, default=None, help="override config max_steps")
    p.add_argument("--stop-at", type=int, default=None,
                   help="stop early at this step (multiple of eval_every); continue with --resume")
    args = p.parse_args(argv)
    cfg = TrainConfig.from_yaml(args.config)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    return train(cfg, resume=args.resume, stop_at=args.stop_at)


if __name__ == "__main__":
    main()
