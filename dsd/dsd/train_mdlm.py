"""Train MDLM on text8.

    python -m dsd.train_mdlm --config configs/mdlm_text8.yaml
    python -m dsd.train_mdlm --config configs/mdlm_text8.yaml --resume
    python -m dsd.train_mdlm --config configs/mdlm_smoke.yaml      # CPU smoke run

Trains on the train split only, evaluates the EMA weights' NELBO on fixed
validation blocks every ``eval_every`` steps, and keeps ``best.pt`` (lowest
validation NELBO; model + EMA weights) and ``last.pt`` (adds optimizer and
RNG state for ``--resume``). At the end the best checkpoint is scored on the
validation and test blocks and ``report.json`` is written. The test split is
never used for selection.

Data come from ``text8/`` (``text8_pipeline.data``): the ``.npy`` splits and
the block helpers are imported from there.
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

from . import PROJECT_ROOT, _paths, tracking  # noqa: F401  (_paths puts text8/ on sys.path)
from .data_sources import SOURCES, make_source
from .ema import EMA
from .mdlm import LN2, MDLM, MDLMConfig, autocast, estimate_nelbo_bpc, make_generator, save_checkpoint

from text8_pipeline import DEFAULT_DATA_DIR  # noqa: E402
from text8_pipeline.data import load_blocks, subsample_blocks  # noqa: E402,F401  (load_blocks: tests)


@dataclass
class TrainConfig:
    model: MDLMConfig = field(default_factory=MDLMConfig)
    out_dir: str = "checkpoints/mdlm_text8"  # relative paths resolve against dsd/
    data_dir: str = str(DEFAULT_DATA_DIR)
    seed: int = 0
    device: str = "auto"  # auto | cpu | cuda
    amp: bool = True  # bf16 autocast, CUDA only
    batch_size: int = 512
    # micro-batches per optimizer step; the effective batch is batch_size * grad_accum.
    # Each micro-batch is drawn and noised separately and their mean loss is optimized.
    grad_accum: int = 1
    max_steps: int = 1_000_000
    lr: float = 3e-4
    lr_schedule: str = "constant"  # after warmup: constant | cosine
    min_lr_ratio: float = 0.0  # floor of the cosine schedule, as a fraction of lr
    warmup_steps: int = 2_500
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.999)
    adam_eps: float = 1e-8
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    random_offset: bool = True  # crops at random offsets; False = random aligned blocks
    log_every: int = 100
    eval_every: int = 10_000
    save_every: int = 0  # also refresh last.pt every this many steps (0 = only at evals)
    val_blocks: int = 2_000  # evenly spaced validation blocks used for selection (0 = all)
    val_seed: int = 0  # the validation noise is the same at every evaluation
    val_mc: int = 1  # (t, mask) draws per validation block
    eval_batch_size: int = 500
    train_chars: int | None = None  # use only the first K train characters (smoke runs)
    final_eval_blocks: int = 0  # blocks of val/test for the final report (0 = all)
    final_eval_mc: int = 1
    smoke: bool = False  # marks checkpoints as not-for-results
    dataset: str = "text8"  # text8 | lm1b | owt (see dsd/data_sources.py)
    train_examples: int | None = None  # lm1b / owt: use only the first K train rows (smoke runs)
    # True: best.pt = lowest monitored value, final report from it (text8, val split).
    # False: no selection; final.pt = EMA weights at the last step (lm1b, whose only
    # held-out split is test, so test must not pick the checkpoint).
    select_best: bool = True

    def __post_init__(self):
        if self.dataset not in SOURCES:
            raise ValueError(f"dataset must be one of {sorted(SOURCES)} (see dsd/data_sources.py)")
        if self.grad_accum < 1:
            raise ValueError("grad_accum must be at least 1")
        if self.dataset == "lm1b" and self.select_best:
            raise ValueError("lm1b has no validation split; select_best must be false (never select on test)")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule must be 'constant' or 'cosine'")
        if self.save_every and self.eval_every % self.save_every:
            raise ValueError("save_every must divide eval_every")

    @staticmethod
    def from_dict(raw: dict) -> "TrainConfig":
        raw = dict(raw)
        model = MDLMConfig.from_dict(raw.pop("model", None) or {})
        unknown = set(raw) - {f.name for f in fields(TrainConfig)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        if "betas" in raw:
            raw["betas"] = tuple(raw["betas"])
        return TrainConfig(model=model, **raw)

    @staticmethod
    def from_yaml(path: str | Path) -> "TrainConfig":
        with open(path) as f:
            return TrainConfig.from_dict(yaml.safe_load(f) or {})


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Learning rate of update number ``step`` (0-based)."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if cfg.lr_schedule == "constant":
        return cfg.lr
    t = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _rng_state(device: torch.device, data_gen, noise_gen) -> dict:
    return {
        "data_generator": data_gen.get_state(),
        "noise_generator": noise_gen.get_state(),
        "torch": torch.get_rng_state(),  # dropout on CPU
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,  # dropout on GPU
    }


def _mdlm_loss(model, x0, generator, step):
    return model.loss(x0, generator), {}


def _mdlm_eval(model, blocks, cfg, use_amp, n_mc):
    return float(estimate_nelbo_bpc(model, blocks, cfg.eval_batch_size, cfg.val_seed, n_mc, use_amp).mean()), {}


def train(cfg: TrainConfig, resume: bool = False, stop_at: int | None = None, *,
          model_cls=MDLM, loss_fn=_mdlm_loss, eval_fn=_mdlm_eval,
          loss_name: str = "train_nelbo_bpc", report_extra: dict | None = None) -> dict | None:
    """Train (or resume) MDLM. ``stop_at`` ends the run early at that step,
    writes last.pt and skips the final report; continue later with
    ``resume=True``.

    The keyword-only arguments let another objective on the same kind of
    model reuse this loop (``dsd.train_proseco``); the defaults are MDLM.

    model_cls     ``model_cls(cfg.model)`` builds the model
    loss_fn       ``(model, x0, generator, step) -> (loss, terms)``; ``loss`` is
                  the scalar that is optimized (nats), ``terms`` a dict of
                  scalars that are averaged and appended to the log line
    eval_fn       ``(model, blocks, cfg, use_amp, n_mc) -> (value, extras)``;
                  ``value`` (lower is better) selects best.pt and is stored as
                  ``val_nelbo_bpc``; ``extras`` is merged into the history entry
    loss_name     label of the optimized loss in the log line
    report_extra  merged into report.json
    """
    device = resolve_device(cfg.device)
    out_dir = _resolve(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    source = make_source(cfg)
    val_all = source.blocks(source.monitor_split)
    val_sel = subsample_blocks(val_all, cfg.val_blocks) if cfg.val_blocks else val_all

    model = model_cls(cfg.model).to(device)
    ema = EMA(model, cfg.ema_decay)
    # A model may split its parameters into groups with an ``lr_mult`` each
    # (``param_groups()``); the schedule's rate is multiplied by it per group.
    params = model.param_groups() if hasattr(model, "param_groups") else model.parameters()
    opt = torch.optim.AdamW(params, lr=cfg.lr, betas=tuple(cfg.betas),
                            eps=cfg.adam_eps, weight_decay=cfg.weight_decay)
    data_gen = make_generator(cfg.seed, "cpu")  # crop positions
    noise_gen = make_generator(cfg.seed + 1, device)  # diffusion times and masks
    step, best_val, history, resumed = 0, float("inf"), [], False

    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        data_gen.set_state(ck["rng"]["data_generator"])
        noise_gen.set_state(ck["rng"]["noise_generator"])
        torch.set_rng_state(ck["rng"]["torch"])
        if device.type == "cuda" and ck["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(ck["rng"]["cuda"], device)
        step, best_val, history = ck["step"], ck["best_val_bpc"], ck["history"]
        resumed = True
        print(f"resumed from {last_path} at step {step}")

    cfg_dict = asdict(cfg)
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg_dict, f, indent=2)
    print(f"device={device} params={model.num_params():,} {source.describe()} "
          f"val_blocks={len(val_sel)} (monitor split: {source.monitor_split}) smoke={cfg.smoke}", flush=True)

    # Weights & Biases, only if WANDB_PROJECT is set (see dsd/tracking.py)
    tracker = tracking.start(out_dir, {**cfg_dict, "num_params": model.num_params(),
                                       "monitor_split": source.monitor_split, "loss_name": loss_name,
                                       **(report_extra or {})},
                             name=out_dir.name, resumed=resumed, keep_id=True)

    use_amp = cfg.amp and device.type == "cuda"
    model.train()
    t0, run_loss, run_n, run_terms = time.time(), 0.0, 0, {}
    end_step = cfg.max_steps if stop_at is None else min(cfg.max_steps, stop_at)

    def save_last(val_bpc):
        save_checkpoint(
            last_path, model, ema, optimizer=opt.state_dict(), step=step, val_bpc=val_bpc,
            best_val_bpc=best_val, history=history, train_cfg=cfg_dict,
            rng=_rng_state(device, data_gen, noise_gen),
        )

    while step < end_step:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg) * g.get("lr_mult", 1.0)
        opt.zero_grad(set_to_none=True)
        step_loss, terms = 0.0, {}
        for _ in range(cfg.grad_accum):
            x0 = source.train_batch(cfg.batch_size, data_gen).to(device, non_blocking=True)
            with autocast(device, use_amp):
                loss, micro_terms = loss_fn(model, x0, noise_gen, step)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss {loss.item()} at step {step}")
            (loss / cfg.grad_accum).backward()
            step_loss += loss.item() / cfg.grad_accum
            for k, v in micro_terms.items():
                terms[k] = terms.get(k, 0.0) + float(v) / cfg.grad_accum
        if cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        ema.update(model)
        step += 1
        run_loss += step_loss
        run_n += 1
        for k, v in terms.items():
            run_terms[k] = run_terms.get(k, 0.0) + float(v)

        if step % cfg.log_every == 0:
            dt = time.time() - t0
            extra = "".join(f"{k} {v / run_n:.4f}  " for k, v in run_terms.items())
            print(f"step {step:>7d}  {loss_name} {run_loss / run_n / LN2:.4f}  {extra}"
                  f"lr {lr_at(step - 1, cfg):.2e}  {run_n / dt:.2f} it/s", flush=True)
            tracker.log({f"train/{loss_name}": run_loss / run_n / LN2,
                         **{f"train/{k}": v / run_n for k, v in run_terms.items()},
                         "train/lr": lr_at(step - 1, cfg), "train/it_per_s": run_n / dt}, step)
            t0, run_loss, run_n, run_terms = time.time(), 0.0, 0, {}

        is_eval = step % cfg.eval_every == 0 or step == cfg.max_steps
        if is_eval:
            with ema.average_parameters(model):
                val_bpc, val_extra = eval_fn(model, val_sel, cfg, use_amp, cfg.val_mc)
                is_best = val_bpc < best_val
                best_val = min(best_val, val_bpc)
                history.append({"step": step, "val_nelbo_bpc": val_bpc, **val_extra})
                tracker.log({"monitor/nelbo_bpc": val_bpc, **tracking.scalars(val_extra, "monitor/")}, step)
                if cfg.select_best:
                    print(f"step {step:>7d}  val_nelbo_bpc(ema) {val_bpc:.4f}  best {best_val:.4f}"
                          f"{'  *' if is_best else ''}", flush=True)
                else:
                    print(f"step {step:>7d}  monitor_{source.monitor_split}_nelbo(ema) {val_bpc:.4f}"
                          "  (monitor only, no selection)", flush=True)
            if is_best and cfg.select_best:
                save_checkpoint(best_path, model, ema, step=step, val_bpc=val_bpc, train_cfg=cfg_dict)
            save_last(val_bpc)
            t0 = time.time()
        elif cfg.save_every and step % cfg.save_every == 0:
            save_last(history[-1]["val_nelbo_bpc"] if history else None)

    if step < cfg.max_steps:
        save_last(history[-1]["val_nelbo_bpc"] if history else None)
        print(f"stopped at step {step} < max_steps {cfg.max_steps}; rerun with --resume to continue")
        tracker.finish()
        return None

    if cfg.select_best:
        # final report from the selected (best validation NELBO) checkpoint, EMA weights
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best["model"])
        ema.load_state_dict(best["ema"])
        selected_step, selected_val = best["step"], best["val_bpc"]
    else:
        # no selection: the EMA weights at the last step
        final_val = history[-1]["val_nelbo_bpc"] if history else None
        save_checkpoint(out_dir / "final.pt", model, ema, step=step, val_bpc=final_val, train_cfg=cfg_dict)
        selected_step, selected_val = step, final_val
    ema.copy_to(model)
    n_final = cfg.final_eval_blocks
    final_blocks = {}
    for split in source.report_splits:
        b = val_all if split == "val" and source.monitor_split == "val" else source.blocks(split)
        final_blocks[split] = subsample_blocks(b, n_final) if n_final else b

    final_extra = {}

    def final(blocks, split):
        value, extra = eval_fn(model, blocks, cfg, use_amp, cfg.final_eval_mc)
        if extra:
            final_extra[f"{split}_extra"] = extra
        return value

    report = {
        "smoke": cfg.smoke,
        "dataset": cfg.dataset,
        "weights": "ema",
        "selection": "best_monitored" if cfg.select_best else "final_step",
        "monitor_split": source.monitor_split,
        "selected_step": selected_step,
        "selection_val_nelbo_bpc": selected_val,
        "selection_val_blocks": int(len(val_sel)),
    }
    for split, blocks in final_blocks.items():
        report[f"{split}_nelbo_bpc"] = final(blocks, split)
        report[f"{split}_blocks"] = int(len(blocks))
    report |= {
        "nelbo_mc_per_block": cfg.final_eval_mc,
        "num_params": model.num_params(),
        "history": history,
        "train_cfg": cfg_dict,
        "torch": torch.__version__,
        "device": str(device),
        **final_extra,
        **(report_extra or {}),
    }
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    scores = " ".join(f"{s}_nelbo_bpc {report[f'{s}_nelbo_bpc']:.4f}" for s in final_blocks)
    print(f"selected step {report['selected_step']}: {scores} -> {out_dir / 'report.json'}")
    tracking.log_report(tracker, report)
    tracker.finish()
    return report


def main(argv=None, *, config_cls=TrainConfig, train_fn=train, description=__doc__) -> dict | None:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true", help="continue from <out_dir>/last.pt if present")
    p.add_argument("--seed", type=int, default=None, help="override config seed")
    p.add_argument("--out-dir", default=None, help="override config out_dir")
    p.add_argument("--max-steps", type=int, default=None, help="override config max_steps")
    p.add_argument("--data-dir", default=None, help="override config data_dir")
    p.add_argument("--stop-at", type=int, default=None,
                   help="stop early at this step and write last.pt; continue with --resume")
    args = p.parse_args(argv)
    cfg = config_cls.from_yaml(args.config)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    return train_fn(cfg, resume=args.resume, stop_at=args.stop_at)


if __name__ == "__main__":
    main()
