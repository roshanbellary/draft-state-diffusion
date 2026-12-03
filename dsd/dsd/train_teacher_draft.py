"""Fine-tune an MDLM checkpoint as a draft-state model, or as the matched MDLM control.

    python -m dsd.train_teacher_draft --config configs/td_owt_teacher_visible.yaml
    python -m dsd.train_teacher_draft --config configs/td_owt_teacher_hidden.yaml
    python -m dsd.train_teacher_draft --config configs/td_owt_uniform_visible.yaml
    python -m dsd.train_teacher_draft --config configs/td_owt_mdlm_control.yaml
    python -m dsd.train_teacher_draft --config configs/td_smoke.yaml      # CPU smoke
    ... --init-from <mdlm checkpoint> [--teacher <mdlm checkpoint>]       # override the config's paths

The loop is ``dsd.train_mdlm.train`` (data, seeding, AdamW, EMA, bf16,
checkpoints, ``--resume``, Weights & Biases). The four arms differ only in
``model.arm`` / ``model.draft_source``; see ``dsd/teacher_draft.py`` and
``docs/teacher_draft.md``.

Config keys beyond ``dsd.train_mdlm.TrainConfig``:

    init_from     source MDLM checkpoint the backbone starts from: a path or
                  {path, use_ema}. Omit only for from-scratch smoke runs.
    teacher       frozen teacher of the draft kernel: a path or
                  {path, use_ema, n_heads}. Defaults to ``init_from``.
    kernel_chunk  positions decoded per teacher-head chunk
    grad_accum    (TrainConfig) micro-batches per optimizer step

``model.process: copy`` (with ``model.renoise_g``) trains the copy process of
``dsd/teacher_draft.py``: no kernel and no teacher are built, ``credit`` is
zero, ``bound_bits`` equals the loss, and ``wrong_frac`` is the fraction of
drafts that show a token other than the true one.

Logged per step: ``train_uncorrected_bits`` (the optimized loss; for the MDLM
control it is the MDLM NELBO), ``mask_term`` / ``draft_term`` / ``credit``
(nats per token), ``bound_bits`` (uncorrected - credit) and ``wrong_frac``.
The monitored value (stored as ``val_nelbo_bpc`` by the generic loop) is the
corrected bound B in bits per token.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from . import train_mdlm
from .teacher_draft import TeacherDraftConfig, build_kernel, build_model, estimate_bound
from .train_mdlm import TrainConfig, _resolve


@dataclass
class TeacherDraftTrainConfig(TrainConfig):
    model: TeacherDraftConfig = field(default_factory=TeacherDraftConfig)
    out_dir: str = "checkpoints/teacher_draft"
    init_from: dict | str | None = None
    teacher: dict | str | None = None
    kernel_chunk: int = 4096

    @staticmethod
    def from_dict(raw: dict) -> "TeacherDraftTrainConfig":
        raw = dict(raw)
        model = TeacherDraftConfig.from_dict(raw.pop("model", None) or {})
        unknown = set(raw) - {f.name for f in fields(TeacherDraftTrainConfig)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        if "betas" in raw:
            raw["betas"] = tuple(raw["betas"])
        return TeacherDraftTrainConfig(model=model, **raw)

    @staticmethod
    def from_yaml(path: str | Path) -> "TeacherDraftTrainConfig":
        with open(path) as f:
            return TeacherDraftTrainConfig.from_dict(yaml.safe_load(f) or {})


def resolve_spec(spec):
    """Checkpoint spec with its path resolved against ``dsd/`` (None stays None)."""
    if spec is None:
        return None
    spec = {"path": spec} if isinstance(spec, (str, Path)) else dict(spec)
    spec["path"] = str(_resolve(str(spec["path"])))
    return spec


def teacher_spec(cfg: TeacherDraftTrainConfig):
    return resolve_spec(cfg.teacher if cfg.teacher is not None else cfg.init_from)


def train(cfg: TeacherDraftTrainConfig, resume: bool = False, stop_at: int | None = None, *,
          teacher=None) -> dict | None:
    """``teacher`` may be an already loaded frozen DiT (tests); otherwise it
    is read from ``cfg.teacher`` or ``cfg.init_from``."""
    m = cfg.model
    copy = m.process == "copy"  # no draft kernel, hence no teacher and no credit
    needs_teacher = m.arm != "mdlm" and m.draft_source == "teacher" and not copy
    if needs_teacher and teacher is None and teacher_spec(cfg) is None:
        raise ValueError("draft_source = teacher needs `teacher` or `init_from`")
    kernels = {}

    def kernel_for(model):
        key = str(model.device)
        if key not in kernels:
            kernels[key] = None if copy else build_kernel(
                m, teacher if teacher is not None else teacher_spec(cfg), model.device, cfg.kernel_chunk)
        return kernels[key]

    def loss_fn(model, x0, generator, step):
        return model.loss(x0, kernel_for(model), generator)

    def eval_fn(model, blocks, tcfg, use_amp, n_mc):
        r = estimate_bound(model, kernel_for(model), blocks, tcfg.eval_batch_size, tcfg.val_seed, n_mc, use_amp)
        return r["nelbo_bits"], {k: r[k] for k in ("ppl", "uncorrected_nats", "mask_term_nats",
                                                   "draft_term_nats", "credit_nats", "tokens")}

    return train_mdlm.train(
        cfg, resume=resume, stop_at=stop_at,
        model_cls=lambda mcfg: build_model(mcfg, resolve_spec(cfg.init_from)),
        loss_fn=loss_fn, eval_fn=eval_fn, loss_name="train_uncorrected_bits",
        report_extra={
            "kind": "teacher_draft", "arm": m.arm,
            "process": None if m.arm == "mdlm" else m.process,
            "renoise_g": m.renoise_g if copy else None,
            "draft_source": None if m.arm == "mdlm" or copy else m.draft_source,
            "rho": None if m.arm == "mdlm" or copy else m.rho,
            "rho_dist": None if m.arm == "mdlm" or copy else m.rho_dist,
            "effective_batch": cfg.batch_size * cfg.grad_accum,
            "note": "*_nelbo_bpc hold the corrected bound B in bits per non-pad token "
                    "(the MDLM NELBO for arm = mdlm); PPL and the term split are in *_extra.",
        })


def main(argv=None) -> dict | None:
    """The options of ``dsd.train_mdlm`` plus ``--init-from`` / ``--teacher``,
    which replace the checkpoint paths of the config."""
    import argparse

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--init-from", default=None)
    pre.add_argument("--teacher", default=None)
    extra, rest = pre.parse_known_args(argv)

    class Config(TeacherDraftTrainConfig):
        @staticmethod
        def from_yaml(path):
            cfg = TeacherDraftTrainConfig.from_yaml(path)
            for name, value in (("init_from", extra.init_from), ("teacher", extra.teacher)):
                if value is not None:
                    old = getattr(cfg, name)
                    setattr(cfg, name, {**old, "path": value} if isinstance(old, dict) else value)
            return cfg

    return train_mdlm.main(rest, config_cls=Config, train_fn=train,
                           description=__doc__ + "\n    --init-from PATH / --teacher PATH override the config.")


if __name__ == "__main__":
    main()
