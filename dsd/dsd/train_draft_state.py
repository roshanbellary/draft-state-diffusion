"""Train teacher-free draft-state diffusion (uniform / spiked drafts) on LM1B.

    python -m dsd.train_draft_state --config configs/draft_lm1b_uniform.yaml
    python -m dsd.train_draft_state --config configs/draft_lm1b_spike_half.yaml --resume
    python -m dsd.train_draft_state --config configs/draft_lm1b_smoke.yaml        # CPU smoke

The loop is ``dsd.train_mdlm.train`` (data, seeding, AdamW, EMA, bf16,
checkpoints, ``--resume``); only the model, loss and metrics differ. See
``dsd/draft_state.py`` for the process and ``docs/draft_lm1b.md`` for the
experiment.

Logged per step: ``train_uncorrected_bits`` (the optimized loss, bits per
non-pad token), ``mask_term`` / ``draft_term`` (nats per token) and
``bound_bits`` (= uncorrected - credit, the reported quantity).

The monitored value (stored as ``val_nelbo_bpc`` by the generic loop; on LM1B
it is **bits per token** of the corrected bound B on a fixed test subset) is
never used for selection when ``select_best: false``; the final report is the
full-test bound of the last-step EMA weights, with PPL = exp(B nats/token) in
``test_extra``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from . import train_mdlm
from .draft_state import DraftState, DraftStateConfig, draft_entropy, estimate_nelbo
from .train_mdlm import TrainConfig


@dataclass
class DraftStateTrainConfig(TrainConfig):
    model: DraftStateConfig = field(default_factory=DraftStateConfig)
    out_dir: str = "checkpoints/draft_lm1b"
    dataset: str = "lm1b"
    data_dir: str = "data/lm1b"
    select_best: bool = False

    @staticmethod
    def from_dict(raw: dict) -> "DraftStateTrainConfig":
        raw = dict(raw)
        model = DraftStateConfig.from_dict(raw.pop("model", None) or {})
        unknown = set(raw) - {f.name for f in fields(DraftStateTrainConfig)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        if "betas" in raw:
            raw["betas"] = tuple(raw["betas"])
        return DraftStateTrainConfig(model=model, **raw)

    @staticmethod
    def from_yaml(path: str | Path) -> "DraftStateTrainConfig":
        with open(path) as f:
            return DraftStateTrainConfig.from_dict(yaml.safe_load(f) or {})


def loss_fn(model, x0, generator, step):
    return model.loss(x0, generator)


def eval_fn(model, blocks, cfg, use_amp, n_mc):
    r = estimate_nelbo(model, blocks, cfg.eval_batch_size, cfg.val_seed, n_mc, use_amp)
    return r["nelbo_bits"], {k: r[k] for k in ("ppl", "uncorrected_nats", "mask_term_nats",
                                               "draft_term_nats", "credit_nats", "tokens")}


def train(cfg: DraftStateTrainConfig, resume: bool = False, stop_at: int | None = None) -> dict | None:
    m = cfg.model
    return train_mdlm.train(
        cfg, resume=resume, stop_at=stop_at, model_cls=DraftState, loss_fn=loss_fn, eval_fn=eval_fn,
        loss_name="train_uncorrected_bits",
        report_extra={
            "kind": "draft_state",
            "process": m.process,
            "renoise_rate": m.renoise_rate,
            "draft_kernel": ("copy" if m.process == "copy" else
                             "uniform" if m.draft_correct_prob is None else f"spiked p={m.draft_correct_prob}"),
            "p_correct": m.p_correct,
            "credit_nats_per_token": 0.0 if m.process == "copy" else draft_entropy(m.p_correct, m.num_classes),
            "note": "*_nelbo_bpc hold the corrected bound B in bits per non-pad token "
                    "(LM1B: tokens, not characters); PPL and the term split are in *_extra.",
        })


def main(argv=None) -> dict | None:
    return train_mdlm.main(argv, config_cls=DraftStateTrainConfig, train_fn=train, description=__doc__)


if __name__ == "__main__":
    main()
