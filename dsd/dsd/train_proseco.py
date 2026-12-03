"""Train ProSeCo on text8.

    python -m dsd.train_proseco --config configs/proseco_text8.yaml
    python -m dsd.train_proseco --config configs/proseco_text8.yaml --resume
    python -m dsd.train_proseco --config configs/proseco_smoke.yaml     # CPU smoke run

The loop is ``dsd.train_mdlm.train`` (same data, seeding, optimizer, EMA,
bf16, checkpoints and ``--resume``); only the model, the loss and the
validation metrics differ. Each step makes two forward passes and
backpropagates through both (see ``dsd/docs/proseco.md`` for the cost).

Validation, on the val split only, EMA weights, same noise every time:
``val_mdlm_nelbo_bpc`` is the MDLM-term NELBO of the tied network (t in
[sampling_eps, 1], the estimator MDLM is selected by); the ``val_corrector_*``
and ``val_draft_error`` entries come from ``dsd.proseco.corrector_val_metrics``
(t in the training range). ``select_metric`` chooses which one picks best.pt;
its value is stored under the loop's generic key ``val_nelbo_bpc``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from . import train_mdlm
from .mdlm import LN2, estimate_nelbo_bpc
from .proseco import DraftSource, ProSeCo, ProSeCoConfig, corrector_val_metrics
from .train_mdlm import TrainConfig

SELECT_METRICS = {
    "mdlm_nelbo": "val_mdlm_nelbo_bpc",  # upstream's default monitor (val/nll)
    "corrector_loss": "val_corrector_loss",  # upstream's optional monitor (val/corrector_nll)
    "total_loss": "val_total_loss",
}


@dataclass
class ProSeCoTrainConfig(TrainConfig):
    model: ProSeCoConfig = field(default_factory=ProSeCoConfig)
    out_dir: str = "checkpoints/proseco_text8"
    select_metric: str = "mdlm_nelbo"

    def __post_init__(self):
        super().__post_init__()
        if self.select_metric not in SELECT_METRICS:
            raise ValueError(f"select_metric must be one of {sorted(SELECT_METRICS)}")

    @staticmethod
    def from_dict(raw: dict) -> "ProSeCoTrainConfig":
        raw = dict(raw)
        model = ProSeCoConfig.from_dict(raw.pop("model", None) or {})
        unknown = set(raw) - {f.name for f in fields(ProSeCoTrainConfig)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        if "betas" in raw:
            raw["betas"] = tuple(raw["betas"])
        return ProSeCoTrainConfig(model=model, **raw)

    @staticmethod
    def from_yaml(path: str | Path) -> "ProSeCoTrainConfig":
        with open(path) as f:
            return ProSeCoTrainConfig.from_dict(yaml.safe_load(f) or {})


def make_loss_fn(draft_source: DraftSource | None = None):
    def loss_fn(model, x0, generator, step):
        out = model.losses(x0, generator, step=step, draft_source=draft_source)
        terms = {
            "mdlm_bpc": out["mdlm_loss"].detach().mean() / LN2,
            "corrector": out["corrector_loss"].detach().mean(),
        }
        # Raw-weight draft error at visible positions of the training batch
        # (nan while the corrector is off). It should fall towards 0; near 1
        # is the cold-start cipher described in docs/proseco.md. Logged here
        # because the EMA validation metrics lag by about 1 / (1 - ema_decay) steps.
        terms["draft_err_unmasked"] = float("nan")
        if out["corrector_xt"] is not None:
            visible = out["xt"] != model.mask_id
            if visible.any():
                terms["draft_err_unmasked"] = (out["corrector_xt"] != x0)[visible].float().mean()
        return out["loss"].mean(), terms
    return loss_fn


def make_eval_fn(select_metric: str):
    key = SELECT_METRICS[select_metric]

    def eval_fn(model, blocks, cfg, use_amp, n_mc):
        extras = {"val_mdlm_nelbo_bpc": float(estimate_nelbo_bpc(
            model, blocks, cfg.eval_batch_size, cfg.val_seed, n_mc, use_amp).mean())}
        extras.update(corrector_val_metrics(model, blocks, cfg.eval_batch_size, cfg.val_seed, use_amp))
        return extras[key], extras
    return eval_fn


def train(cfg: ProSeCoTrainConfig, resume: bool = False, stop_at: int | None = None,
          draft_source: DraftSource | None = None) -> dict | None:
    """Train (or resume) ProSeCo. ``draft_source`` (see ``ProSeCo.losses``)
    replaces the model's own drafts as corrector inputs during training, for
    the common-frozen-draft control; validation always uses the model's own
    drafts. Other arguments as ``dsd.train_mdlm.train``."""
    return train_mdlm.train(
        cfg, resume=resume, stop_at=stop_at, model_cls=ProSeCo,
        loss_fn=make_loss_fn(draft_source), eval_fn=make_eval_fn(cfg.select_metric),
        loss_name="train_loss_bits",
        report_extra={
            "kind": "proseco",
            "select_metric": cfg.select_metric,
            "draft_source": "model (ProSeCo)" if draft_source is None else type(draft_source).__name__,
            "note": "val_nelbo_bpc / test_nelbo_bpc hold the select_metric; with mdlm_nelbo that is the "
                    "MDLM-term NELBO of the tied network, not a bound for corrector sampling. "
                    "See val_extra / test_extra for all metrics.",
        })


def main(argv=None) -> dict | None:
    return train_mdlm.main(argv, config_cls=ProSeCoTrainConfig, train_fn=train, description=__doc__)


if __name__ == "__main__":
    main()
