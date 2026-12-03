import copy
import json
import math
from pathlib import Path

import pytest
import torch

from dsd import data_sources, train_mdlm
from dsd.mdlm import MDLM, estimate_nelbo_bpc, load_mdlm
from dsd.train_mdlm import TrainConfig, lr_at, train

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def with_(cfg, **kw):
    cfg = copy.deepcopy(cfg)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_lr_schedule():
    cfg = TrainConfig(lr=1.0, warmup_steps=10, max_steps=110, lr_schedule="constant")
    assert lr_at(0, cfg) == pytest.approx(0.1) and lr_at(9, cfg) == pytest.approx(1.0)
    assert lr_at(10, cfg) == lr_at(109, cfg) == 1.0
    cos = TrainConfig(lr=1.0, warmup_steps=10, max_steps=110, lr_schedule="cosine", min_lr_ratio=0.1)
    assert lr_at(10, cos) == pytest.approx(1.0)
    assert lr_at(60, cos) == pytest.approx(0.55)
    assert lr_at(110, cos) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        TrainConfig(lr_schedule="linear")


def test_shipped_configs_load():
    real = TrainConfig.from_yaml(CONFIGS / "mdlm_text8.yaml")
    b = real.model.backbone
    assert (b.n_blocks, b.hidden_size, b.n_heads, b.vocab_size, b.out_dim) == (12, 768, 12, 28, 27)
    assert real.model.seq_len == 256 and not real.smoke
    assert MDLM(real.model).num_params() == 92_422_939
    smoke = TrainConfig.from_yaml(CONFIGS / "mdlm_smoke.yaml")
    assert smoke.smoke and smoke.max_steps <= 1000
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"not_a_key": 1})


def test_training_reduces_the_loss(tiny_train_cfg, capsys):
    cfg = with_(tiny_train_cfg, max_steps=300, eval_every=100, log_every=50)
    val_blocks = train_mdlm.load_blocks("val", cfg.data_dir, cfg.model.seq_len)
    torch.manual_seed(cfg.seed)
    before = float(estimate_nelbo_bpc(MDLM(cfg.model), val_blocks, 16, cfg.val_seed).mean())
    # untrained = uniform; a single draw on 31 short blocks is a noisy estimate
    # of log2(27) = 4.75, but it uses the same noise as the values in the history
    assert 3.8 < before < 5.8

    report = train(cfg)
    out_dir = Path(cfg.out_dir)
    vals = [h["val_nelbo_bpc"] for h in report["history"]]
    assert [h["step"] for h in report["history"]] == [100, 200, 300]
    assert vals[-1] < vals[0] < before
    assert vals[-1] < before - 1.5  # the 8-word corpus is easy
    # the logged training loss falls too
    train_bpc = [float(line.split("train_nelbo_bpc")[1].split()[0])
                 for line in capsys.readouterr().out.splitlines() if "train_nelbo_bpc" in line]
    assert len(train_bpc) == 6 and train_bpc[-1] < train_bpc[0] - 1.0

    # selection is by validation NELBO; test is only reported
    assert report["selection_val_nelbo_bpc"] == min(vals)
    assert report["selected_step"] == report["history"][vals.index(min(vals))]["step"]
    assert report["smoke"] and report["weights"] == "ema"
    assert math.isfinite(report["test_nelbo_bpc"]) and report["test_blocks"] == 31
    assert json.loads((out_dir / "report.json").read_text())["val_nelbo_bpc"] == report["val_nelbo_bpc"]

    # best.pt reproduces the selection value with its EMA weights, and the raw
    # weights are a different set
    model, meta = load_mdlm(out_dir / "best.pt")
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    again = float(estimate_nelbo_bpc(model, val_blocks, cfg.eval_batch_size, cfg.val_seed).mean())
    assert again == pytest.approx(report["selection_val_nelbo_bpc"], abs=1e-6)
    assert meta["train_cfg"]["smoke"] and meta["step"] == report["selected_step"]
    raw, _ = load_mdlm(out_dir / "best.pt", use_ema=False)
    assert not torch.equal(raw.backbone.vocab_embed.embedding, model.backbone.vocab_embed.embedding)
    best = torch.load(out_dir / "best.pt", weights_only=False)
    assert "optimizer" not in best  # best.pt stays small; last.pt carries the resume state


def test_selection_never_reads_the_test_split(tiny_train_cfg, monkeypatch):
    real = data_sources.load_blocks
    seen = []

    def spy(split, *a, **k):
        seen.append(split)
        return real(split, *a, **k)

    monkeypatch.setattr(data_sources, "load_blocks", spy)  # the text8 source reads blocks here
    assert train(tiny_train_cfg, stop_at=20) is None  # training + selection, no final report
    assert seen == ["val"]
    train(tiny_train_cfg, resume=True)  # finishing the run writes the report
    assert seen == ["val", "val", "test"]


def _same(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}/{i}")
    elif isinstance(a, torch.Tensor):
        assert torch.equal(a, b), path
    else:
        assert a == b, path


@pytest.mark.parametrize("stop_at", [20, 13])  # at an evaluation step, and between two
def test_resume_is_identical_to_an_uninterrupted_run(tiny_train_cfg, tiny_text8, stop_at):
    base = copy.deepcopy(tiny_train_cfg)
    base.model.backbone.dropout = 0.1  # exercises the global RNG state too
    straight = with_(base, out_dir=str(tiny_text8 / "straight"))
    split = with_(base, out_dir=str(tiny_text8 / "split"))

    r1 = train(straight)
    assert train(split, stop_at=stop_at) is None
    mid = torch.load(Path(split.out_dir) / "last.pt", weights_only=False)
    assert mid["step"] == stop_at
    r2 = train(split, resume=True)

    a = torch.load(Path(straight.out_dir) / "last.pt", weights_only=False)
    b = torch.load(Path(split.out_dir) / "last.pt", weights_only=False)
    assert a["step"] == b["step"] == 40
    for key in ("model", "ema", "optimizer", "rng", "history", "best_val_bpc", "val_bpc"):
        _same(a[key], b[key], key)
    assert r1["history"] == r2["history"]
    assert r1["test_nelbo_bpc"] == r2["test_nelbo_bpc"]
    _same(torch.load(Path(straight.out_dir) / "best.pt", weights_only=False)["ema"],
          torch.load(Path(split.out_dir) / "best.pt", weights_only=False)["ema"], "best/ema")


def test_same_seed_same_run_different_seed_different_run(tiny_train_cfg, tiny_text8):
    runs = []
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        cfg = with_(tiny_train_cfg, out_dir=str(tiny_text8 / name), seed=seed, max_steps=20)
        runs.append(train(cfg)["history"])
    assert runs[0] == runs[1] and runs[0] != runs[2]
