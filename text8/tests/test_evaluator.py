import math
import zipfile

import numpy as np
import pytest
import torch

from text8_pipeline import data
from text8_pipeline.evaluator import ARTransformer, EvaluatorConfig, load_evaluator, save_checkpoint, score_bpc
from text8_pipeline.train_evaluator import TrainConfig, lr_at, train

TINY = EvaluatorConfig(seq_len=32, n_layer=2, n_head=2, d_model=32, dropout=0.0)


def test_shapes_and_causality():
    torch.manual_seed(0)
    m = ARTransformer(TINY).eval()
    x = torch.randint(0, 27, (3, 32))
    logits = m(x)
    assert logits.shape == (3, 32, 27)
    y = x.clone()
    y[:, 20] = (y[:, 20] + 1) % 27
    l2 = m(y)
    # prediction at position t depends only on x[:t]: changing x[20] leaves 0..20 untouched
    assert torch.allclose(logits[:, :21], l2[:, :21], atol=1e-5)
    assert not torch.allclose(logits[:, 21:], l2[:, 21:], atol=1e-5)


def test_score_bpc_matches_manual_and_is_per_sequence():
    torch.manual_seed(0)
    m = ARTransformer(TINY).eval()
    x = torch.randint(0, 27, (5, 32))
    bpc = score_bpc(m, x, batch_size=2)
    assert bpc.shape == (5,)
    with torch.no_grad():
        logp = torch.log_softmax(m(x).double(), -1).gather(-1, x[..., None])[..., 0]
    manual = (-logp / math.log(2)).mean(1).numpy()
    assert np.allclose(bpc, manual, atol=1e-5)
    # near-uniform at init
    assert abs(bpc.mean() - math.log2(27)) < 0.2
    assert np.allclose(score_bpc(m, x.numpy().astype(np.uint8), batch_size=5), bpc, atol=1e-6)
    with pytest.raises(ValueError):
        score_bpc(m, torch.full((1, 32), 27))


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = ARTransformer(TINY).eval()
    save_checkpoint(tmp_path / "e.pt", m, step=7, val_bpc=1.5, train_cfg={"seed": 3, "smoke": True})
    m2, info = load_evaluator(tmp_path / "e.pt")
    x = torch.randint(0, 27, (2, 32))
    assert np.allclose(score_bpc(m, x), score_bpc(m2, x))
    assert info["step"] == 7 and info["val_bpc"] == 1.5 and info["train_seed"] == 3 and info["smoke"]
    assert len(info["checkpoint_sha256"]) == 64
    assert not any(p.requires_grad for p in m2.parameters())


def test_lr_schedule():
    cfg = TrainConfig(lr=1.0, warmup_steps=10, max_steps=110, min_lr_ratio=0.1)
    assert lr_at(0, cfg) == pytest.approx(0.1)
    assert lr_at(9, cfg) == pytest.approx(1.0)
    assert lr_at(10, cfg) == pytest.approx(1.0)
    assert lr_at(110, cfg) == pytest.approx(0.1)


def test_config_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model:\n  n_layer: 3\nseed: 5\nbetas: [0.9, 0.95]\n")
    cfg = TrainConfig.from_yaml(p)
    assert cfg.model.n_layer == 3 and cfg.seed == 5 and cfg.betas == (0.9, 0.95)
    p.write_text("not_a_key: 1\n")
    with pytest.raises(ValueError):
        TrainConfig.from_yaml(p)


def _tiny_corpus(tmp_path):
    rng = np.random.default_rng(0)
    words = ["the", "cat", "sat", "on", "a", "mat", "and", "ran"]
    text = " ".join(rng.choice(words, size=6000))[:20000]
    zp = tmp_path / "text8.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("text8", text)
    data.prepare_text8(tmp_path / "data", tmp_path / "m.json", zip_path=zp, expected_zip_sha256=None,
                       split_sizes={"train": 18000, "val": 1000, "test": 1000}, seq_len=32)
    return tmp_path / "data"


def test_training_learns_is_seeded_and_resumes(tmp_path):
    dd = _tiny_corpus(tmp_path)

    def cfg(out, steps):
        return TrainConfig(model=TINY, out_dir=str(tmp_path / out), data_dir=str(dd), seed=1,
                           device="cpu", amp=False, batch_size=16, max_steps=steps, lr=3e-3,
                           warmup_steps=5, log_every=1000, eval_every=20, val_blocks=0, smoke=True)

    r1 = train(cfg("a", 60))
    assert r1["history"][-1]["val_bpc"] < r1["history"][0]["val_bpc"] < math.log2(27)
    assert r1["selected_step"] in (20, 40, 60) and r1["smoke"] is True
    assert r1["val_blocks"] == 31 and r1["test_blocks"] == 31
    for f in ("best.pt", "last.pt", "report.json", "config.json"):
        assert (tmp_path / "a" / f).exists()
    _, info = load_evaluator(tmp_path / "a" / "best.pt")
    assert info["val_bpc"] == pytest.approx(r1["selection_val_bpc"])

    r2 = train(cfg("b", 60))  # same seed -> same curve
    assert [h["val_bpc"] for h in r2["history"]] == pytest.approx([h["val_bpc"] for h in r1["history"]], abs=1e-4)

    assert train(cfg("c", 60), stop_at=40) is None  # interrupted run ...
    assert not (tmp_path / "c" / "report.json").exists()
    r3 = train(cfg("c", 60), resume=True)  # ... resumed: same trajectory as uninterrupted
    assert [h["step"] for h in r3["history"]] == [20, 40, 60]
    assert [h["val_bpc"] for h in r3["history"]] == pytest.approx([h["val_bpc"] for h in r1["history"]], abs=1e-4)
