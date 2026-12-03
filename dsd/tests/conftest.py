import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the dsd package
sys.path.insert(0, str(ROOT.parent / "text8"))  # text8_pipeline

torch.set_num_threads(4)

SEQ_LEN = 32


@pytest.fixture(autouse=True)
def _no_wandb(monkeypatch):
    """Tests never create Weights & Biases runs unless they opt in themselves."""
    monkeypatch.delenv("WANDB_PROJECT", raising=False)


@pytest.fixture()
def tiny_text8(tmp_path):
    """A synthetic 20k-character corpus prepared with the real text8 pipeline."""
    from text8_pipeline import data

    rng = np.random.default_rng(0)
    words = ["the", "cat", "sat", "on", "a", "mat", "and", "ran"]
    text = " ".join(rng.choice(words, size=6000))[:20000]
    zp = tmp_path / "text8.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("text8", text)
    data.prepare_text8(tmp_path / "data", tmp_path / "m.json", zip_path=zp, expected_zip_sha256=None,
                       split_sizes={"train": 18000, "val": 1000, "test": 1000}, seq_len=SEQ_LEN)
    return tmp_path


@pytest.fixture()
def tiny_train_cfg(tiny_text8):
    from dsd.train_mdlm import TrainConfig

    return TrainConfig.from_dict({
        "model": {"seq_len": SEQ_LEN,
                  "backbone": {"hidden_size": 64, "cond_dim": 32, "n_blocks": 2, "n_heads": 4, "dropout": 0.0}},
        "out_dir": str(tiny_text8 / "ckpt"), "data_dir": str(tiny_text8 / "data"),
        "seed": 0, "device": "cpu", "amp": False, "batch_size": 32, "max_steps": 40,
        "lr": 2e-3, "warmup_steps": 10, "ema_decay": 0.9, "log_every": 1000,
        "eval_every": 20, "val_blocks": 0, "eval_batch_size": 16, "smoke": True,
    })
