import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dsd import lm1b_data
from dsd.lm1b_data import lm1b_detokenizer

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_detokenizer_matches_upstream_examples():
    assert lm1b_detokenizer("It 's a test , ok ?") == "It's a test, ok?"
    assert lm1b_detokenizer('He said " hi there " .') == 'He said "hi there" .'
    assert lm1b_detokenizer("see http : / / x.com ( now )") == "see http://x.com (now)"
    assert lm1b_detokenizer("$ 5 and £ 3") == "$5 and £3"


def _tokenizer_available():
    try:
        lm1b_data._get_tokenizer(fast=True)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _tokenizer_available(), reason="bert-base-uncased tokenizer not available")
def test_prepare_synthetic(tmp_path):
    rng = np.random.default_rng(0)
    words = "the cat sat on a mat , and it 's late .".split()
    sents = {s: [" ".join(rng.choice(words, size=rng.integers(3, 20))) for _ in range(n)]
             for s, n in (("train", 300), ("test", 40))}
    sents["train"][0] = " ".join(["word"] * 200)  # forces truncation
    stream = [(s, t) for s in ("train", "test") for t in sents[s]]
    m = lm1b_data.prepare_lm1b(tmp_path, stream=iter(stream), counts={"train": 300, "test": 40},
                               workers=1, check_slow=20)
    tr = lm1b_data.load_lm1b("train", tmp_path)
    assert tr.shape == (300, 128) and tr.dtype == np.uint16
    assert (tr[:, 0] == lm1b_data.CLS_ID).all()
    assert m["train_truncated"] >= 1 and tr[0, -1] == lm1b_data.SEP_ID
    # every row: [CLS] ... [SEP] then only padding
    for row in tr[1:20]:
        n = int((row != 0).sum())
        assert row[n - 1] == lm1b_data.SEP_ID and (row[n:] == 0).all()
    assert all(v["mismatched_rows"] == 0 for v in m["fast_vs_slow_check"].values())
    assert json.loads((tmp_path / "manifest.json").read_text())["counts"] == {"train": 300, "test": 40}


def test_shipped_configs():
    from dsd.draft_state import DraftState
    from dsd.train_draft_state import DraftStateTrainConfig

    uni = DraftStateTrainConfig.from_yaml(CONFIGS / "draft_lm1b_uniform.yaml")
    spk = DraftStateTrainConfig.from_yaml(CONFIGS / "draft_lm1b_spike_half.yaml")
    assert uni.model.draft_correct_prob is None and spk.model.draft_correct_prob == 0.5
    for c in (uni, spk):
        b = c.model.backbone
        assert (b.n_blocks, b.hidden_size, b.n_heads, b.cond_dim, b.vocab_size, b.out_dim) == \
            (12, 768, 12, 128, 61045, 30522)
        assert (c.dataset, c.select_best, c.batch_size, c.max_steps, c.model.seq_len) == \
            ("lm1b", False, 512, 1_000_000, 128)
        assert not c.smoke
    # differ only in the kernel and output directory
    d_u, d_s = vars(uni).copy(), vars(spk).copy()
    for d in (d_u, d_s):
        d.pop("model"), d.pop("out_dir")
    assert d_u == d_s
    with torch.device("meta"):
        n = DraftState(uni.model).num_params()
    assert n > 100_000_000
    smoke = DraftStateTrainConfig.from_yaml(CONFIGS / "draft_lm1b_smoke.yaml")
    assert smoke.smoke


def test_train_smoke_on_synthetic_lm1b(tmp_path, capsys):
    """End-to-end loop on a fake LM1B directory with a small vocabulary."""
    from dsd.draft_state import load_draft_state
    from dsd.train_draft_state import DraftStateTrainConfig, train

    V, L = 13, 16
    rng = np.random.default_rng(0)
    data = tmp_path / "data"
    data.mkdir()
    for split, n in (("train", 400), ("test", 64)):
        arr = np.zeros((n, L), dtype=np.uint16)
        for i in range(n):
            k = rng.integers(4, L)
            arr[i, :k] = 1 + (np.arange(k) + rng.integers(0, 3)) % (V - 1)  # learnable pattern
        np.save(data / f"{split}.npy", arr)
    cfg = DraftStateTrainConfig.from_dict({
        "model": {"num_classes": V, "draft_correct_prob": 0.5, "seq_len": L, "pad_id": 0,
                  "backbone": {"hidden_size": 32, "cond_dim": 16, "n_blocks": 1, "n_heads": 2, "dropout": 0.0}},
        "data_dir": str(data), "out_dir": str(tmp_path / "ckpt"), "device": "cpu", "amp": False,
        "batch_size": 32, "max_steps": 120, "lr": 3e-3, "warmup_steps": 10, "ema_decay": 0.9,
        "log_every": 20, "eval_every": 40, "val_blocks": 32, "eval_batch_size": 32, "smoke": True,
    })
    report = train(cfg)
    assert report["selection"] == "final_step" and report["selected_step"] == 120
    assert "val_nelbo_bpc" not in report and report["test_blocks"] == 64
    assert not (tmp_path / "ckpt" / "best.pt").exists() and (tmp_path / "ckpt" / "final.pt").exists()
    vals = [h["val_nelbo_bpc"] for h in report["history"]]
    assert vals[-1] < vals[0]
    assert report["test_extra"]["ppl"] > 1 and report["draft_kernel"] == "spiked p=0.5"
    _, meta = load_draft_state(tmp_path / "ckpt" / "final.pt")
    assert meta["step"] == 120

    # stop at 60 and resume -> the same run as without interruption (CPU)
    cfg.out_dir = str(tmp_path / "ckpt2")
    assert train(cfg, stop_at=60) is None
    again = train(cfg, resume=True)
    assert again["test_nelbo_bpc"] == report["test_nelbo_bpc"]
    assert [h["val_nelbo_bpc"] for h in again["history"]] == vals
