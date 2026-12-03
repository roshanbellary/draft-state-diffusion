import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from dsd.adapters import MDLMSampler, make_mdlm
from dsd.train_mdlm import train

from text8_pipeline import evaluate
from text8_pipeline.evaluator import ARTransformer, EvaluatorConfig, save_checkpoint
from text8_pipeline.samplers import Sampler, load_sampler

L = 32
DSD_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def env(tiny_text8, tiny_train_cfg):
    train(tiny_train_cfg)  # 40 steps, writes ckpt/best.pt and ckpt/last.pt
    torch.manual_seed(0)
    ev = ARTransformer(EvaluatorConfig(seq_len=L, n_layer=1, n_head=2, d_model=16, dropout=0.0))
    save_checkpoint(tiny_text8 / "ev.pt", ev, step=1, val_bpc=4.7, train_cfg={"seed": 0, "smoke": True})
    return tiny_text8


def cli(env, *extra):
    return [
        "--num-samples", "48", "--seq-len", str(L), "--sample-batch-size", "20",
        "--data-dir", str(env / "data"), "--manifest", str(env / "m.json"),
        "--out-dir", str(env / "results"), "--n-boot", "50", "--cost-batch-size", "8",
        "--cost-batches", "2", "--device", "cpu", *extra,
    ]


def test_adapter_follows_the_sampler_interface(env):
    s = load_sampler("dsd.adapters:make_mdlm", ckpt=str(env / "ckpt" / "best.pt"), device="cpu")
    assert isinstance(s, MDLMSampler) and isinstance(s, Sampler) and s.name == "mdlm"
    a, b, c = s.sample(5, L, 4, 1), s.sample(5, L, 4, 1), s.sample(5, L, 4, 2)
    assert a.shape == (5, L) and a.dtype == torch.int64 and a.device.type == "cpu"
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert int(a.min()) >= 0 and int(a.max()) < 27
    assert s.last_nfe == 4
    s.sample(2, L, 7, 0)
    assert s.last_nfe == 7

    tokens = torch.from_numpy(np.load(env / "data" / "test.npy")[: 6 * L].reshape(6, L).astype(np.int64))
    bound = s.bound_bpc(tokens, 3)
    assert isinstance(bound, np.ndarray) and bound.shape == (6,) and np.isfinite(bound).all()
    assert np.array_equal(bound, s.bound_bpc(tokens, 3))

    info = s.info()
    assert info["weights"] == "ema" and info["smoke"] is True and info["step"] in (20, 40)
    assert len(info["checkpoint_sha256"]) == 64 and info["num_params"] > 0
    json.dumps(info)  # must be serialisable into the result file

    raw = make_mdlm(str(env / "ckpt" / "best.pt"), device="cpu", use_ema=False)
    assert raw.info()["weights"] == "raw"
    assert not np.array_equal(raw.bound_bpc(tokens, 3), bound)


def test_end_to_end_through_the_eval_cli(env):
    ckpt = env / "ckpt" / "best.pt"
    results = evaluate.main(cli(
        env, "--sampler", "dsd.adapters:make_mdlm", "--sampler-arg", f"ckpt={ckpt}",
        "--sampler-arg", "device=cpu", "--sampler-arg", "bound_mc=2",
        "--model", "mdlm", "--checkpoint", "smoke", "--nfe", "4", "8", "--seed", "0",
        "--evaluator-ckpt", str(env / "ev.pt"), "--bound", "--save-samples"))
    assert len(results) == 2
    out = env / "results" / "mdlm" / "smoke"
    assert sorted(p.name for p in out.glob("*.json")) == ["nfe0004_seed0.json", "nfe0008_seed0.json"]

    for nfe in (4, 8):
        r = json.loads((out / f"nfe{nfe:04d}_seed0.json").read_text())
        assert (r["model"], r["checkpoint"], r["nfe"], r["num_samples"], r["seq_len"]) == ("mdlm", "smoke", nfe, 48, L)
        assert r["generation"]["nfe_reported_by_sampler"] == [nfe]
        assert not any("sampler reported NFE" in w for w in r["warnings"])
        for k in ("eval_bpc", "unigram_entropy_bits", "dist4_pooled", "rep16"):
            assert math.isfinite(r["metrics"][k]["value"]), k
        b = r["bound"]
        assert b["num_test_sequences"] == 31 and 0 < b["bound_bpc"]["value"] < 6
        assert b["bound_bpc"]["ci_low"] <= b["bound_bpc"]["value"] <= b["bound_bpc"]["ci_high"]
        assert r["cost"]["nfe"] == nfe and r["cost"]["latency_s_mean"] > 0
        si = r["sampler_info"]
        assert si["kind"] == "mdlm" and si["smoke"] is True and si["weights"] == "ema"
        assert si["checkpoint"] == str(ckpt.resolve())
        samples = np.load(out / f"nfe{nfe:04d}_seed0.samples.npy")
        assert samples.shape == (48, L) and samples.max() < 27

    # same eval seed -> identical samples
    again = evaluate.main(cli(
        env, "--sampler", "dsd.adapters:make_mdlm", "--sampler-arg", f"ckpt={ckpt}",
        "--sampler-arg", "device=cpu", "--model", "mdlm", "--checkpoint", "again", "--nfe", "4",
        "--seed", "0", "--no-evaluator", "--no-cost", "--save-samples"))
    assert len(again) == 1
    assert np.array_equal(np.load(env / "results" / "mdlm" / "again" / "nfe0004_seed0.samples.npy"),
                          np.load(out / "nfe0004_seed0.samples.npy"))


def test_documented_command_runs_from_the_dsd_directory(env):
    """`python -m dsd.evaluate ...` from dsd/ with no PYTHONPATH set."""
    environ = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    environ["OMP_NUM_THREADS"] = "2"
    cmd = [sys.executable, "-m", "dsd.evaluate", *cli(
        env, "--sampler", "dsd.adapters:make_mdlm", "--sampler-arg", f"ckpt={env / 'ckpt' / 'best.pt'}",
        "--sampler-arg", "device=cpu", "--model", "mdlm", "--checkpoint", "sub", "--nfe", "2",
        "--seed", "0", "--no-evaluator", "--no-cost", "--bound")]
    p = subprocess.run(cmd, cwd=DSD_ROOT, env=environ, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    r = json.loads((env / "results" / "mdlm" / "sub" / "nfe0002_seed0.json").read_text())
    assert r["generation"]["nfe_reported_by_sampler"] == [2] and r["bound"] is not None
