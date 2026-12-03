import json
import math
import zipfile

import numpy as np
import pytest
import torch

from text8_pipeline import data, evaluate
from text8_pipeline.evaluator import ARTransformer, EvaluatorConfig, save_checkpoint
from text8_pipeline.samplers import UniformSampler, UnigramSampler, load_sampler

L = 32


@pytest.fixture()
def env(tmp_path):
    rng = np.random.default_rng(0)
    words = ["the", "cat", "sat", "on", "a", "mat", "and", "ran"]
    text = " ".join(rng.choice(words, size=6000))[:20000]
    zp = tmp_path / "text8.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("text8", text)
    data.prepare_text8(tmp_path / "data", tmp_path / "m.json", zip_path=zp, expected_zip_sha256=None,
                       split_sizes={"train": 18000, "val": 1000, "test": 1000}, seq_len=L)
    torch.manual_seed(0)
    model = ARTransformer(EvaluatorConfig(seq_len=L, n_layer=1, n_head=2, d_model=16, dropout=0.0))
    save_checkpoint(tmp_path / "ev.pt", model, step=1, val_bpc=4.7, train_cfg={"seed": 0, "smoke": True})
    return tmp_path


def cli(env, *extra):
    return [
        "--num-samples", "64", "--seq-len", str(L), "--sample-batch-size", "24",
        "--data-dir", str(env / "data"), "--manifest", str(env / "m.json"),
        "--out-dir", str(env / "results"), "--n-boot", "50", "--cost-batch-size", "8",
        "--cost-batches", "2", "--device", "cpu", *extra,
    ]


def test_samplers_are_seeded_and_valid(env):
    s = UnigramSampler(manifest_path=env / "m.json")
    a, b, c = s.sample(10, L, 4, 1), s.sample(10, L, 4, 1), s.sample(10, L, 4, 2)
    assert a.shape == (10, L) and a.dtype == torch.int64
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert int(a.max()) < 27 and int(a.min()) >= 0
    u = UniformSampler()
    bound = u.bound_bpc(u.sample(5, L, 1, 0), 0)
    assert bound.shape == (5,) and np.allclose(bound, math.log2(27))
    assert isinstance(load_sampler("uniform"), UniformSampler)
    assert isinstance(load_sampler("text8_pipeline.samplers:UniformSampler"), UniformSampler)
    with pytest.raises(ValueError):
        load_sampler("nope")


def test_batch_seeds_distinct():
    seeds = {evaluate.batch_seed(s, i) for s in range(5) for i in range(50)}
    assert len(seeds) == 250
    assert evaluate.batch_seed(3, 7) == evaluate.batch_seed(3, 7)


def test_end_to_end_cli_with_unigram_sampler(env):
    args = cli(env, "--sampler", "unigram", "--sampler-arg", f"manifest_path={env / 'm.json'}",
               "--checkpoint", "ckptA", "--nfe", "4", "8", "--seed", "0", "1",
               "--evaluator-ckpt", str(env / "ev.pt"), "--bound", "--save-samples")
    results = evaluate.main(args)
    assert len(results) == 4
    files = sorted(p.name for p in (env / "results" / "unigram" / "ckptA").glob("*.json"))
    assert files == ["nfe0004_seed0.json", "nfe0004_seed1.json", "nfe0008_seed0.json", "nfe0008_seed1.json"]

    r = json.loads((env / "results" / "unigram" / "ckptA" / "nfe0004_seed0.json").read_text())
    assert (r["model"], r["checkpoint"], r["nfe"], r["eval_seed"]) == ("unigram", "ckptA", 4, 0)
    assert r["num_samples"] == 64 and r["seq_len"] == L and r["schema_version"] == 1
    m = r["metrics"]
    for k in ("eval_bpc", "unigram_entropy_bits", "dist4_pooled", "dist4_per_seq", "rep8", "rep16", "max_char_run"):
        assert math.isfinite(m[k]["value"]), k
    assert m["eval_bpc"]["ci_low"] <= m["eval_bpc"]["value"] <= m["eval_bpc"]["ci_high"]
    # untrained evaluator ~ uniform
    assert abs(m["eval_bpc"]["value"] - math.log2(27)) < 0.3

    man = data.load_manifest(env / "m.json")
    # unigram samples reproduce the train unigram entropy up to sampling noise
    assert m["unigram_entropy_bits"]["value"] == pytest.approx(man["splits"]["train"]["unigram_entropy_bits"], abs=0.1)
    ref = r["reference"]
    assert ref["num_sequences"] == 31  # only 31 test blocks exist
    assert ref["test_split_unigram_entropy_bits"] == man["splits"]["test"]["unigram_entropy_bits"]
    assert ref["metrics"]["unigram_entropy_bits"] == pytest.approx(man["splits"]["test"]["unigram_entropy_bits_blocks"])
    assert "eval_bpc" in ref["metrics"]

    # bound hook: exact unigram cross-entropy on the test blocks
    test = data.load_blocks("test", env / "data", L)
    p = np.asarray(man["train_unigram_probs"])
    assert r["bound"]["bound_bpc"]["value"] == pytest.approx(float(-np.log2(np.where(p > 0, p, 1.0))[test].mean()))
    assert r["bound"]["num_test_sequences"] == 31

    c = r["cost"]
    assert c["batch_size"] == 8 and c["nfe"] == 4 and c["tokens_per_sec"] > 0 and c["latency_s_mean"] > 0
    assert r["evaluator"]["smoke"] is True and len(r["evaluator"]["checkpoint_sha256"]) == 64
    assert any("SMOKE" in w for w in r["warnings"]) and any("num_samples" in w for w in r["warnings"])
    assert r["data"]["source_zip_sha256"] == man["source_zip_sha256"]

    samples = np.load(env / "results" / "unigram" / "ckptA" / r["samples_file"])
    assert samples.shape == (64, L) and samples.max() < 27

    # same eval seed -> identical samples and metrics; different seed -> different samples
    again = evaluate.main(args + ["--overwrite"])[0]
    assert again["metrics"] == r["metrics"]
    other = np.load(env / "results" / "unigram" / "ckptA" / "nfe0004_seed1.samples.npy")
    assert not np.array_equal(samples, other)
    with pytest.raises(FileExistsError):
        evaluate.main(args)


def test_samples_file_and_no_evaluator(env):
    x = np.random.default_rng(0).integers(0, 27, size=(40, L))
    np.save(env / "s.npy", x)
    r = evaluate.main(cli(env, "--samples-file", str(env / "s.npy"), "--model", "pregen",
                          "--nfe", "16", "--no-evaluator"))[0]
    assert r["num_samples"] == 40 and "eval_bpc" not in r["metrics"]
    assert r["cost"] is None and r["bound"] is None
    assert any("no evaluator" in w for w in r["warnings"])
    assert (env / "results" / "pregen" / "none" / "nfe0016_seed0.json").exists()


def test_cli_requires_explicit_evaluator_choice(env):
    with pytest.raises(SystemExit):
        evaluate.main(cli(env, "--sampler", "uniform"))


def test_python_api_with_bare_callable_and_bad_sampler(env):
    def fn(n, seq_len, nfe, seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randint(0, 27, (n, seq_len), generator=g)

    r = evaluate.run_eval(fn, model="callable", nfe=2, num_samples=20, seq_len=L, sample_batch_size=8,
                          n_boot=0, cost_batch_size=4, cost_batches=1, data_dir=env / "data",
                          manifest_path=env / "m.json", out_dir=None)
    assert r["model"] == "callable" and r["bound"] is None and "result_file" not in r
    assert r["cost"]["nfe"] == 2

    def masked(n, seq_len, nfe, seed):  # leaves a mask id (27) in the output
        return torch.full((n, seq_len), 27)

    with pytest.raises(ValueError, match="outside"):
        evaluate.run_eval(masked, num_samples=4, seq_len=L, out_dir=None, cost=False,
                          data_dir=env / "data", manifest_path=env / "m.json")

    def wrong_shape(n, seq_len, nfe, seed):
        return torch.zeros(n, seq_len - 1, dtype=torch.long)

    with pytest.raises(ValueError, match="shape"):
        evaluate.run_eval(wrong_shape, num_samples=4, seq_len=L, out_dir=None, cost=False,
                          data_dir=env / "data", manifest_path=env / "m.json")


def test_bound_hook_dict_components(env):
    class S(UniformSampler):
        name = "withparts"

        def bound_bpc(self, tokens, seed):
            n = len(tokens)
            return {"bound_bpc": np.full(n, 1.5), "uncorrected_bpc": torch.full((n,), 1.7),
                    "credit_bpc": np.full(n, 0.2)}

    r = evaluate.run_eval(S(), num_samples=8, seq_len=L, bound=True, n_boot=10, cost=False,
                          data_dir=env / "data", manifest_path=env / "m.json", out_dir=None)
    assert r["bound"]["bound_bpc"]["value"] == 1.5
    assert r["bound"]["uncorrected_bpc"]["value"] == pytest.approx(1.7)
    assert r["bound"]["credit_bpc"]["value"] == pytest.approx(0.2)
