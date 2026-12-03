import math

import numpy as np
import pytest
import torch

from text8_pipeline import metrics as M
from text8_pipeline.cost import measure_cost
from text8_pipeline.data import encode


def test_as_ids_validation():
    assert M.as_ids(torch.zeros(2, 3, dtype=torch.long)).shape == (2, 3)
    with pytest.raises(ValueError):
        M.as_ids(np.zeros(5, dtype=np.int64))
    with pytest.raises(ValueError):
        M.as_ids(np.full((2, 3), 27))  # e.g. a leftover mask id
    with pytest.raises(ValueError):
        M.as_ids(np.zeros((2, 3), dtype=np.float32))


def test_unigram_entropy_hand_values():
    assert M.unigram_entropy(np.zeros((3, 8), dtype=np.int64)) == 0.0
    assert M.unigram_entropy(np.array([[0, 1, 0, 1]])) == pytest.approx(1.0)
    assert M.unigram_entropy(np.array([[0, 1, 2, 3]])) == pytest.approx(2.0)
    # counts 2,1,1 -> 1.5 bits
    assert M.unigram_entropy(np.array([[0, 0, 1, 2]])) == pytest.approx(1.5)
    full = np.tile(np.arange(27), (2, 1))
    assert M.unigram_entropy(full) == pytest.approx(math.log2(27))


def test_pooled_vs_per_sequence_entropy():
    x = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
    assert M.unigram_entropy(x) == pytest.approx(1.0)
    assert list(M.entropy_bits(M.unigram_counts(x))) == [0.0, 0.0]
    res = M.compute_metrics(x, n_boot=0)
    assert res["unigram_entropy_bits"]["value"] == pytest.approx(1.0)
    assert res["unigram_entropy_bits_per_seq"]["value"] == 0.0


def test_distinct_and_repetition_hand_values():
    aaaa = encode("aaaaaaaa")[None]  # 5 4-grams, 1 distinct
    assert M.distinct_ngrams_per_seq(aaaa, 4)[0] == 1
    assert M.distinct_fraction_per_seq(aaaa, 4)[0] == pytest.approx(1 / 5)
    assert M.repetition_per_seq(aaaa, 4)[0] == pytest.approx(4 / 5)

    abc = encode("abcdefgh")[None]  # all 5 distinct
    assert M.distinct_fraction_per_seq(abc, 4)[0] == 1.0
    assert M.repetition_per_seq(abc, 4)[0] == 0.0

    # "abcdabcd": 4-grams abcd bcda cdab dabc abcd -> 4 distinct of 5
    rep = encode("abcdabcd")[None]
    assert M.distinct_ngrams_per_seq(rep, 4)[0] == 4
    assert M.repetition_per_seq(rep, 4)[0] == pytest.approx(1 / 5)
    # bigrams: ab bc cd da ab bc cd -> 4 distinct of 7
    assert M.distinct_ngrams_per_seq(rep, 2)[0] == 4


def test_pooled_distinct():
    x = np.concatenate([encode("abcdefgh")[None], encode("abcdefgh")[None], encode("aaaaaaaa")[None]])
    assert M.pooled_distinct(x, 4) == (6, 15)
    res = M.compute_metrics(x, n_boot=0)
    assert res["dist4_pooled"]["value"] == pytest.approx(6 / 15)
    assert res["dist4_pooled"]["distinct"] == 6
    assert res["dist4_per_seq"]["value"] == pytest.approx((1 + 1 + 1 / 5) / 3)


def test_long_ngrams_use_exact_multi_key_path():
    # n = 16 > 13 chars per key. Period-16 sequence of length 48:
    # 33 windows, 16 distinct -> repetition 17/33.
    period = encode("abcdefghijklmnop")
    x = np.tile(period, 3)[None]
    assert len(M.ngram_keys(x, 16)) == 2
    assert M.distinct_ngrams_per_seq(x, 16)[0] == 16
    assert M.repetition_per_seq(x, 16)[0] == pytest.approx(17 / 33)
    assert M.pooled_distinct(np.concatenate([x, x]), 16) == (16, 66)
    # windows that differ only in the second key (last 3 chars) must be distinct
    a = encode("aaaaaaaaaaaaaaab" + "aaaaaaaaaaaaaaac")[None]
    assert M.distinct_ngrams_per_seq(a, 16)[0] == 17
    # and windows that differ only in the first key
    b = encode("baaaaaaaaaaaaaaa" + "caaaaaaaaaaaaaaa")[None]
    assert M.distinct_ngrams_per_seq(b, 16)[0] == 17


def test_distinct_matches_bruteforce():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 3, size=(20, 40))
    for n in (1, 4, 8, 16, 20):
        brute = [len({tuple(r[i : i + n]) for i in range(40 - n + 1)}) for r in x]
        assert list(M.distinct_ngrams_per_seq(x, n)) == brute
        pooled = len({tuple(r[i : i + n]) for r in x for i in range(40 - n + 1)})
        assert M.pooled_distinct(x, n)[0] == pooled


def test_max_char_run():
    x = np.stack([encode("aabbbbcd"), encode("abcdefgh"), encode("zzzzzzzz"), encode("abccccc ")])
    assert list(M.max_char_run_per_seq(x)) == [4, 1, 8, 5]


def test_ngram_longer_than_sequence_raises():
    with pytest.raises(ValueError):
        M.ngram_keys(np.zeros((1, 3), dtype=np.int64), 4)


def test_bootstrap_mean():
    const = M.bootstrap_mean(np.full(50, 2.5), n_boot=200, seed=0)
    assert const["value"] == 2.5 and const["ci_low"] == pytest.approx(2.5) and const["se"] == pytest.approx(0)
    rng = np.random.default_rng(1)
    v = rng.normal(0.0, 1.0, size=2000)
    r = M.bootstrap_mean(v, n_boot=1000, seed=0)
    assert r["value"] == pytest.approx(v.mean())
    assert r["ci_low"] < r["value"] < r["ci_high"]
    assert r["se"] == pytest.approx(v.std(ddof=1) / math.sqrt(len(v)), rel=0.1)
    assert M.bootstrap_mean(v, n_boot=1000, seed=0) == r  # seeded
    assert M.bootstrap_mean(v, n_boot=1000, seed=1) != r
    assert set(M.bootstrap_mean(v, n_boot=0)) == {"value"}


def test_bootstrap_weights_rows_sum_to_n():
    ws = list(M.bootstrap_weights(7, 25, seed=0, chunk=10))
    assert [len(w) for w in ws] == [10, 10, 5]
    assert all((w.sum(axis=1) == 7).all() for w in ws)


def test_compute_metrics_full():
    rng = np.random.default_rng(0)
    p = np.arange(1, 28) / np.arange(1, 28).sum()  # non-uniform, like text
    x = rng.choice(27, size=(200, 64), p=p)
    bpc = rng.normal(4.7, 0.1, size=200)
    res = M.compute_metrics(x, bpc, n_boot=200, seed=3)
    assert set(res) == {"eval_bpc", "unigram_entropy_bits", "unigram_entropy_bits_per_seq",
                        "dist4_pooled", "dist4_per_seq", "rep8", "rep16", "max_char_run"}
    assert res["eval_bpc"]["value"] == pytest.approx(bpc.mean())
    for k, v in res.items():
        if k == "dist4_pooled":
            assert "ci_low" not in v and v["se"] >= 0
            continue
        assert v["ci_low"] <= v["value"] <= v["ci_high"], k
    assert res["unigram_entropy_bits"]["value"] == pytest.approx(-(p * np.log2(p)).sum(), abs=0.01)
    assert res["rep16"]["value"] == 0.0
    assert M.compute_metrics(x, bpc, n_boot=200, seed=3) == res
    with pytest.raises(ValueError):
        M.compute_metrics(x, bpc[:10])


def test_cost_harness():
    calls = []

    def fn(n, L, nfe, seed):
        calls.append((n, L, nfe, seed))
        return torch.zeros(n, L, dtype=torch.long)

    r = measure_cost(fn, batch_size=4, seq_len=8, nfe=3, n_batches=3, warmup=2, seed=10)
    assert len(calls) == 5 and len({c[3] for c in calls}) == 5
    assert all(c[:3] == (4, 8, 3) for c in calls)
    assert r["latency_s_mean"] > 0 and r["latency_s_min"] <= r["latency_s_median"]
    assert r["tokens_per_sec"] == pytest.approx(32 / r["latency_s_mean"])
    assert r["peak_memory_mb"] is None and r["process_peak_rss_mb"] > 0
    assert r["hardware"]["device"] == "cpu"
    with pytest.raises(ValueError):
        measure_cost(lambda n, L, nfe, seed: torch.zeros(n, L + 1), 2, 8, 1, n_batches=1, warmup=0)
