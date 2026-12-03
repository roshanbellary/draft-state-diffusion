"""Sample-quality metrics on an (N, L) array of generated token ids.

All metrics are numpy-only and take ids in [0, 27).

Definitions
-----------
unigram_entropy_bits          entropy (bits) of the character distribution
                              pooled over all N*L generated characters.
                              Compare with the same quantity on test blocks.
unigram_entropy_bits_per_seq  mean over sequences of the within-sequence
                              character entropy (lower than pooled; sensitive
                              to per-sample collapse that pooling can hide).
dist4_pooled                  Dist-4: distinct character 4-grams over all
                              samples / total 4-grams (N*(L-3)). Depends on N,
                              so compare only at equal N (the reference is
                              computed on the same number of test blocks).
dist4_per_seq                 mean over sequences of (distinct 4-grams in the
                              sequence) / (L-3).
rep{n}                        repetition: mean over sequences of the fraction
                              of character n-grams that already occurred
                              earlier in the same sequence
                              (= 1 - distinct/total within the sequence).
                              Reported for n = 8 and n = 16.
max_char_run                  mean over sequences of the longest run of one
                              repeated character.
eval_bpc                      mean over sequences of the frozen evaluator's
                              bits per character (computed in evaluator.py).

Uncertainty: nonparametric bootstrap over generated sequences (resampling
whole sequences with replacement), percentile 95% interval + bootstrap SE.
This is sampling uncertainty within one checkpoint only; it says nothing
about training-seed variation. Exception: dist4_pooled gets a bootstrap SE
but no percentile interval (distinct-type counts are biased under resampling).
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .data import VOCAB_SIZE

_MAX_CHARS_PER_KEY = 13  # 27**13 < 2**63
REP_NS = (8, 16)


def as_ids(samples, vocab_size: int = VOCAB_SIZE) -> np.ndarray:
    """Validate and convert samples to an int64 numpy array of shape (N, L)."""
    if hasattr(samples, "detach"):
        samples = samples.detach().cpu().numpy()
    x = np.asarray(samples)
    if x.ndim != 2:
        raise ValueError(f"samples must have shape (N, L), got {x.shape}")
    if not np.issubdtype(x.dtype, np.integer):
        raise ValueError(f"samples must be integer token ids, got dtype {x.dtype}")
    x = x.astype(np.int64, copy=False)
    if x.size and (x.min() < 0 or x.max() >= vocab_size):
        raise ValueError(
            f"samples contain ids outside [0, {vocab_size}) "
            f"(min {x.min()}, max {x.max()}); leftover mask/special tokens?"
        )
    return x


# --------------------------------------------------------------------------
# entropy
# --------------------------------------------------------------------------
def unigram_counts(x: np.ndarray, vocab_size: int = VOCAB_SIZE) -> np.ndarray:
    """Per-sequence character counts, shape (N, vocab_size)."""
    n = x.shape[0]
    flat = (x + vocab_size * np.arange(n)[:, None]).ravel()
    return np.bincount(flat, minlength=n * vocab_size).reshape(n, vocab_size)


def entropy_bits(counts: np.ndarray) -> np.ndarray | float:
    """Entropy in bits of count vectors along the last axis."""
    counts = np.asarray(counts, dtype=np.float64)
    tot = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, tot, out=np.zeros_like(counts), where=tot > 0)
    logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
    h = -(p * logp).sum(axis=-1)
    return float(h) if h.ndim == 0 else h


def unigram_entropy(x: np.ndarray) -> float:
    return float(entropy_bits(unigram_counts(x).sum(axis=0)))


# --------------------------------------------------------------------------
# n-grams
# --------------------------------------------------------------------------
def ngram_keys(x: np.ndarray, n: int, vocab_size: int = VOCAB_SIZE) -> list[np.ndarray]:
    """Exact integer keys of every n-gram window.

    Returns a list of int64 arrays of shape (N, L-n+1); two windows are the
    same n-gram iff all their keys agree. One key for n <= 13, more otherwise.
    """
    if n < 1 or x.shape[1] < n:
        raise ValueError(f"need 1 <= n <= L, got n={n}, L={x.shape[1]}")
    win = sliding_window_view(x, n, axis=1)  # (N, M, n)
    keys = []
    for s in range(0, n, _MAX_CHARS_PER_KEY):
        part = win[..., s : s + _MAX_CHARS_PER_KEY]
        powers = vocab_size ** np.arange(part.shape[-1] - 1, -1, -1, dtype=np.int64)
        keys.append(part @ powers)
    return keys


def distinct_ngrams_per_seq(x: np.ndarray, n: int) -> np.ndarray:
    """Number of distinct n-grams inside each sequence, shape (N,)."""
    keys = ngram_keys(x, n)
    if len(keys) == 1:
        s = np.sort(keys[0], axis=1)
        new = s[:, 1:] != s[:, :-1]
    else:
        order = np.lexsort(tuple(reversed(keys)), axis=1)
        new = np.zeros((x.shape[0], keys[0].shape[1] - 1), dtype=bool)
        for k in keys:
            s = np.take_along_axis(k, order, axis=1)
            new |= s[:, 1:] != s[:, :-1]
    return 1 + new.sum(axis=1)


def distinct_fraction_per_seq(x: np.ndarray, n: int) -> np.ndarray:
    """distinct n-grams / total n-grams within each sequence, shape (N,)."""
    return distinct_ngrams_per_seq(x, n) / (x.shape[1] - n + 1)


def repetition_per_seq(x: np.ndarray, n: int) -> np.ndarray:
    """Fraction of n-grams that repeat an earlier n-gram of the same sequence."""
    return 1.0 - distinct_fraction_per_seq(x, n)


def pooled_distinct(x: np.ndarray, n: int) -> tuple[int, int]:
    """(number of distinct n-grams over all sequences, total n-grams)."""
    keys = ngram_keys(x, n)
    if len(keys) == 1:
        distinct = len(np.unique(keys[0]))
    else:
        distinct = len(np.unique(np.stack([k.ravel() for k in keys], axis=1), axis=0))
    return int(distinct), int(keys[0].size)


def max_char_run_per_seq(x: np.ndarray) -> np.ndarray:
    """Length of the longest run of one repeated character in each sequence."""
    n, L = x.shape
    pos = np.arange(L)
    is_start = np.ones((n, L), dtype=bool)
    is_start[:, 1:] = x[:, 1:] != x[:, :-1]
    run_start = np.maximum.accumulate(np.where(is_start, pos, 0), axis=1)
    return (pos - run_start + 1).max(axis=1)


# --------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------
def bootstrap_weights(n: int, n_boot: int, seed: int, chunk: int = 100):
    """Yield (chunk, n) arrays of multinomial resampling counts.

    Row b gives how many times each of the n sequences appears in bootstrap
    replicate b (rows sum to n).
    """
    rng = np.random.default_rng(seed)
    p = np.full(n, 1.0 / n)
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        yield rng.multinomial(n, p, size=b)
        done += b


def _summ(value: float, boots: np.ndarray | None) -> dict:
    out = {"value": float(value)}
    if boots is not None and len(boots) > 1:
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.update(ci_low=float(lo), ci_high=float(hi), se=float(np.std(boots, ddof=1)))
    return out


def bootstrap_mean(values, n_boot: int = 1000, seed: int = 0) -> dict:
    """Mean of per-sequence values with a bootstrap-over-sequences 95% CI."""
    v = np.asarray(values, dtype=np.float64)
    boots = None
    if n_boot > 0 and len(v) > 1:
        boots = np.concatenate([w @ v / len(v) for w in bootstrap_weights(len(v), n_boot, seed)])
    return _summ(v.mean(), boots)


# --------------------------------------------------------------------------
# all metrics
# --------------------------------------------------------------------------
def compute_metrics(samples, eval_bpc_per_seq=None, n_boot: int = 1000, seed: int = 0) -> dict:
    """All sample-quality metrics for an (N, L) id array.

    Returns {metric: {"value", "ci_low", "ci_high", "se", ...}}. The same
    bootstrap replicates are used for every metric. ``eval_bpc_per_seq`` is
    the (N,) output of ``evaluator.score_bpc`` (omit to skip evaluator BPC).
    ``n_boot=0`` disables the bootstrap (point estimates only).
    """
    x = as_ids(samples)
    n, L = x.shape
    if n == 0:
        raise ValueError("no samples")

    counts = unigram_counts(x)
    per_seq = {
        "unigram_entropy_bits_per_seq": entropy_bits(counts),
        "dist4_per_seq": distinct_fraction_per_seq(x, 4),
        "max_char_run": max_char_run_per_seq(x).astype(np.float64),
    }
    for r in REP_NS:
        if L >= r:
            per_seq[f"rep{r}"] = repetition_per_seq(x, r)
    if eval_bpc_per_seq is not None:
        bpc = np.asarray(eval_bpc_per_seq, dtype=np.float64)
        if bpc.shape != (n,):
            raise ValueError(f"eval_bpc_per_seq must have shape ({n},), got {bpc.shape}")
        per_seq["eval_bpc"] = bpc

    keys4 = ngram_keys(x, 4)[0]
    total4 = keys4.size
    distinct4 = len(np.unique(keys4))

    boots = {k: [] for k in per_seq}
    boots["unigram_entropy_bits"] = []
    boots["dist4_pooled"] = []
    if n_boot > 0 and n > 1:
        V = np.stack([per_seq[k] for k in per_seq], axis=1)  # (N, K)
        present = np.zeros(VOCAB_SIZE**4, dtype=bool)
        for w in bootstrap_weights(n, n_boot, seed):
            means = w @ V / n
            for j, k in enumerate(per_seq):
                boots[k].append(means[:, j])
            boots["unigram_entropy_bits"].append(entropy_bits(w @ counts))
            d = np.empty(len(w))
            for b in range(len(w)):
                present[:] = False
                present[keys4[w[b] > 0].ravel()] = True
                d[b] = present.sum() / total4
            boots["dist4_pooled"].append(d)
        boots = {k: np.concatenate(v) for k, v in boots.items()}
    else:
        boots = {k: None for k in boots}

    out = {k: _summ(v.mean(), boots[k]) for k, v in per_seq.items()}
    out["unigram_entropy_bits"] = _summ(entropy_bits(counts.sum(axis=0)), boots["unigram_entropy_bits"])
    # A type count is biased downward under resampling (a replicate holds only
    # ~63% of the distinct sequences), so a percentile interval would not even
    # cover the point estimate. Report the bootstrap SE (spread) only.
    out["dist4_pooled"] = {"value": distinct4 / total4, "distinct": int(distinct4), "total": int(total4)}
    if boots["dist4_pooled"] is not None:
        out["dist4_pooled"]["se"] = float(np.std(boots["dist4_pooled"], ddof=1))
    return dict(sorted(out.items()))
