"""Sample metrics for the DNA and codon modalities (``scripts/eval_bio.py``).

Every quality number is reported next to a diversity number (on OWT, lower temperature or more
redraft lowered perplexity by cutting diversity).

Both modalities are reduced to nucleotide strings for the k-mer and GC metrics: DNA rows as they
are (N breaks k-mers), codon rows as the codons between BOS and the first EOS / PAD / special
(a special token or mask inside a gene body also breaks it).

* ``kmer_js``: Jensen-Shannon divergence (bits, in [0, 1]) between the k-mer spectra (k = 3..6)
  of the samples and of held-out data; ``kmer_entropy``: entropy (bits) of the samples' pooled
  k-mer distribution, next to the held-out value (diversity);
* ``gc``: per-sample GC fraction (of A/C/G/T); mean, sd and the Wasserstein-1 distance to the
  held-out distribution;
* ``unigram_entropy``: mean per-sample entropy (bits) of the token distribution (DNA: A/C/G/T/N;
  codons: codon tokens of the gene body);
* codons only: ``no_internal_stop`` (share of samples whose gene body, of at least 2 codons, has no
  stop codon before its last codon), ``short_body_frac`` (body under 2 codons), ``tail_codon_frac``
  (codon tokens after the body, i.e. junk after a stray special), ``well_formed`` (BOS, ATG start,
  stop codon, EOS, then only PAD), codon-usage cosine similarity and JS divergence (all codon
  tokens), gene-length distribution (W1 distance, codons);
* diversity across samples: ``unique_rows_frac``, ``pairwise_identity`` (random pairs);
* ``train_overlap``: share of the samples' 32-mers (DNA) / 10-codon runs that occur in a set of
  training rows (memorisation; compare with the held-out data's own value).

k-mers, GC and codon usage of codon rows use every codon run of a row, not only the gene body, so
junk after a stray PAD / EOS is counted.
"""

from __future__ import annotations

import math

import numpy as np

from . import codon_data as C
from . import dna_data as D

KS = (3, 4, 5, 6)


# --------------------------------------------------------------------------
# reduction to nucleotide segments
# --------------------------------------------------------------------------
def _runs(row: np.ndarray, ok: np.ndarray) -> list[np.ndarray]:
    """Maximal runs of ``row`` where ``ok`` is true (vectorized run boundaries)."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], ok.astype(np.int8), [0]))))
    return [row[a:b].astype(np.int64) for a, b in zip(edges[::2], edges[1::2])]


def dna_segments(row) -> list[np.ndarray]:
    """A DNA row -> runs of A/C/G/T (0..3) split at N or any other id."""
    row = np.asarray(row)
    return _runs(row, row < 4)


def gene_body(row) -> np.ndarray:
    """Codon ids after a leading BOS, up to the first non-codon token."""
    row = np.asarray(row)
    i = 1 if len(row) and row[0] == C.BOS_ID else 0
    j = i
    while j < len(row) and row[j] < 64:
        j += 1
    return row[i:j].astype(np.int64)


def codon_runs(row) -> list[np.ndarray]:
    """Every maximal run of codon tokens (< 64) in a row, split at BOS / EOS / PAD / mask. The
    first run is the gene body of a well-formed row; later runs are junk the metrics must see."""
    row = np.asarray(row)
    return _runs(row, row < 64)


def codons_to_bases(cod: np.ndarray) -> np.ndarray:
    cod = np.asarray(cod, dtype=np.int64)
    return np.stack([cod // 16, (cod // 4) % 4, cod % 4], axis=1).ravel() if len(cod) else np.zeros(0, np.int64)


def segments(rows, modality: str) -> list[list[np.ndarray]]:
    if modality == "dna":
        return [dna_segments(r) for r in rows]
    return [[codons_to_bases(run) for run in codon_runs(r)] for r in rows]


# --------------------------------------------------------------------------
# k-mers and GC
# --------------------------------------------------------------------------
def kmer_counts(segs_per_row, k: int) -> np.ndarray:
    counts = np.zeros(4 ** k, dtype=np.int64)
    w = 4 ** np.arange(k - 1, -1, -1)
    for segs in segs_per_row:
        for s in segs:
            if len(s) < k:
                continue
            idx = np.lib.stride_tricks.sliding_window_view(s, k) @ w
            counts += np.bincount(idx, minlength=4 ** k)
    return counts


def entropy_bits(counts) -> float:
    p = np.asarray(counts, dtype=np.float64)
    p = p[p > 0] / p.sum() if p.sum() else p[p > 0]
    return float(-(p * np.log2(p)).sum()) if len(p) else 0.0


def js_divergence(a, b) -> float:
    """Jensen-Shannon divergence in bits between two count vectors (0 = identical, 1 = disjoint)."""
    p = np.asarray(a, dtype=np.float64)
    q = np.asarray(b, dtype=np.float64)
    if p.sum() == 0 or q.sum() == 0:
        return float("nan")
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def kl(x, y):
        nz = x > 0
        return float((x[nz] * np.log2(x[nz] / y[nz])).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def gc_fractions(segs_per_row) -> np.ndarray:
    out = []
    for segs in segs_per_row:
        s = np.concatenate(segs) if segs else np.zeros(0, np.int64)
        out.append(np.isin(s, (1, 2)).mean() if len(s) else np.nan)
    return np.asarray(out, dtype=np.float64)


def wasserstein1(a, b) -> float:
    """W1 distance between two 1-D empirical distributions (NaNs dropped)."""
    a = np.sort(np.asarray(a, dtype=np.float64)[~np.isnan(a)])
    b = np.sort(np.asarray(b, dtype=np.float64)[~np.isnan(b)])
    if not len(a) or not len(b):
        return float("nan")
    grid = np.linspace(0, 1, 2001)[1:-1]
    return float(np.abs(np.quantile(a, grid) - np.quantile(b, grid)).mean())


def unigram_entropy(rows, modality: str) -> float:
    ents = []
    for r in rows:
        toks = np.asarray(r) if modality == "dna" else gene_body(r)
        if len(toks):
            ents.append(entropy_bits(np.bincount(toks.astype(np.int64))))
    return float(np.mean(ents)) if ents else float("nan")


# --------------------------------------------------------------------------
# codon-specific
# --------------------------------------------------------------------------
def gene_checks(row) -> dict:
    """``internal_stops`` in the gene body (stops before its last codon), ``well_formed`` (BOS,
    ATG, stop, EOS, then only PAD), ``codons`` in the body, ``tail_codons`` (codon tokens after
    the body: junk after a stray special)."""
    row = np.asarray(row)
    body = gene_body(row)
    n_stop_internal = int(np.isin(body[:-1], C.STOP_IDS).sum()) if len(body) > 1 else 0
    end = 1 + len(body) if len(row) and row[0] == C.BOS_ID else len(body)
    tail = row[end:]
    well = (len(row) > 0 and row[0] == C.BOS_ID and len(body) >= 2 and body[0] == C.START_ID
            and body[-1] in C.STOP_IDS and n_stop_internal == 0 and len(tail) > 0 and tail[0] == C.EOS_ID
            and bool((tail[1:] == C.PAD_ID).all()))
    return {"internal_stops": n_stop_internal, "well_formed": bool(well), "codons": len(body),
            "tail_codons": int((tail < 64).sum())}


def codon_usage(rows) -> np.ndarray:
    """Codon counts over every codon token of the rows (all runs)."""
    counts = np.zeros(64, dtype=np.int64)
    for r in rows:
        r = np.asarray(r)
        counts += np.bincount(r[r < 64].astype(np.int64), minlength=64)[:64]
    return counts


# --------------------------------------------------------------------------
# diversity across samples and overlap with the training data
# --------------------------------------------------------------------------
OVERLAP_K = {"dna": 32, "codon": 10}  # 32 bp (64-bit code) / 10 codons (60-bit code)
OVERLAP_BASE = {"dna": 4, "codon": 64}


def kgram_codes(segs, k: int, base: int) -> np.ndarray:
    """Exact uint64 codes of every k-gram inside the segments (base**k <= 2**64)."""
    w = (np.uint64(base) ** np.arange(k - 1, -1, -1, dtype=np.uint64)).astype(np.uint64)
    out = [np.lib.stride_tricks.sliding_window_view(s.astype(np.uint64), k) @ w for s in segs if len(s) >= k]
    return np.concatenate(out) if out else np.zeros(0, np.uint64)


def overlap_units(rows, modality: str) -> list[np.ndarray]:
    if modality == "dna":
        return [s for r in rows for s in dna_segments(r)]
    return [run for r in rows for run in codon_runs(r)]


def diversity(rows, modality: str, pairs: int = 300, seed: int = 0) -> dict:
    """Share of distinct rows, and mean identity of random row pairs (positions where both rows
    are PAD are left out for codons)."""
    rows = np.asarray(rows)
    n = len(rows)
    out = {"unique_rows_frac": len({r.tobytes() for r in rows}) / max(n, 1)}
    if n < 2:
        return out | {"pairwise_identity": float("nan")}
    rng = np.random.default_rng(seed)
    a = rng.integers(0, n, pairs)
    b = (a + rng.integers(1, n, pairs)) % n
    ids = []
    for i, j in zip(a, b):
        keep = np.ones(rows.shape[1], bool) if modality == "dna" else ~((rows[i] == C.PAD_ID) & (rows[j] == C.PAD_ID))
        ids.append(float((rows[i][keep] == rows[j][keep]).mean()) if keep.any() else 1.0)
    return out | {"pairwise_identity": float(np.mean(ids))}


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else float("nan")


# --------------------------------------------------------------------------
# all metrics
# --------------------------------------------------------------------------
class Reference:
    """Held-out statistics, computed once per modality. ``train_rows`` (optional): rows whose
    k-grams (``OVERLAP_K``) form the set for the train-overlap share (memorisation check)."""

    def __init__(self, rows, modality: str, train_rows=None):
        self.modality = modality
        self.train_codes = None
        if train_rows is not None:
            k, base = OVERLAP_K[modality], OVERLAP_BASE[modality]
            self.train_codes = np.unique(kgram_codes(overlap_units(train_rows, modality), k, base))
        segs = segments(rows, modality)
        self.kmers = {k: kmer_counts(segs, k) for k in KS}
        self.gc = gc_fractions(segs)
        self.unigram_entropy = unigram_entropy(rows, modality)
        if modality == "codon":
            self.usage = codon_usage(rows)
            self.checks = [gene_checks(r) for r in rows]
            self.lengths = np.array([c["codons"] for c in self.checks], dtype=np.float64)

    def summary(self) -> dict:
        out = {"train_set_kgrams": None if self.train_codes is None else int(len(self.train_codes)),
               "gc_mean": float(np.nanmean(self.gc)), "gc_sd": float(np.nanstd(self.gc)),
               "unigram_entropy": self.unigram_entropy,
               **{f"kmer_entropy_{k}": entropy_bits(self.kmers[k]) for k in KS}}
        if self.modality == "codon":
            out |= {"no_internal_stop": float(np.mean([c["internal_stops"] == 0 for c in self.checks])),
                    "well_formed": float(np.mean([c["well_formed"] for c in self.checks])),
                    "length_mean": float(self.lengths.mean())}
        return out


def train_overlap(rows, ref: Reference) -> float:
    """Share of the rows' k-grams that occur in the train set of ``ref`` (nan without one)."""
    if ref.train_codes is None:
        return float("nan")
    k, base = OVERLAP_K[ref.modality], OVERLAP_BASE[ref.modality]
    codes = kgram_codes(overlap_units(rows, ref.modality), k, base)
    if not len(codes):
        return float("nan")
    pos = np.searchsorted(ref.train_codes, codes)
    pos = np.minimum(pos, len(ref.train_codes) - 1)
    return float((ref.train_codes[pos] == codes).mean()) if len(ref.train_codes) else 0.0


def sample_metrics(rows, ref: Reference) -> dict:
    rows = np.asarray(rows)
    m = ref.modality
    segs = segments(rows, m)
    out = {**diversity(rows, m), "train_overlap": train_overlap(rows, ref)}
    for k in KS:
        kc = kmer_counts(segs, k)
        out[f"kmer_js_{k}"] = js_divergence(kc, ref.kmers[k])
        out[f"kmer_entropy_{k}"] = entropy_bits(kc)
    gc = gc_fractions(segs)
    out |= {"gc_mean": float(np.nanmean(gc)), "gc_sd": float(np.nanstd(gc)), "gc_w1": wasserstein1(gc, ref.gc),
            "unigram_entropy": unigram_entropy(rows, m)}
    if m == "dna":
        out["n_frac"] = float((rows == D.N_ID).mean())
    else:
        checks = [gene_checks(r) for r in rows]
        lengths = np.array([c["codons"] for c in checks], dtype=np.float64)
        usage = codon_usage(rows)
        real = [c for c in checks if c["codons"] >= 2]  # a stop share over empty bodies means nothing
        out |= {"no_internal_stop": float(np.mean([c["internal_stops"] == 0 for c in real])) if real else float("nan"),
                "short_body_frac": float(np.mean([c["codons"] < 2 for c in checks])),
                "tail_codon_frac": float(np.mean([c["tail_codons"] > 0 for c in checks])),
                "well_formed": float(np.mean([c["well_formed"] for c in checks])),
                "codon_usage_cosine": cosine(usage, ref.usage), "codon_usage_js": js_divergence(usage, ref.usage),
                "length_mean": float(lengths.mean()), "length_w1": wasserstein1(lengths, ref.lengths)}
    return out


__all__ = ["Reference", "sample_metrics", "diversity", "train_overlap", "codon_runs", "kgram_codes", "js_divergence", "kmer_counts", "gene_checks", "gene_body",
           "dna_segments", "codons_to_bases", "wasserstein1", "entropy_bits", "KS", "math"]
