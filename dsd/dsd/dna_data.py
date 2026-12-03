"""Human reference genome (hg38) in the HyenaDNA / Caduceus split, as length-1024 windows.

    python -m dsd.dna_data --out-dir data/dna                     # download, tokenize, window
    python -m dsd.dna_data --out-dir data/dna --splits valid test # held-out splits only (fast)

Source and split (the same files HyenaDNA and Caduceus use for pretraining):

* ``hg38.ml.fa.gz``: the GRCh38 primary assembly as used by Basenji / Enformer
  (``https://storage.googleapis.com/basenji_barnyard2/``).
* ``sequences_human.bed``: 38,171 intervals of 131,072 bp, each labelled
  ``train`` / ``valid`` / ``test`` (34,021 / 2,213 / 1,937). The split is by
  interval, not by chromosome: held-out regions do not overlap training
  regions, but they come from the same chromosomes (chr14 occurs only in test,
  chrX only in valid / test).

Tokens: ``A C G T N`` -> ``0 1 2 3 4`` (soft-masked lowercase repeats are
upper-cased, every other IUPAC code becomes N); the model adds the mask id 5.
The Basenji intervals overlap heavily inside each split (in train about half the
bp lie in two intervals, shifted by 63 bp mod 1024; splits never overlap each
other), so overlapping intervals of a split are merged first and the union is
cut into consecutive, non-overlapping windows of ``seq_len`` bp: every base of
a split occurs in at most one window. Windows that run past the chromosome end,
and windows that are entirely N, are dropped (counts and unique bp in the
manifest). An interval on a chromosome missing from the FASTA is an error.

Outputs in ``--out-dir``: ``{train,valid,test}.npy`` ((N, seq_len) uint8) and
``manifest.json`` (counts, N and GC fractions, source sha256).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np

from . import PROJECT_ROOT

BASE_URL = "https://storage.googleapis.com/basenji_barnyard2"
FASTA_NAME = "hg38.ml.fa.gz"
BED_NAME = "sequences_human.bed"
ALPHABET = "ACGTN"
VOCAB_SIZE = 5
N_ID = 4
MASK_ID = 5
SEQ_LEN = 1024
SPLITS = ("train", "valid", "test")
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "dna"

# byte -> token: ACGT (either case) -> 0..3, everything else -> N
_LUT = np.full(256, N_ID, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i


def encode(seq: bytes | str) -> np.ndarray:
    """DNA string -> uint8 token ids."""
    if isinstance(seq, str):
        seq = seq.encode("ascii")
    return _LUT[np.frombuffer(seq, dtype=np.uint8)]


def decode(ids) -> str:
    return "".join(ALPHABET[int(i)] for i in np.asarray(ids).ravel())


def read_bed(path: Path) -> list[tuple[str, int, int, str]]:
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        chrom, start, end, split = line.split("\t")[:4]
        out.append((chrom, int(start), int(end), split))
    return out


def read_fasta(path: Path, keep: set[str] | None = None) -> dict[str, np.ndarray]:
    """{chromosome: uint8 tokens}; gzip or plain; only names in ``keep`` if given."""
    opener = gzip.open if str(path).endswith(".gz") else open
    seqs, name, parts = {}, None, []

    def flush():
        if name is not None and (keep is None or name in keep):
            seqs[name] = encode(b"".join(parts))

    with opener(path, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                flush()
                name, parts = line[1:].split()[0].decode(), []
            elif keep is None or name in keep:
                parts.append(line.rstrip(b"\r\n"))
    flush()
    return seqs


def merge_intervals(intervals) -> list[tuple[str, int, int, str]]:
    """Union of overlapping / touching intervals per (chromosome, split). The Basenji intervals
    overlap heavily within a split (about half of the train bp twice, shifted by 63 bp mod 1024);
    windowing the union keeps every base once. Splits never overlap each other."""
    by_key: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for chrom, start, end, split in intervals:
        by_key.setdefault((chrom, split), []).append((start, end))
    out = []
    for (chrom, split), ivs in sorted(by_key.items()):
        ivs.sort()
        cs, ce = ivs[0]
        for s, e in ivs[1:]:
            if s <= ce:
                ce = max(ce, e)
            else:
                out.append((chrom, cs, ce, split))
                cs, ce = s, e
        out.append((chrom, cs, ce, split))
    return out


def windows_for(intervals, genome: dict[str, np.ndarray], seq_len: int = SEQ_LEN,
                strict: bool = True) -> tuple[np.ndarray, dict]:
    """Non-overlapping windows of every interval (merge overlapping intervals first).
    Returns ((N, seq_len) uint8, stats). ``strict``: an interval on a chromosome that is not in
    the FASTA is an error (a naming mismatch would silently empty the split)."""
    rows, past_end, all_n, missing = [], 0, 0, 0
    for chrom, start, end, _ in intervals:
        if chrom not in genome:
            if strict:
                raise ValueError(f"interval on {chrom}, which is not in the FASTA (names: {sorted(genome)[:5]}...)")
            missing += 1
            continue
        g = genome[chrom]
        for s in range(start, end - seq_len + 1, seq_len):
            if s < 0 or s + seq_len > len(g):
                past_end += 1
                continue
            w = g[s: s + seq_len]
            if (w == N_ID).all():
                all_n += 1
                continue
            rows.append(w)
    arr = np.stack(rows) if rows else np.zeros((0, seq_len), np.uint8)
    return arr, {"windows": int(len(arr)), "dropped_past_chrom_end": past_end, "dropped_all_n": all_n,
                 "intervals_missing_chrom": missing}


def split_stats(arr: np.ndarray) -> dict:
    if not len(arr):
        return {}
    # chunked: bincount converts to int64, 8x the uint8 array at once
    counts = np.zeros(VOCAB_SIZE, dtype=np.float64)
    for i in range(0, len(arr), 65536):
        counts += np.bincount(np.asarray(arr[i: i + 65536]).ravel(), minlength=VOCAB_SIZE)[:VOCAB_SIZE]
    acgt = counts[:4].sum()
    return {"n_frac": float(counts[N_ID] / counts.sum()), "gc_frac_of_acgt": float((counts[1] + counts[2]) / max(acgt, 1)),
            "token_freq": (counts / counts.sum()).round(6).tolist()}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw_dir: Path) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in (FASTA_NAME, BED_NAME):
        dest = raw_dir / name
        if not dest.exists():
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(f"{BASE_URL}/{name}") as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 24)
            tmp.rename(dest)
        out[name] = dest
    return out


def prepare(out_dir: Path, raw_dir: Path | None = None, splits=SPLITS, seq_len: int = SEQ_LEN,
            fasta: Path | None = None, bed: Path | None = None, strict: bool = True) -> dict:
    """Download (unless ``fasta`` / ``bed`` are given), window and write the splits."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if fasta is None or bed is None:
        files = download(Path(raw_dir) if raw_dir else out_dir / "raw")
        fasta, bed = files[FASTA_NAME], files[BED_NAME]
    raw_intervals = read_bed(bed)
    intervals = merge_intervals(raw_intervals)
    chroms = {c for c, _, _, s in intervals if s in splits}
    genome = read_fasta(fasta, keep=chroms)
    manifest = {"source": {"fasta": f"{BASE_URL}/{FASTA_NAME}", "bed": f"{BASE_URL}/{BED_NAME}",
                           "fasta_sha256": _sha256(fasta), "bed_sha256": _sha256(bed)},
                "alphabet": ALPHABET, "mask_id": MASK_ID, "seq_len": seq_len,
                "split": "HyenaDNA/Caduceus (Basenji) intervals", "splits": {}}
    for split in splits:
        arr, stats = windows_for([iv for iv in intervals if iv[3] == split], genome, seq_len, strict)
        np.save(out_dir / f"{split}.npy", arr)
        merged = [iv for iv in intervals if iv[3] == split]
        manifest["splits"][split] = {**stats, "intervals": sum(iv[3] == split for iv in raw_intervals),
                                     "merged_intervals": len(merged),
                                     "interval_bp": int(sum(e - s for _, s, e, sp in raw_intervals if sp == split)),
                                     "unique_bp": int(sum(e - s for _, s, e, _ in merged)), **split_stats(arr)}
        del arr
        print(f"{split}: {stats['windows']:,} windows", flush=True)
    old = out_dir / "manifest.json"
    if old.exists():  # keep the entries of splits prepared earlier
        prev = json.loads(old.read_text())
        manifest["splits"] = {**prev.get("splits", {}), **manifest["splits"]}
    old.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_dna(split: str, data_dir: str | Path = DEFAULT_DATA_DIR, mmap: bool = True) -> np.ndarray:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    return np.load(Path(data_dir) / f"{split}.npy", mmap_mode="r" if mmap else None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    p.add_argument("--seq-len", type=int, default=SEQ_LEN)
    a = p.parse_args(argv)
    m = prepare(Path(a.out_dir), a.raw_dir and Path(a.raw_dir), a.splits, a.seq_len)
    print(json.dumps(m["splits"], indent=2))


if __name__ == "__main__":
    main()
