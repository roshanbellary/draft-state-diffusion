"""Human protein-coding sequences (Ensembl CDS) as codon tokens, one gene per row.

    python -m dsd.codon_data --out-dir data/codon

Source: Ensembl release 116, ``Homo_sapiens.GRCh38.cds.all.fa.gz``.

Filtering (counts of every rule in the manifest):

* primary assembly only (``chromosome:GRCh38:...``); patch / haplotype scaffolds carry second
  copies of genes under other gene ids and would leak across a gene-level split; mitochondrial
  genes dropped (another genetic code);
* ``gene_biotype`` and ``transcript_biotype`` both ``protein_coding``;
* a complete CDS: only A/C/G/T, length a multiple of 3, starts with ATG, ends with a stop codon
  (TAA / TAG / TGA) and has no other in-frame stop;
* one transcript per gene: the longest CDS (ties: smallest transcript id).

Split: by gene id, 90 / 5 / 5 for train / valid / test, from a hash of the id (stable across
Ensembl versions of the same gene), so isoforms of one gene never cross sets. Genes with a
byte-identical CDS are one group (hash of the smallest id); near-identical paralogs are not
clustered, so some held-out genes have close relatives in train (the manifest counts groups).

Tokens: the 64 codons are ``16 b1 + 4 b2 + b3`` with A, C, G, T = 0..3 (stop codons TAA 48,
TAG 50, TGA 56); ``BOS`` 64, ``EOS`` 65, ``PAD`` 66; the model adds the mask id 67. A row is
``[BOS] codon_1 ... codon_n [EOS] [PAD] ...`` of length ``seq_len`` (1024). A CDS with more than
``seq_len - 2`` codons is cropped to its first ``seq_len - 1`` codons and gets no EOS (flagged in
``{split}_meta.json``), so EOS always means "the gene ends here". Every position is scored in
training, padding included, so the model learns gene lengths.

Outputs: ``{train,valid,test}.npy`` ((N, seq_len) uint8), ``{split}_meta.json`` (gene id,
transcript id, symbol, number of codons, cropped) and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from . import PROJECT_ROOT

ENSEMBL_RELEASE = 116
URL = (f"https://ftp.ensembl.org/pub/release-{ENSEMBL_RELEASE}/fasta/homo_sapiens/cds/"
       "Homo_sapiens.GRCh38.cds.all.fa.gz")
BASES = "ACGT"
CODONS = [a + b + c for a in BASES for b in BASES for c in BASES]
CODON_ID = {c: i for i, c in enumerate(CODONS)}
STOP_CODONS = ("TAA", "TAG", "TGA")
STOP_IDS = tuple(CODON_ID[c] for c in STOP_CODONS)
START_ID = CODON_ID["ATG"]
BOS_ID, EOS_ID, PAD_ID = 64, 65, 66
VOCAB_SIZE = 67
MASK_ID = 67
SPECIALS = {BOS_ID: "<bos>", EOS_ID: "<eos>", PAD_ID: "<pad>"}
SEQ_LEN = 1024
SPLITS = ("train", "valid", "test")
SPLIT_FRACTIONS = (0.90, 0.05, 0.05)
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "codon"


def parse_header(line: str) -> dict:
    """``>ENST.. cds chromosome:GRCh38:21:..:..:-1 gene:ENSG.. key:value ...`` -> dict."""
    parts = line[1:].split()
    out = {"transcript": parts[0], "location": parts[2] if len(parts) > 2 else ""}
    for p in parts[3:]:
        if ":" in p:
            k, v = p.split(":", 1)
            if k in ("gene", "gene_biotype", "transcript_biotype", "gene_symbol"):
                out[k] = v
    return out


def read_cds_fasta(path: Path):
    """Yield (header dict, sequence str)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    head, parts = None, []
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if head is not None:
                    yield parse_header(head), "".join(parts)
                head, parts = line.strip(), []
            else:
                parts.append(line.strip())
    if head is not None:
        yield parse_header(head), "".join(parts)


def check_cds(seq: str) -> str | None:
    """None if ``seq`` is a complete CDS, else the name of the first rule it breaks."""
    seq = seq.upper()
    if set(seq) - set(BASES):
        return "non_acgt"
    if len(seq) % 3 or len(seq) < 6:
        return "length_not_multiple_of_3"
    if not seq.startswith("ATG"):
        return "no_start_codon"
    codons = [seq[i:i + 3] for i in range(0, len(seq), 3)]
    if codons[-1] not in STOP_CODONS:
        return "no_stop_codon"
    if any(c in STOP_CODONS for c in codons[:-1]):
        return "internal_stop"
    return None


def select_genes(records) -> tuple[list[dict], dict]:
    """Filter and keep the longest valid CDS per gene. Returns (genes sorted by id, counts)."""
    counts = Counter()
    best: dict[str, dict] = {}
    for h, seq in records:
        counts["records"] += 1
        if not h.get("location", "").startswith("chromosome:"):
            counts["dropped_not_primary_assembly"] += 1
            continue
        if h["location"].startswith("chromosome:GRCh38:MT:"):  # vertebrate mitochondrial code differs
            counts["dropped_mitochondrial"] += 1
            continue
        if h.get("gene_biotype") != "protein_coding" or h.get("transcript_biotype") != "protein_coding":
            counts["dropped_not_protein_coding"] += 1
            continue
        bad = check_cds(seq)
        if bad:
            counts[f"dropped_{bad}"] += 1
            continue
        gene = h["gene"].split(".")[0]
        cand = {"gene": gene, "transcript": h["transcript"].split(".")[0], "symbol": h.get("gene_symbol", ""),
                "seq": seq.upper()}
        cur = best.get(gene)
        if cur is None or (len(cand["seq"]), cur["transcript"]) > (len(cur["seq"]), cand["transcript"]):
            best[gene] = cand
        counts["valid_transcripts"] += 1
    genes = [best[g] for g in sorted(best)]
    counts["genes"] = len(genes)
    return genes, dict(counts)


def gene_split(gene_id: str) -> str:
    """Deterministic split of a gene id (hash of the unversioned id)."""
    u = int.from_bytes(hashlib.sha256(gene_id.encode()).digest()[:8], "big") / 2 ** 64
    return SPLITS[0] if u < SPLIT_FRACTIONS[0] else SPLITS[1] if u < SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1] else SPLITS[2]


def split_groups(genes: list[dict]) -> tuple[dict[str, str], dict]:
    """gene id -> split, with genes that have a byte-identical CDS kept together: each group of
    identical sequences is split by the hash of its smallest gene id. Near-identical paralogs
    (e.g. histone, olfactory-receptor families) are not grouped (no clustering)."""
    by_seq: dict[str, list[str]] = {}
    for g in genes:
        by_seq.setdefault(g["seq"], []).append(g["gene"])
    out, shared = {}, 0
    for ids in by_seq.values():
        split = gene_split(min(ids))
        shared += len(ids) if len(ids) > 1 else 0
        for gid in ids:
            out[gid] = split
    return out, {"genes_in_identical_cds_groups": shared,
                 "identical_cds_groups": sum(len(v) > 1 for v in by_seq.values())}


def encode_codons(seq: str) -> np.ndarray:
    return np.array([CODON_ID[seq[i:i + 3]] for i in range(0, len(seq), 3)], dtype=np.uint8)


def to_row(seq: str, seq_len: int = SEQ_LEN) -> tuple[np.ndarray, bool]:
    """CDS -> ([BOS] codons [EOS] [PAD]..., cropped)."""
    cod = encode_codons(seq)
    row = np.full(seq_len, PAD_ID, dtype=np.uint8)
    row[0] = BOS_ID
    if len(cod) <= seq_len - 2:
        row[1: 1 + len(cod)] = cod
        row[1 + len(cod)] = EOS_ID
        return row, False
    row[1:] = cod[: seq_len - 1]
    return row, True


def decode_row(row) -> list[str]:
    """Codon strings of a row, BOS/EOS/PAD as named tokens."""
    return [SPECIALS.get(int(t), CODONS[int(t)] if int(t) < 64 else "<mask>") for t in np.asarray(row).ravel()]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / URL.rsplit("/", 1)[1]
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(URL) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 22)
        tmp.rename(dest)
    return dest


def prepare(out_dir: Path, raw_dir: Path | None = None, seq_len: int = SEQ_LEN, fasta: Path | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta = fasta or download(Path(raw_dir) if raw_dir else out_dir / "raw")
    genes, counts = select_genes(read_cds_fasta(fasta))
    assign, group_counts = split_groups(genes)
    manifest = {"source": {"url": URL, "ensembl_release": ENSEMBL_RELEASE, "sha256": _sha256(fasta)},
                "filter_counts": counts, "seq_len": seq_len, "vocab_size": VOCAB_SIZE, "mask_id": MASK_ID,
                "specials": {v: k for k, v in SPECIALS.items()},
                "split": "by gene id hash, 90/5/5; genes with an identical CDS share a split", **group_counts,
                "splits": {}}
    for split in SPLITS:
        sel = [g for g in genes if assign[g["gene"]] == split]
        rows, meta = [], []
        for g in sel:
            row, cropped = to_row(g["seq"], seq_len)
            rows.append(row)
            meta.append({"gene": g["gene"], "transcript": g["transcript"], "symbol": g["symbol"],
                         "codons": len(g["seq"]) // 3, "cropped": cropped})
        arr = np.stack(rows) if rows else np.zeros((0, seq_len), np.uint8)
        np.save(out_dir / f"{split}.npy", arr)
        (out_dir / f"{split}_meta.json").write_text(json.dumps(meta))
        lens = np.array([m["codons"] for m in meta]) if meta else np.zeros(0)
        manifest["splits"][split] = {"genes": len(sel), "cropped": int(sum(m["cropped"] for m in meta)),
                                     "codons_total": int(lens.sum()),
                                     "codons_median": float(np.median(lens)) if len(lens) else None,
                                     "pad_frac": float((arr == PAD_ID).mean()) if len(arr) else None}
        print(f"{split}: {len(sel):,} genes", flush=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_codon(split: str, data_dir: str | Path = DEFAULT_DATA_DIR, mmap: bool = True) -> np.ndarray:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    return np.load(Path(data_dir) / f"{split}.npy", mmap_mode="r" if mmap else None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--seq-len", type=int, default=SEQ_LEN)
    a = p.parse_args(argv)
    m = prepare(Path(a.out_dir), a.raw_dir and Path(a.raw_dir), a.seq_len)
    print(json.dumps({"filter_counts": m["filter_counts"], "splits": m["splits"]}, indent=2))


if __name__ == "__main__":
    main()
