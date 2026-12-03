"""OpenWebText in MDLM's ``data=openwebtext-split`` format (length-1024 blocks).

    python -m dsd.owt_data --out-dir data/owt --workers 30          # download, tokenize, group
    python -m dsd.owt_data --out-dir data/owt --splits valid        # validation only (fast)

Conventions, read from upstream ``kuleshov-group/mdlm`` ``dataloader.py``
(``get_dataset`` / ``_group_texts``, ``wrap: True``):

* Source: the Hugging Face dataset ``Skylion007/openwebtext`` (alias
  ``openwebtext``), one split of 8,013,769 documents. Upstream uses
  ``train[:-100000]`` for training and ``train[-100000:]`` for validation
  (the "test" perplexity of the MDLM paper is on this validation split).
* Tokenizer: ``gpt2`` (50,257 ids), no special tokens added by the tokenizer.
  Every document gets ``EOS`` appended. For GPT-2, ``BOS == EOS == 50256``.
* Grouping: upstream maps ``_group_texts`` with ``batched=True``, i.e. over
  batches of 1,000 consecutive documents. The token streams of a batch are
  concatenated and cut into chunks of ``1024 - 2`` tokens; the incomplete last
  chunk of **each batch** is dropped; every chunk becomes
  ``[BOS] chunk [EOS]``. Documents are not shuffled before grouping.
* The mask is id 50257 (not in the data); the model's vocabulary is 50,258.

One thing cannot be reproduced exactly: upstream runs the map with
``num_proc = number of CPUs``, which splits the split into that many
contiguous shards before batching, so the 1,000-document batch boundaries
(and hence which tail tokens are dropped) depend on the machine it ran on.
Here batches start at the first document of each split (``num_proc = 1``).
The difference is in which ~0.05% of tokens are dropped and where block
boundaries fall inside documents.

Sliver (small disks, CPU checks): ``--sliver-docs N`` downloads only the last parquet file
(about 300 MB, deleted afterwards unless ``--keep-raw``) and writes ``valid.npy`` from the last N
documents of the validation split, grouped the same way (batch boundaries counted from the first
of those N documents). BlockGen's mirror ``jdeschena/openwebtext`` has the same documents in the
same order (spot-checked at offsets 0, 4,000,000 and 8,013,768), so the split is the one the
released BlockGen checkpoints were validated on.

    python -m dsd.owt_data --out-dir data/owt_sliver --sliver-docs 2000

Outputs in ``--out-dir``: ``valid.npy`` and ``train.npy`` ((N, 1024) uint16)
and ``manifest.json`` (counts, sha256, source revision). Intermediate token
streams are kept in ``--work-dir`` (default ``<out-dir>/work``) so an
interrupted run resumes; delete it afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from . import PROJECT_ROOT

DATASET_REPO = "Skylion007/openwebtext"
DATASET_REVISION = "79d93d786212f7344586290adb811d4ae6a1762c"
NUM_FILES = 80
TOKENIZER = "gpt2"
VOCAB_SIZE = 50257  # GPT-2 ids; the model adds one mask id
EOS_ID = 50256
BOS_ID = 50256
MASK_ID = 50257
SEQ_LEN = 1024
VALID_DOCS = 100_000
GROUP_BATCH = 1000  # documents per ``datasets.map(batched=True)`` batch
SPLITS = ("train", "valid")
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "owt"

_TOKENIZER = None


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(TOKENIZER)
    return _TOKENIZER


# --------------------------------------------------------------------------
# grouping (pure numpy; tested without any download)
# --------------------------------------------------------------------------
def group_batch(tokens: np.ndarray, seq_len: int = SEQ_LEN, bos: int = BOS_ID, eos: int = EOS_ID) -> np.ndarray:
    """Upstream ``_group_texts`` for one batch: ``tokens`` is the concatenation
    of the batch's documents (each already ending in EOS)."""
    body = seq_len - 2
    n = len(tokens) // body
    out = np.empty((n, seq_len), dtype=np.uint16)
    out[:, 0], out[:, -1] = bos, eos
    out[:, 1:-1] = np.asarray(tokens[: n * body]).reshape(n, body)
    return out


def blocks_per_batch(doc_lens: np.ndarray, seq_len: int = SEQ_LEN, batch: int = GROUP_BATCH) -> np.ndarray:
    """Number of blocks each consecutive ``batch`` documents produce."""
    doc_lens = np.asarray(doc_lens, dtype=np.int64)
    starts = np.arange(0, len(doc_lens), batch)
    return np.add.reduceat(doc_lens, starts) // (seq_len - 2) if len(doc_lens) else np.zeros(0, np.int64)


def group_documents(docs: list, seq_len: int = SEQ_LEN, batch: int = GROUP_BATCH) -> np.ndarray:
    """Reference implementation for small inputs: ``docs`` are token lists
    WITHOUT the trailing EOS."""
    out = []
    for i in range(0, len(docs), batch):
        flat = np.concatenate([np.append(np.asarray(d, dtype=np.int64), EOS_ID) for d in docs[i: i + batch]])
        out.append(group_batch(flat, seq_len))
    return np.concatenate(out) if out else np.zeros((0, seq_len), np.uint16)


# --------------------------------------------------------------------------
# download + tokenize
# --------------------------------------------------------------------------
def parquet_name(i: int) -> str:
    return f"plain_text/train-{i:05d}-of-{NUM_FILES:05d}.parquet"


def download(raw_dir: Path, files: list[int]) -> None:
    from huggingface_hub import hf_hub_download

    for i in files:
        if not (raw_dir / parquet_name(i)).exists():
            hf_hub_download(DATASET_REPO, parquet_name(i), repo_type="dataset",
                            revision=DATASET_REVISION, local_dir=str(raw_dir))


def _tokenize_file(args) -> tuple[int, int, int]:
    """One parquet file -> ``tok-XXXXX.bin`` (flat uint16, EOS after every
    document) and ``len-XXXXX.npy`` (tokens per document incl. EOS)."""
    i, raw_dir, work_dir = args
    tok_path, len_path = Path(work_dir) / f"tok-{i:05d}.bin", Path(work_dir) / f"len-{i:05d}.npy"
    if tok_path.exists() and len_path.exists():
        lens = np.load(len_path)
        return i, len(lens), int(lens.sum())
    import pyarrow.parquet as pq

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = get_tokenizer()
    lens = []
    tmp = tok_path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pf = pq.ParquetFile(Path(raw_dir) / parquet_name(i))
        for rb in pf.iter_batches(batch_size=GROUP_BATCH, columns=["text"]):
            ids = tok(rb.column(0).to_pylist(), add_special_tokens=False,
                      return_attention_mask=False)["input_ids"]
            for d in ids:
                a = np.empty(len(d) + 1, dtype=np.uint16)
                a[:-1], a[-1] = d, EOS_ID
                f.write(a.tobytes())
                lens.append(len(d) + 1)
    lens = np.asarray(lens, dtype=np.uint32)
    np.save(len_path, lens)
    tmp.rename(tok_path)
    return i, len(lens), int(lens.sum())


def _write_split(name: str, out_dir: Path, work_dir: Path, file_lens: list, doc_lo: int, doc_hi: int) -> dict:
    """Group documents [doc_lo, doc_hi) of the global order into blocks."""
    all_lens = np.concatenate(file_lens)
    per_batch = blocks_per_batch(all_lens[doc_lo:doc_hi])
    n_blocks = int(per_batch.sum())
    path = out_dir / f"{name}.npy"
    out = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint16,
                                    shape=(n_blocks, SEQ_LEN))
    row, buf, buf_docs, g = 0, [], 0, 0
    kept = 0
    for i, lens in enumerate(file_lens):
        n_docs = len(lens)
        lo, hi = max(doc_lo - g, 0), min(doc_hi - g, n_docs)
        if lo < hi:
            toks = np.memmap(work_dir / f"tok-{i:05d}.bin", dtype=np.uint16, mode="r")
            offs = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])
            d = lo
            while d < hi:
                take = min(GROUP_BATCH - buf_docs, hi - d)
                buf.append(np.asarray(toks[offs[d]: offs[d + take]]))
                buf_docs += take
                d += take
                if buf_docs == GROUP_BATCH:
                    blk = group_batch(np.concatenate(buf))
                    out[row: row + len(blk)] = blk
                    row += len(blk)
                    kept += len(blk) * (SEQ_LEN - 2)
                    buf, buf_docs = [], 0
        g += n_docs
    if buf_docs:
        blk = group_batch(np.concatenate(buf))
        out[row: row + len(blk)] = blk
        row += len(blk)
        kept += len(blk) * (SEQ_LEN - 2)
    assert row == n_blocks, (row, n_blocks)
    out.flush()
    del out
    path.with_suffix(".tmp.npy").rename(path)
    return {"documents": int(doc_hi - doc_lo), "tokens_incl_eos": int(all_lens[doc_lo:doc_hi].sum()),
            "blocks": n_blocks, "tokens_kept": int(kept), "sha256": sha256_file(path)}


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def prepare(out_dir: Path, work_dir: Path, raw_dir: Path, workers: int, splits=SPLITS,
            valid_docs: int = VALID_DOCS) -> dict:
    out_dir, work_dir, raw_dir = Path(out_dir), Path(work_dir), Path(raw_dir)
    for d in (out_dir, work_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)
    import pyarrow.parquet as pq

    t0 = time.time()
    download(raw_dir, list(range(NUM_FILES)))
    rows = [pq.ParquetFile(raw_dir / parquet_name(i)).metadata.num_rows for i in range(NUM_FILES)]
    total = int(sum(rows))
    print(f"downloaded {NUM_FILES} files, {total:,} documents ({time.time() - t0:.0f}s)", flush=True)
    # validation is the last `valid_docs` documents: only the files that hold them are needed for it
    cum = np.concatenate([[0], np.cumsum(rows)])
    first_valid_file = int(np.searchsorted(cum, total - valid_docs, side="right") - 1)
    need = list(range(NUM_FILES)) if "train" in splits else list(range(first_valid_file, NUM_FILES))
    get_tokenizer()  # fetch once before forking
    with mp.Pool(min(workers, len(need))) as pool:
        for i, n, t in pool.imap_unordered(_tokenize_file, [(i, str(raw_dir), str(work_dir)) for i in need]):
            assert n == rows[i], (i, n, rows[i])
            print(f"tokenized file {i:02d}: {n:,} docs, {t:,} tokens ({time.time() - t0:.0f}s)", flush=True)
    file_lens = [np.load(work_dir / f"len-{i:05d}.npy") if i in need else np.zeros(rows[i], np.uint32)
                 for i in range(NUM_FILES)]
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({
        "dataset": DATASET_REPO, "revision": DATASET_REVISION, "documents": total,
        "tokenizer": TOKENIZER, "seq_len": SEQ_LEN, "bos_id": BOS_ID, "eos_id": EOS_ID, "mask_id": MASK_ID,
        "valid_docs": valid_docs, "group_batch": GROUP_BATCH,
        "format": "MDLM data=openwebtext-split, wrap=True: [BOS] + 1022 tokens of 'doc EOS doc EOS ...' + [EOS], "
                  "grouped per 1000 consecutive documents, per-batch remainder dropped, num_proc=1 batch boundaries",
    })
    manifest.setdefault("splits", {})
    bounds = {"train": (0, total - valid_docs), "valid": (total - valid_docs, total)}
    for name in splits:
        manifest["splits"][name] = _write_split(name, out_dir, work_dir, file_lens, *bounds[name])
        print(f"{name}: {manifest['splits'][name]} ({time.time() - t0:.0f}s)", flush=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# --------------------------------------------------------------------------
# loading / decoding
# --------------------------------------------------------------------------
def load_owt(split: str, data_dir: str | Path = DEFAULT_DATA_DIR, mmap: bool = True) -> np.ndarray:
    """(N, 1024) uint16 blocks of a split."""
    if split not in SPLITS:
        raise ValueError(f"unknown OpenWebText split {split!r} (have {SPLITS})")
    path = Path(data_dir) / f"{split}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m dsd.owt_data --out-dir {data_dir}` first")
    return np.load(path, mmap_mode="r" if mmap else None)


def decode(ids, tokenizer=None, mask_text: str = "[PAD]") -> list[str]:
    """Token ids (n, L) -> text exactly as upstream's ``tokenizer.batch_decode(sample)``:
    special tokens are kept, so BOS/EOS appear as ``<|endoftext|>``, and the
    ``clean_up_tokenization_spaces`` post-processing is applied (it was the
    default for GPT-2 in the transformers 4.38 that upstream pins; transformers
    5 refuses it for BPE tokenizers, so it is re-implemented in
    ``clean_up_tokenization``). Upstream adds ``[PAD]`` to the GPT-2
    tokenizer, which takes id 50257, the same id the model uses as its mask;
    a left-over mask therefore decodes to ``[PAD]``."""
    tokenizer = tokenizer or get_tokenizer()
    ids = np.asarray(ids).astype(np.int64)
    kw = {"clean_up_tokenization_spaces": False}
    if not (ids == MASK_ID).any():
        return [clean_up_tokenization(s) for s in tokenizer.batch_decode(ids.tolist(), **kw)]
    out = []
    for row in ids:
        cuts = np.flatnonzero(row == MASK_ID)
        parts, lo = [], 0
        for c in cuts:
            parts.append(tokenizer.decode(row[lo:c].tolist(), **kw))
            lo = c + 1
        parts.append(tokenizer.decode(row[lo:].tolist(), **kw))
        out.append(clean_up_tokenization(mask_text.join(parts)))
    return out


def clean_up_tokenization(s: str) -> str:
    """``PreTrainedTokenizerBase.clean_up_tokenization`` of transformers 4.x."""
    return (s.replace(" .", ".").replace(" ?", "?").replace(" !", "!").replace(" ,", ",")
            .replace(" ' ", "'").replace(" n't", "n't").replace(" 'm", "'m").replace(" 's", "'s")
            .replace(" 've", "'ve").replace(" 're", "'re"))


def prepare_sliver(out_dir: Path, docs: int, keep_raw: bool = False) -> dict:
    """``valid.npy`` from the last ``docs`` documents of the validation split (last parquet file only)."""
    import pyarrow.parquet as pq

    out_dir = Path(out_dir)
    raw_dir = out_dir / "raw"
    old = out_dir / "manifest.json"
    if (old.exists() and not json.loads(old.read_text()).get("sliver")) or (out_dir / "train.npy").exists():
        raise FileExistsError(f"{out_dir} holds a full OpenWebText preparation; use another --out-dir for a sliver")
    out_dir.mkdir(parents=True, exist_ok=True)
    last = NUM_FILES - 1
    download(raw_dir, [last])
    pf = pq.ParquetFile(raw_dir / parquet_name(last))
    n_rows = pf.metadata.num_rows
    if not 0 < docs <= min(n_rows, VALID_DOCS):
        raise ValueError(f"--sliver-docs must be in (0, {min(n_rows, VALID_DOCS)}]")
    texts = pf.read(columns=["text"]).column(0).to_pylist()[n_rows - docs:]
    tok = get_tokenizer()
    ids = []
    for i in range(0, len(texts), GROUP_BATCH):
        ids += tok(texts[i: i + GROUP_BATCH], add_special_tokens=False, return_attention_mask=False)["input_ids"]
    blocks = group_documents(ids)
    path = out_dir / "valid.npy"
    np.save(path, blocks)
    if not keep_raw:
        (raw_dir / parquet_name(last)).unlink()
    manifest = {
        "dataset": DATASET_REPO, "revision": DATASET_REVISION, "tokenizer": TOKENIZER, "seq_len": SEQ_LEN,
        "bos_id": BOS_ID, "eos_id": EOS_ID, "mask_id": MASK_ID, "sliver": True,
        "source_file": parquet_name(last), "documents": docs,
        "note": f"last {docs} documents of the validation split (= last {docs} of the dataset); "
                "grouped like upstream with batch boundaries counted from the first of them",
        "splits": {"valid": {"documents": docs, "blocks": int(len(blocks)), "sha256": sha256_file(path)}},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--work-dir", default=None)
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    p.add_argument("--sliver-docs", type=int, default=0,
                   help="only the last N validation documents, from the last parquet file")
    p.add_argument("--keep-raw", action="store_true", help="keep the downloaded parquet file (sliver mode)")
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    if a.sliver_docs:
        print(json.dumps(prepare_sliver(out, a.sliver_docs, a.keep_raw), indent=2))
        return
    m = prepare(out, Path(a.work_dir or out / "work"), Path(a.raw_dir or out / "raw"), a.workers, tuple(a.splits))
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
