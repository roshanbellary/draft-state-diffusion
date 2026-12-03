"""LM1B (One Billion Word benchmark), prepared the way MDLM's ``data=lm1b`` does it.

    python -m dsd.lm1b_data --out-dir data/lm1b                    # download + tokenize
    python -m dsd.lm1b_data --out-dir data/lm1b --source parquet    # from the HF parquet mirror

Upstream recipe (``kuleshov-group/mdlm``: ``configs/data/lm1b.yaml``, ``dataloader.py``):

  * data: the HF ``lm1b`` builder, i.e. the statmt.org r13output tarball;
    train = ``training-monolingual.tokenized.shuffled/news.en-*`` (30,301,028
    sentences), test = ``heldout-monolingual.tokenized.shuffled/news.en.heldout-*``
    (306,688 sentences). Upstream validates on **test** (there is no LM1B
    validation split).
  * each line is stripped, passed through ``lm1b_detokenizer`` (copied verbatim
    below), then tokenized with ``bert-base-uncased``, ``add_special_tokens=True``,
    ``padding='max_length'``, ``truncation=True``, ``max_length=128``: one
    sentence per example, ``[CLS] ... [SEP] [PAD]*`` (``wrap: False``).
  * the loss is averaged over non-pad positions (``attention_mask``); pad
    positions are still noised and fed to the network.

Here: the same, written as an (N, 128) uint16 array per split (``train.npy``,
``test.npy``) plus ``manifest.json``. Pad id is 0, and 0 never occurs inside a
sentence, so ``ids != 0`` is upstream's ``attention_mask``.

Deviation: tokenization uses ``BertTokenizerFast`` (upstream uses the slow
``BertTokenizer``; under transformers >= 5 that class is ``BertTokenizerLegacy``) because the slow one needs hours on 30M sentences. The two
are checked against each other on ``--check-slow`` sentences of each split and
the mismatch count is stored in the manifest.

``lm1b_detokenizer`` is copied from MDLM (https://github.com/kuleshov-group/mdlm,
``dataloader.py``), Copyright 2024 Cornell University, Apache License 2.0; see
../NOTICE and ../third_party/LICENSE-MDLM-Apache-2.0.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import multiprocessing as mp
import os
import re
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import PROJECT_ROOT

TOKENIZER_NAME = "bert-base-uncased"
VOCAB_SIZE = 30522
PAD_ID, CLS_ID, SEP_ID = 0, 101, 102
SEQ_LEN = 128
SPLITS = ("train", "test")
EXPECTED_COUNTS = {"train": 30_301_028, "test": 306_688}

TARBALL_URL = ("http://www.statmt.org/lm-benchmark/"
               "1-billion-word-language-modeling-benchmark-r13output.tar.gz")
TARBALL_SHA256 = "01ba60381110baf7f189dfd2b8374de371e8c9a340835793f190bdae9e90a34e"  # HF lm1b checksums.txt
_TOP = "1-billion-word-language-modeling-benchmark-r13output"
SPLIT_PATTERNS = {
    "train": f"{_TOP}/training-monolingual.tokenized.shuffled/news.en-*",
    "test": f"{_TOP}/heldout-monolingual.tokenized.shuffled/news.en.heldout-*",
}
PARQUET_REPO = "dvruette/lm1b"  # data-only mirror of the HF builder output, same counts

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "lm1b"
CHUNK = 50_000  # sentences per tokenization task


# --------------------------------------------------------------------------
# upstream detokenizer (verbatim)
# --------------------------------------------------------------------------
def lm1b_detokenizer(x):
    x = x.replace('http : / / ', 'http://')
    x = x.replace('https : / / ', 'https://')
    x = re.sub(r' \'(\w+)', r"'\1", x)
    x = re.sub(r' (\w+) \. ', r' \1. ', x)
    x = re.sub(r' (\w+) \.$', r' \1.', x)
    x = x.replace(' ? ', '? ')
    x = re.sub(r' \?$', '?', x)
    x = x.replace(' ! ', '! ')
    x = re.sub(r' \!$', '!', x)
    x = x.replace(' , ', ', ')
    x = x.replace(' : ', ': ')
    x = x.replace(' ; ', '; ')
    x = x.replace(' / ', '/')
    x = re.sub(r'\" ([^\"]+) \"', r'"\1"', x)
    x = re.sub(r'\' ([^\']+) \'', r"'\1'", x)
    x = re.sub(r'\( ([^\(\)]+) \)', r"(\1)", x)
    x = re.sub(r'\[ ([^\[\]]+) \]', r"[\1]", x)
    x = x.replace('$ ', '$')
    x = x.replace('£ ', '£')
    return x


# --------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------
def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url} -> {dest}", flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def iter_tarball(path: Path):
    """Yield (split, sentence) in archive order, exactly the lines the HF
    builder yields (``line.decode('utf-8').strip()``)."""
    with tarfile.open(path, "r|gz") as tf:
        for member in tf:
            split = next((s for s, pat in SPLIT_PATTERNS.items() if fnmatch.fnmatch(member.name, pat)), None)
            if split is None or not member.isfile():
                continue
            f = tf.extractfile(member)
            for line in f:
                yield split, line.decode("utf-8").strip()


def iter_parquet(files: dict[str, list[Path]]):
    import pyarrow.parquet as pq

    for split in SPLITS:
        for path in sorted(files[split]):
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(columns=["text"], batch_size=65_536):
                for text in batch.column(0).to_pylist():
                    yield split, text


def parquet_files(cache_dir: Path) -> dict[str, list[Path]]:
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(PARQUET_REPO, repo_type="dataset", cache_dir=str(cache_dir),
                                  allow_patterns=["data/*.parquet"]))
    return {s: sorted((root / "data").glob(f"{s}-*.parquet")) for s in SPLITS}


# --------------------------------------------------------------------------
# tokenization
# --------------------------------------------------------------------------
_TOK = None


def _get_tokenizer(fast: bool = True):
    import transformers

    if fast:
        cls = transformers.BertTokenizerFast
    else:  # transformers >= 5 aliases BertTokenizer to the fast class; the Python one is *Legacy
        cls = getattr(transformers, "BertTokenizerLegacy", transformers.BertTokenizer)
        if cls is transformers.BertTokenizerFast:
            raise RuntimeError("no pure-Python BertTokenizer available for the fast-vs-slow check")
    return cls.from_pretrained(TOKENIZER_NAME)


def encode(texts: list[str], tokenizer) -> np.ndarray:
    """Upstream's non-wrapped LM1B encoding of raw lines -> (n, 128) uint16."""
    texts = [lm1b_detokenizer(t) for t in texts]
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    out = tokenizer(texts, max_length=SEQ_LEN, padding="max_length", truncation=True,
                    add_special_tokens=True, return_attention_mask=False, return_token_type_ids=False)
    return np.asarray(out["input_ids"], dtype=np.uint16)


def _worker(task):
    global _TOK
    if _TOK is None:
        os.environ.setdefault("RAYON_NUM_THREADS", "1")  # one thread per worker process
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        _TOK = _get_tokenizer(fast=True)
    split, texts = task
    return split, encode(texts, _TOK)


def _chunks(stream, chunk: int):
    buf = {s: [] for s in SPLITS}
    for split, text in stream:
        buf[split].append(text)
        if len(buf[split]) >= chunk:
            yield split, buf[split]
            buf[split] = []
    for split in SPLITS:
        if buf[split]:
            yield split, buf[split]


def tokenize_stream(stream, out_dir: Path, counts: dict[str, int], workers: int,
                    chunk: int = CHUNK) -> dict[str, int]:
    """Tokenize (split, sentence) pairs in parallel into ``<split>.npy``.

    ``counts`` sizes the output arrays; a mismatch with the stream raises.
    Returns the number of sentences written per split.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {s: np.lib.format.open_memmap(out_dir / f"{s}.npy.tmp", mode="w+", dtype=np.uint16,
                                           shape=(counts[s], SEQ_LEN)) for s in SPLITS}
    pos = {s: 0 for s in SPLITS}
    t0 = time.time()
    ctx = mp.get_context("spawn")
    tasks = _chunks(stream, chunk)
    window = max(1, 2 * workers)  # bounded: Pool.imap would otherwise queue the whole corpus
    with ctx.Pool(workers) if workers > 1 else _InlinePool() as pool:
        while batch := [t for _, t in zip(range(window), tasks)]:
            for split, ids in pool.imap(_worker, batch):
                n = len(ids)
                if pos[split] + n > counts[split]:
                    raise ValueError(f"{split}: more than the expected {counts[split]:,} sentences")
                arrays[split][pos[split]: pos[split] + n] = ids
                pos[split] += n
            print(f"  {pos} sentences  {time.time() - t0:.0f}s", flush=True)
    for s in SPLITS:
        arrays[s].flush()
        del arrays[s]
        if pos[s] != counts[s]:
            raise ValueError(f"{s}: wrote {pos[s]:,} sentences, expected {counts[s]:,}")
        (out_dir / f"{s}.npy.tmp").replace(out_dir / f"{s}.npy")
    return pos


class _InlinePool:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def imap(self, fn, it):
        return map(fn, it)


def check_fast_vs_slow(out_dir: Path, texts: dict[str, tuple[np.ndarray, list[str]]]) -> dict:
    """Re-encode sample sentences with the slow tokenizer upstream uses and
    compare against what was written."""
    slow = _get_tokenizer(fast=False)
    res = {}
    for split, (idx, sents) in texts.items():
        stored = np.load(out_dir / f"{split}.npy", mmap_mode="r")[idx]
        ref = encode(sents, slow)
        res[split] = {"checked": len(idx), "mismatched_rows": int((stored != ref).any(axis=1).sum())}
    return res


def prepare_lm1b(out_dir: str | Path = DEFAULT_DATA_DIR, source: str = "tarball",
                 tarball: str | Path | None = None, workers: int = 8, check_slow: int = 2000,
                 counts: dict[str, int] | None = None, stream=None,
                 verify_sha: bool = True) -> dict:
    """Download (if needed) and tokenize LM1B into ``out_dir``. ``stream`` and
    ``counts`` let tests feed a synthetic (split, sentence) iterator."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = dict(counts or EXPECTED_COUNTS)
    manifest = {"dataset": "lm1b", "recipe": "MDLM data=lm1b (wrap: False)", "tokenizer": TOKENIZER_NAME,
                "tokenizer_impl": "BertTokenizerFast", "seq_len": SEQ_LEN, "vocab_size": VOCAB_SIZE,
                "pad_id": PAD_ID, "cls_id": CLS_ID, "sep_id": SEP_ID, "source": source}

    if stream is None:
        if source == "tarball":
            path = Path(tarball) if tarball else download(TARBALL_URL, out_dir / "raw" / Path(TARBALL_URL).name)
            if verify_sha:
                digest = sha256_file(path)
                if digest != TARBALL_SHA256:
                    raise ValueError(f"sha256 mismatch for {path}: {digest}")
                manifest["tarball_sha256"] = digest
            manifest["tarball"] = TARBALL_URL
            stream = iter_tarball(path)
        elif source == "parquet":
            files = parquet_files(out_dir / "raw")
            manifest["parquet_repo"] = PARQUET_REPO
            manifest["parquet_sha256"] = {s: {p.name: sha256_file(p) for p in fs} for s, fs in files.items()}
            stream = iter_parquet(files)
        else:
            raise ValueError("source must be 'tarball' or 'parquet'")

    # keep a deterministic sample of raw sentences for the slow-tokenizer check
    sample_idx = {s: set(np.linspace(0, counts[s] - 1, min(check_slow, counts[s])).astype(int).tolist())
                  for s in SPLITS} if check_slow else {s: set() for s in SPLITS}
    samples = {s: ([], []) for s in SPLITS}
    seen = {s: 0 for s in SPLITS}

    def tap(it):
        for split, text in it:
            if seen[split] in sample_idx[split]:
                samples[split][0].append(seen[split])
                samples[split][1].append(text)
            seen[split] += 1
            yield split, text

    t0 = time.time()
    written = tokenize_stream(tap(stream), out_dir, counts, workers)
    manifest["counts"] = written
    manifest["tokenize_seconds"] = round(time.time() - t0, 1)

    for s in SPLITS:
        arr = np.load(out_dir / f"{s}.npy", mmap_mode="r")
        manifest[f"{s}_tokens"] = int(sum(int((arr[i: i + 1_000_000] != PAD_ID).sum())
                                          for i in range(0, len(arr), 1_000_000)))
        manifest[f"{s}_truncated"] = int((arr[:, -1] != PAD_ID).sum())
        manifest[f"{s}_npy_sha256"] = sha256_file(out_dir / f"{s}.npy")
    if check_slow:
        manifest["fast_vs_slow_check"] = check_fast_vs_slow(
            out_dir, {s: (np.array(samples[s][0], dtype=np.int64), samples[s][1]) for s in SPLITS})
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({k: v for k, v in manifest.items() if not k.endswith("sha256")}, indent=2))
    return manifest


def load_lm1b(split: str, data_dir: str | Path = DEFAULT_DATA_DIR, mmap: bool = True) -> np.ndarray:
    """(N, 128) uint16 array of a split; pad id 0."""
    if split not in SPLITS:
        raise ValueError(f"unknown LM1B split {split!r} (LM1B has only {SPLITS})")
    path = Path(data_dir) / f"{split}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m dsd.lm1b_data --out-dir {data_dir}` first")
    return np.load(path, mmap_mode="r" if mmap else None)


def decode(ids, tokenizer=None) -> list[str]:
    """Token ids (n, L) -> text, dropping [CLS]/[SEP]/[PAD] (for gen-PPL)."""
    tokenizer = tokenizer or _get_tokenizer(fast=True)
    return tokenizer.batch_decode(np.asarray(ids).astype(np.int64).tolist(), skip_special_tokens=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--source", choices=["tarball", "parquet"], default="tarball")
    p.add_argument("--tarball", default=None, help="already-downloaded r13output tarball")
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    p.add_argument("--check-slow", type=int, default=2000, help="sentences per split checked against BertTokenizer")
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    out = out if out.is_absolute() else PROJECT_ROOT / out
    prepare_lm1b(out, a.source, a.tarball, a.workers, a.check_slow)


if __name__ == "__main__":
    main()
