"""text8 download, checksum, split, vocabulary, and block datasets.

Vocabulary (27 symbols): ids 0..25 are 'a'..'z', id 26 is ' ' (space).
Models that need a mask / BOS symbol should use ids >= 27 internally; samples
handed to the evaluation must only contain ids in [0, 27).

Split: the standard contiguous split of the 100,000,000-character file,
first 90M train, next 5M validation, last 5M test.

Blocks: non-overlapping contiguous length-256 windows inside each split
(the incomplete tail of each split is dropped).
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import DEFAULT_DATA_DIR, DEFAULT_MANIFEST

TEXT8_URL = "http://mattmahoney.net/dc/text8.zip"
# SHA-256 of the upstream files, pinned after the first verified download.
TEXT8_ZIP_SHA256 = "a6640522afe85d1963ad56c05b0ede0a0c000dddc9671758a6cc09b7a38e5232"
TEXT8_RAW_SHA256 = "6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7"  # unzipped `text8`

VOCAB = "abcdefghijklmnopqrstuvwxyz "
VOCAB_SIZE = len(VOCAB)  # 27
SPACE_ID = VOCAB.index(" ")
SEQ_LEN = 256
TOTAL_CHARS = 100_000_000
SPLIT_SIZES = {"train": 90_000_000, "val": 5_000_000, "test": 5_000_000}
SPLITS = ("train", "val", "test")


class ChecksumError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# checksum / encode / decode
# --------------------------------------------------------------------------
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_sha256(path: str | Path, expected: str | None) -> str:
    """Return the file's SHA-256; raise ChecksumError if it differs from ``expected``.

    ``expected=None`` means "record only" (nothing to compare against).
    """
    actual = sha256_file(path)
    if expected is not None and actual != expected.lower():
        raise ChecksumError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


def encode(text: str | bytes) -> np.ndarray:
    """Map a text8 string to uint8 ids. Raises on characters outside a-z/space."""
    if isinstance(text, str):
        text = text.encode("ascii")
    raw = np.frombuffer(text, dtype=np.uint8)
    lut = np.full(256, 255, dtype=np.uint8)
    for i, ch in enumerate(VOCAB):
        lut[ord(ch)] = i
    ids = lut[raw]
    if (ids == 255).any():
        bad = sorted({chr(c) for c in np.unique(raw[ids == 255])})
        raise ValueError(f"characters outside the 27-symbol vocabulary: {bad!r}")
    return ids


def decode(ids) -> str:
    ids = np.asarray(ids).astype(np.int64).ravel()
    return "".join(VOCAB[i] for i in ids)


# --------------------------------------------------------------------------
# split
# --------------------------------------------------------------------------
def split_ids(ids: np.ndarray, split_sizes: dict[str, int] | None = None) -> dict[str, np.ndarray]:
    """Contiguous train/val/test split. Sizes must sum to len(ids) exactly."""
    split_sizes = dict(SPLIT_SIZES if split_sizes is None else split_sizes)
    total = sum(split_sizes[s] for s in SPLITS)
    if len(ids) != total:
        raise ValueError(
            f"corpus has {len(ids)} characters but split sizes sum to {total}"
        )
    out, start = {}, 0
    for s in SPLITS:
        out[s] = ids[start : start + split_sizes[s]]
        start += split_sizes[s]
    return out


def to_blocks(ids: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Non-overlapping contiguous blocks, shape (len(ids) // seq_len, seq_len)."""
    n = len(ids) // seq_len
    return ids[: n * seq_len].reshape(n, seq_len)


# --------------------------------------------------------------------------
# download + prepare
# --------------------------------------------------------------------------
def download_text8(data_dir: str | Path = DEFAULT_DATA_DIR, url: str = TEXT8_URL,
                   expected_zip_sha256: str | None = TEXT8_ZIP_SHA256) -> Path:
    """Download text8.zip into ``data_dir/raw`` (skipped if present) and verify it."""
    raw_dir = Path(data_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "text8.zip"
    if not zip_path.exists():
        tmp = zip_path.with_suffix(".zip.part")
        print(f"downloading {url} -> {zip_path}")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(zip_path)
    verify_sha256(zip_path, expected_zip_sha256)
    return zip_path


def prepare_text8(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    zip_path: str | Path | None = None,
    expected_zip_sha256: str | None = TEXT8_ZIP_SHA256,
    split_sizes: dict[str, int] | None = None,
    seq_len: int = SEQ_LEN,
    url: str = TEXT8_URL,
) -> dict:
    """Verify, unzip, encode, split, and write ``{train,val,test}.npy`` + manifest.

    Returns the manifest dict. ``zip_path`` may point at an already-downloaded
    archive (e.g. on a node without internet); otherwise it is downloaded.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    split_sizes = dict(SPLIT_SIZES if split_sizes is None else split_sizes)

    if zip_path is None:
        zip_path = download_text8(data_dir, url, expected_zip_sha256)
    zip_path = Path(zip_path)
    zip_sha = verify_sha256(zip_path, expected_zip_sha256)

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        if names != ["text8"]:
            raise ValueError(f"unexpected archive members: {names}")
        raw = zf.read("text8")
    raw_sha = hashlib.sha256(raw).hexdigest()
    if expected_zip_sha256 == TEXT8_ZIP_SHA256 and raw_sha != TEXT8_RAW_SHA256:
        raise ChecksumError(f"SHA-256 mismatch for unzipped text8: got {raw_sha}")

    ids = encode(raw)
    splits = split_ids(ids, split_sizes)

    manifest = {
        "dataset": "text8",
        "source_url": url,
        "source_zip_sha256": zip_sha,
        "source_zip_bytes": zip_path.stat().st_size,
        "raw_sha256": raw_sha,
        "raw_chars": int(len(raw)),
        "vocab": VOCAB,
        "vocab_size": VOCAB_SIZE,
        "id_mapping": "ids 0..25 = 'a'..'z', id 26 = ' '",
        "split": "contiguous, in file order: train | val | test",
        "seq_len": seq_len,
        "blocks": "non-overlapping contiguous windows within each split; incomplete tail dropped",
        "storage": "uint8 .npy of token ids, one file per split, in the (gitignored) data dir",
        "splits": {},
    }
    start = 0
    for s in SPLITS:
        arr = np.ascontiguousarray(splits[s])
        path = data_dir / f"{s}.npy"
        np.save(path, arr)
        n_blocks = len(arr) // seq_len
        manifest["splits"][s] = {
            "chars": int(len(arr)),
            "char_range": [start, start + int(len(arr))],
            "num_blocks": int(n_blocks),
            "dropped_tail_chars": int(len(arr) - n_blocks * seq_len),
            "npy_sha256": sha256_file(path),
            "unigram_entropy_bits": float(_entropy_bits(np.bincount(arr, minlength=VOCAB_SIZE))),
            "unigram_entropy_bits_blocks": float(
                _entropy_bits(np.bincount(to_blocks(arr, seq_len).ravel(), minlength=VOCAB_SIZE))
            ),
        }
        start += len(arr)
    manifest["train_unigram_probs"] = (
        np.bincount(splits["train"], minlength=VOCAB_SIZE) / len(splits["train"])
    ).tolist()

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def _entropy_bits(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_manifest(manifest_path: str | Path = DEFAULT_MANIFEST) -> dict:
    with open(manifest_path) as f:
        return json.load(f)


def load_split(split: str, data_dir: str | Path = DEFAULT_DATA_DIR, mmap: bool = False) -> np.ndarray:
    """Return the 1-D uint8 id array of a split."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    path = Path(data_dir) / f"{split}.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run `python -m text8_pipeline.prepare_data` first"
        )
    return np.load(path, mmap_mode="r" if mmap else None)


def load_blocks(split: str, data_dir: str | Path = DEFAULT_DATA_DIR, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Return the (num_blocks, seq_len) uint8 block array of a split."""
    return to_blocks(load_split(split, data_dir), seq_len)


def subsample_blocks(blocks: np.ndarray, n: int) -> np.ndarray:
    """Deterministic evenly-spaced subset of ``n`` blocks (all blocks if n >= len)."""
    if n >= len(blocks):
        return blocks
    idx = np.linspace(0, len(blocks) - 1, n).round().astype(np.int64)
    return blocks[idx]


class Text8Blocks(Dataset):
    """Length-``seq_len`` blocks of one split as int64 tensors.

    ``random_offset=False`` (default): the fixed non-overlapping blocks; this
    is what val/test evaluation must use.
    ``random_offset=True``: each item is a crop at a uniformly random start
    inside the split (training-time augmentation; ``__len__`` still reports
    the number of non-overlapping blocks so an "epoch" has the usual size).
    """

    def __init__(self, split: str, data_dir: str | Path = DEFAULT_DATA_DIR,
                 seq_len: int = SEQ_LEN, random_offset: bool = False,
                 ids: np.ndarray | None = None):
        self.split = split
        self.seq_len = seq_len
        self.random_offset = random_offset
        self.ids = load_split(split, data_dir) if ids is None else ids
        self.num_blocks = len(self.ids) // seq_len

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, i: int) -> torch.Tensor:
        if self.random_offset:
            start = int(torch.randint(0, len(self.ids) - self.seq_len + 1, (1,)))
        else:
            if not 0 <= i < self.num_blocks:
                raise IndexError(i)
            start = i * self.seq_len
        return torch.from_numpy(self.ids[start : start + self.seq_len].astype(np.int64))


def make_loader(split: str, batch_size: int, data_dir: str | Path = DEFAULT_DATA_DIR,
                seq_len: int = SEQ_LEN, shuffle: bool | None = None,
                random_offset: bool = False, seed: int = 0, num_workers: int = 0,
                drop_last: bool | None = None) -> DataLoader:
    """DataLoader over a split. Defaults: shuffle + drop_last only for train."""
    is_train = split == "train"
    shuffle = is_train if shuffle is None else shuffle
    drop_last = is_train if drop_last is None else drop_last
    ds = Text8Blocks(split, data_dir, seq_len, random_offset=random_offset)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                      num_workers=num_workers, generator=g, pin_memory=torch.cuda.is_available())
