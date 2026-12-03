"""Training/evaluation data for ``dsd.train_mdlm.train``.

    text8  random-offset crops of the train stream (unchanged from the original
           loop: same generator calls, bit-identical batches); monitor split
           ``val``; final report on val and test.
    lm1b   random rows (with replacement) of the padded (N, 128) train array
           (MDLM ``data=lm1b``); LM1B has no validation split and upstream
           validates on test, so the monitor curve uses evenly spaced test
           sentences and the final report is on the full test split.
    owt    random rows (with replacement) of the (N, 1024) OpenWebText train
           blocks (MDLM ``data=openwebtext-split``, see ``owt_data.py``);
           monitor and final report on ``valid``, the last 100k documents,
           which is the split the MDLM paper's OpenWebText perplexity is on.
    dna    hg38 windows of 1024 bp (``dna_data.py``); codon: one gene per row of
           1024 codon tokens (``codon_data.py``). Random train rows; monitor on
           ``valid``, final report on ``valid`` and ``test``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import PROJECT_ROOT, _paths  # noqa: F401
from .codon_data import load_codon
from .dna_data import load_dna
from .lm1b_data import load_lm1b
from .owt_data import load_owt

from text8_pipeline.data import load_blocks, load_split  # noqa: E402


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


class Text8Source:
    monitor_split = "val"
    report_splits = ("val", "test")

    def __init__(self, cfg):
        self.cfg = cfg
        self.L = cfg.model.seq_len
        ids = load_split("train", cfg.data_dir)
        if cfg.train_chars:
            ids = ids[: cfg.train_chars]
        self.train_ids = torch.from_numpy(np.ascontiguousarray(ids))
        self.offsets = torch.arange(self.L)

    def describe(self) -> str:
        return f"train_chars={len(self.train_ids):,}"

    def train_batch(self, batch_size: int, generator: torch.Generator) -> torch.Tensor:
        L, n = self.L, len(self.train_ids)
        if self.cfg.random_offset:
            starts = torch.randint(0, n - L + 1, (batch_size,), generator=generator)
        else:
            starts = L * torch.randint(0, n // L, (batch_size,), generator=generator)
        return self.train_ids[starts[:, None] + self.offsets].long()

    def blocks(self, split: str) -> np.ndarray:
        return load_blocks(split, self.cfg.data_dir, self.L)


class LM1BSource:
    monitor_split = "test"
    report_splits = ("test",)

    def __init__(self, cfg):
        self.cfg = cfg
        self.data_dir = _resolve(cfg.data_dir)
        self.train = load_lm1b("train", self.data_dir, mmap=True)
        if cfg.train_examples:
            self.train = self.train[: cfg.train_examples]
        if self.train.shape[1] != cfg.model.seq_len:
            raise ValueError(f"LM1B rows have length {self.train.shape[1]}, model.seq_len is {cfg.model.seq_len}")

    def describe(self) -> str:
        return f"train_sentences={len(self.train):,} (lm1b, padded to {self.train.shape[1]})"

    def train_batch(self, batch_size: int, generator: torch.Generator) -> torch.Tensor:
        idx = torch.randint(0, len(self.train), (batch_size,), generator=generator).numpy()
        idx.sort()  # locality for the memory map; order inside a batch is irrelevant
        return torch.from_numpy(self.train[idx].astype(np.int64))

    def blocks(self, split: str) -> np.ndarray:
        return np.asarray(load_lm1b(split, self.data_dir, mmap=True))


class OWTSource:
    monitor_split = "valid"
    report_splits = ("valid",)

    def __init__(self, cfg):
        self.cfg = cfg
        self.data_dir = _resolve(cfg.data_dir)
        self.train = load_owt("train", self.data_dir, mmap=True)
        if cfg.train_examples:
            self.train = self.train[: cfg.train_examples]
        if self.train.shape[1] != cfg.model.seq_len:
            raise ValueError(f"OpenWebText blocks have length {self.train.shape[1]}, "
                             f"model.seq_len is {cfg.model.seq_len}")

    def describe(self) -> str:
        return f"train_blocks={len(self.train):,} (owt, wrapped to {self.train.shape[1]})"

    def train_batch(self, batch_size: int, generator: torch.Generator) -> torch.Tensor:
        idx = torch.randint(0, len(self.train), (batch_size,), generator=generator).numpy()
        idx.sort()  # locality for the memory map; order inside a batch is irrelevant
        return torch.from_numpy(self.train[idx].astype(np.int64))

    def blocks(self, split: str) -> np.ndarray:
        return np.asarray(load_owt(split, self.data_dir, mmap=True))


class RowSource:
    """Fixed-length rows in ``{train,valid,test}.npy`` (dna, codon): random train rows with
    replacement, monitor on ``valid``, final report on ``valid`` and ``test``. Test never
    selects anything (``select_best`` reads the monitor split only)."""
    monitor_split = "valid"
    report_splits = ("valid", "test")
    name = "rows"
    loader = None

    def __init__(self, cfg):
        self.cfg = cfg
        self.data_dir = _resolve(cfg.data_dir)
        self.train = type(self).loader("train", self.data_dir, mmap=True)
        if cfg.train_examples:
            self.train = self.train[: cfg.train_examples]
        if self.train.shape[1] != cfg.model.seq_len:
            raise ValueError(f"{self.name} rows have length {self.train.shape[1]}, "
                             f"model.seq_len is {cfg.model.seq_len}")

    def describe(self) -> str:
        return f"train_rows={len(self.train):,} ({self.name}, length {self.train.shape[1]})"

    def train_batch(self, batch_size: int, generator: torch.Generator) -> torch.Tensor:
        idx = torch.randint(0, len(self.train), (batch_size,), generator=generator).numpy()
        idx.sort()  # locality for the memory map
        return torch.from_numpy(self.train[idx].astype(np.int64))

    def blocks(self, split: str) -> np.ndarray:
        return np.asarray(type(self).loader(split, self.data_dir, mmap=True))


class DNASource(RowSource):
    """hg38, HyenaDNA / Caduceus interval split (``dna_data.py``)."""
    name = "dna"
    loader = staticmethod(load_dna)


class CodonSource(RowSource):
    """Human Ensembl CDS as codons, split by gene (``codon_data.py``)."""
    name = "codon"
    loader = staticmethod(load_codon)


SOURCES = {"text8": Text8Source, "lm1b": LM1BSource, "owt": OWTSource, "dna": DNASource, "codon": CodonSource}


def make_source(cfg):
    return SOURCES[cfg.dataset](cfg)
