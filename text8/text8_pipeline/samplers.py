"""The sampler interface every method implements, plus trivial references.

Interface
---------
A sampler is any object with

    sample(num_samples: int, seq_len: int, nfe: int, seed: int) -> ids

returning an integer array/tensor of shape (num_samples, seq_len) with ids in
[0, 27) (0..25 = 'a'..'z', 26 = ' '; see data.py). No mask or special ids may
remain. The call must be deterministic given ``seed`` and must use exactly
``nfe`` denoiser calls per batch, counting every model call (teacher,
planner, corrector passes included). A bare function with that signature is
also accepted.

Optional attributes, all picked up by the eval if present:

    name: str
        default model name in the result file.
    last_nfe: int
        number of model calls actually made by the most recent ``sample``;
        recorded and compared against the requested ``nfe``.
    bound_bpc(tokens, seed) -> array (B,)  or  dict[str, array (B,)]
        likelihood-bound estimate, in bits per character, one value per
        held-out sequence. ``tokens`` is a (B, seq_len) int64 torch tensor of
        test blocks. A dict must contain "bound_bpc" and may add components,
        e.g. "uncorrected_bpc" and "credit_bpc" for the draft-state model
        (experiment plan: report B, the uncorrected E_u L, and the mean
        credit). Omit the method (or set it to None) when no comparable
        estimator exists; the result then records the bound as null ("n/c").
    info() -> dict
        free-form metadata copied into the result file (checkpoint path,
        parameter count, sampler hyperparameters, ...).
    device: str | torch.device
        where sampling runs; used by the cost harness for CUDA timing/memory.

The eval loads a sampler from the command line as ``module.path:factory``;
``factory(**kwargs)`` is called with the ``--sampler-arg key=value`` pairs
and must return a sampler. The built-ins below are reachable as
``unigram`` and ``uniform``.
"""

from __future__ import annotations

import importlib
from typing import Callable, Protocol, runtime_checkable

import numpy as np
import torch

from . import DEFAULT_MANIFEST
from .data import VOCAB_SIZE, load_manifest


@runtime_checkable
class Sampler(Protocol):
    def sample(self, num_samples: int, seq_len: int, nfe: int, seed: int): ...


class UnigramSampler:
    """i.i.d. characters from the train-split unigram distribution.

    Reference sampler that exercises the whole eval path. ``nfe`` is ignored
    (no model is called). Its ``bound_bpc`` is the exact NLL in bits per
    character, i.e. the cross-entropy of the unigram model on the sequences.
    """

    name = "unigram"

    def __init__(self, probs=None, manifest_path=DEFAULT_MANIFEST):
        if probs is None:
            probs = load_manifest(manifest_path)["train_unigram_probs"]
        p = torch.as_tensor(probs, dtype=torch.float64)
        if p.shape != (VOCAB_SIZE,) or (p < 0).any():
            raise ValueError("probs must be 27 non-negative numbers")
        self.probs = p / p.sum()
        self.last_nfe = 0

    def sample(self, num_samples: int, seq_len: int, nfe: int, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(int(seed))
        flat = torch.multinomial(self.probs, num_samples * seq_len, replacement=True, generator=g)
        self.last_nfe = 0
        return flat.view(num_samples, seq_len)

    def bound_bpc(self, tokens: torch.Tensor, seed: int) -> np.ndarray:
        return (-torch.log2(self.probs)[tokens]).mean(dim=1).numpy()

    def info(self) -> dict:
        return {"kind": "unigram", "source": "train split unigram frequencies"}


class UniformSampler(UnigramSampler):
    """i.i.d. uniform characters; evaluator-independent values are known in
    closed form (entropy and bound = log2 27 = 4.7549 bits)."""

    name = "uniform"

    def __init__(self):
        super().__init__(probs=[1.0 / VOCAB_SIZE] * VOCAB_SIZE)

    def info(self) -> dict:
        return {"kind": "uniform"}


BUILTIN: dict[str, Callable] = {"unigram": UnigramSampler, "uniform": UniformSampler}


def load_sampler(spec: str, **kwargs):
    """Build a sampler from a built-in name or a ``module.path:factory`` spec."""
    if spec in BUILTIN:
        return BUILTIN[spec](**kwargs)
    if ":" not in spec:
        raise ValueError(f"sampler spec must be one of {sorted(BUILTIN)} or 'module.path:factory', got {spec!r}")
    mod, attr = spec.split(":", 1)
    return getattr(importlib.import_module(mod), attr)(**kwargs)
