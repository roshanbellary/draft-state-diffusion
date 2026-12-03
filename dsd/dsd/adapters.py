"""Sampler factories for ``text8_pipeline.evaluate``.

    python -m text8_pipeline.evaluate --sampler dsd.adapters:make_mdlm \\
        --sampler-arg ckpt=/path/to/best.pt --model mdlm --checkpoint seed0 ...

The returned object follows the interface in ``text8_pipeline/samplers.py``:
``sample(num_samples, seq_len, nfe, seed)``, ``bound_bpc(tokens, seed)``,
``info()``, ``last_nfe``, ``name``, ``device``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import _paths  # noqa: F401  (puts text8/ on sys.path)
from .mdlm import ancestral_sample, load_mdlm, make_generator, nelbo_bpc

from text8_pipeline.data import sha256_file  # noqa: E402


class MDLMSampler:
    """A frozen MDLM checkpoint behind the common sampler interface.

    sample     ancestral sampling, exactly ``nfe`` network calls per batch
               (see ``dsd.mdlm.ancestral_sample``); ids in [0, 27).
    bound_bpc  Monte-Carlo NELBO in bits per character, one value per
               sequence, ``bound_mc`` (t, mask) draws each.

    ckpt       path to a ``best.pt`` / ``last.pt`` written by ``dsd.train_mdlm``
    device     auto | cpu | cuda
    use_ema    load the EMA weights (default) or the raw ones
    amp        bf16 autocast for the network on CUDA (ignored on CPU)
    bound_mc   (t, mask) draws per test sequence in ``bound_bpc``
    """

    name = "mdlm"

    def __init__(self, ckpt: str, device: str = "auto", use_ema: bool = True,
                 amp: bool = True, bound_mc: int = 1):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.ckpt_path = Path(ckpt).resolve()
        self.model, self.meta = load_mdlm(self.ckpt_path, self.device, use_ema=use_ema)
        self.use_ema = use_ema
        self.amp = bool(amp)
        self.bound_mc = int(bound_mc)
        self.last_nfe = None
        self._sha256 = None

    def sample(self, num_samples: int, seq_len: int, nfe: int, seed: int) -> torch.Tensor:
        g = make_generator(seed, self.device)
        x, calls = ancestral_sample(self.model, num_samples, seq_len, nfe, g, amp=self.amp)
        self.last_nfe = calls
        return x.cpu()

    def bound_bpc(self, tokens: torch.Tensor, seed: int) -> np.ndarray:
        return nelbo_bpc(self.model, tokens, seed, n_mc=self.bound_mc, amp=self.amp).numpy()

    def info(self) -> dict:
        if self._sha256 is None:
            self._sha256 = sha256_file(self.ckpt_path)
        train_cfg = self.meta.get("train_cfg") or {}
        return {
            "kind": "mdlm",
            "implementation": "reimplemented (dsd.mdlm); DiT backbone ported from kuleshov-group/mdlm",
            "checkpoint": str(self.ckpt_path),
            "checkpoint_sha256": self._sha256,
            "weights": "ema" if self.use_ema else "raw",
            "step": self.meta.get("step"),
            "val_nelbo_bpc": self.meta.get("val_bpc"),
            "train_seed": train_cfg.get("seed"),
            "smoke": bool(train_cfg.get("smoke", False)),
            "num_params": self.model.num_params(),
            "model_cfg": self.meta.get("model_cfg"),
            "sampler": "ancestral, uniform time grid 1 -> 0, last step unmasks by sampling, float64 categorical",
            "bound": f"continuous-time NELBO, {self.bound_mc} (t, mask) draw(s) per sequence, stratified t",
            "amp_bf16": self.amp and self.device.type == "cuda",
        }


def make_mdlm(ckpt: str, **kwargs) -> MDLMSampler:
    """Factory for ``--sampler dsd.adapters:make_mdlm --sampler-arg ckpt=...``."""
    return MDLMSampler(ckpt, **kwargs)
