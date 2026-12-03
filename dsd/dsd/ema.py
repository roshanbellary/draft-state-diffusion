# Ported from MDLM, https://github.com/kuleshov-group/mdlm (commit c112c52),
# file models/ema.py. Copyright 2024 Cornell University. Licensed under the
# Apache License, Version 2.0; see ../NOTICE and
# ../third_party/LICENSE-MDLM-Apache-2.0.
#
# Changes from the original: the shadow weights are keyed by parameter name
# instead of held in a positional list, they follow every trainable parameter
# of the module handed in (not only a backbone), and store/copy_to/restore
# are replaced by one context manager. The update rule is unchanged.
"""Exponential moving average of a module's trainable parameters."""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn


class EMA:
    def __init__(self, model: nn.Module, decay: float, use_num_updates: bool = True):
        if not 0.0 <= decay <= 1.0:
            raise ValueError("decay must be between 0 and 1")
        self.decay = decay
        self.num_updates = 0 if use_num_updates else None
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    def current_decay(self) -> float:
        """Decay used by the next update: min(decay, (1 + n) / (10 + n))."""
        if self.num_updates is None:
            return self.decay
        n = self.num_updates + 1
        return min(self.decay, (1 + n) / (10 + n))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        decay = self.current_decay()
        if self.num_updates is not None:
            self.num_updates += 1
        for n, p in model.named_parameters():
            if p.requires_grad:
                s = self.shadow[n]
                s.sub_((1.0 - decay) * (s - p))

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for n, p in model.named_parameters():
            if n in self.shadow:
                p.copy_(self.shadow[n])

    @contextmanager
    def average_parameters(self, model: nn.Module):
        """Temporarily swap the EMA weights into ``model``."""
        backup = {n: p.detach().clone() for n, p in model.named_parameters() if n in self.shadow}
        self.copy_to(model)
        try:
            yield model
        finally:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in backup:
                        p.copy_(backup[n])

    def to(self, device) -> "EMA":
        self.shadow = {n: s.to(device) for n, s in self.shadow.items()}
        return self

    def state_dict(self) -> dict:
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": self.shadow}

    def load_state_dict(self, state: dict) -> None:
        if set(state["shadow"]) != set(self.shadow):
            raise KeyError("EMA shadow keys do not match the model's trainable parameters")
        self.decay = state["decay"]
        self.num_updates = state["num_updates"]
        self.shadow = {n: state["shadow"][n].to(s.device, s.dtype).clone() for n, s in self.shadow.items()}
