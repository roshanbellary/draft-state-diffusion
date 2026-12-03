"""Load released upstream checkpoints (MDLM lineage) into ``dsd.dit.DiT``.

Handles the three layouts in use:

* a Hugging Face export (``kuleshov-group/mdlm-owt``, ``kuleshov-group/proseco-owt``,
  ``ArsenyIvanov/mdlm-lm1b``): ``model.safetensors`` whose keys are either
  ``backbone.<name>`` or the bare ``<name>`` of the DiT;
* a directory containing such a ``model.safetensors``;
* an upstream Lightning ``.ckpt`` (``state_dict`` with ``backbone.<name>`` and
  an ``ema`` entry with ``shadow_params``); the EMA weights are used unless
  ``use_ema=False``.

The architecture is inferred from the tensors (vocabulary, width, depth,
conditioning width); the number of heads cannot be inferred and defaults to
upstream's 12. Every DiT parameter must be matched by name; the only tolerated
difference is the deterministic ``rotary_emb.inv_freq`` buffer, which some
exports omit.

``UpstreamDenoiser`` wraps the backbone with what all upstream samplers need:
the mask id and the raw logits of one network call. Time conditioning is off
(upstream ``time_conditioning: False`` for all released checkpoints), so the
conditioning scalar is zero.

    model, info = load_upstream("checkpoints/mdlm_owt_official", device="cuda")
    logits = model.logits(x)        # (B, L, V + 1), bf16 under autocast on CUDA
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn

from .dit import DiT, DiTConfig, load_upstream_ema_shadow

NEG_INFINITY = -1_000_000.0  # upstream's ``neg_infinity`` (a finite number, also in bf16)


class UpstreamDenoiser(nn.Module):
    """A released MDLM-lineage denoiser: ``backbone`` plus the mask id.

    ``vocab_size`` counts the real tokens; the network has ``vocab_size + 1``
    input rows and output logits when the mask is an extra id (GPT-2), or
    ``vocab_size`` when the tokenizer's own mask token is used (BERT, id 103).
    """

    def __init__(self, cfg: DiTConfig, mask_id: int):
        super().__init__()
        self.backbone = DiT(cfg)
        self.mask_id = int(mask_id)
        self.num_logits = cfg.vocab_size if cfg.out_dim is None else cfg.out_dim

    @property
    def device(self) -> torch.device:
        return self.backbone.vocab_embed.embedding.device

    def logits(self, x: torch.Tensor, amp: bool = True) -> torch.Tensor:
        """Raw logits of one network call, (B, L, num_logits). With ``amp`` on
        CUDA the blocks and the output layer run under bf16 autocast and the
        result is a bf16 tensor, exactly as upstream's ``DIT.forward``."""
        on = bool(amp) and x.device.type == "cuda"
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=on):
            return self.backbone(x, torch.zeros(x.shape[0], device=x.device))

    def log_p(self, x: torch.Tensor, dtype: torch.dtype = torch.float32, amp: bool = True) -> torch.Tensor:
        """log p(x0_i = v | x) with the mask logit removed, normalised in
        ``dtype``. No copy-over at unmasked positions (callers that follow
        SUBS read only masked positions)."""
        lg = self.logits(x, amp).to(dtype)
        lg[..., self.mask_id] = -float("inf")
        return torch.log_softmax(lg, dim=-1)


def _read_state(path: Path, use_ema: bool) -> tuple[dict, list | None, str]:
    if path.is_dir():
        path = path / "model.safetensors"
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path)), None, str(path)
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    shadow = None
    if use_ema and isinstance(ckpt.get("ema"), dict) and "shadow_params" in ckpt["ema"]:
        shadow = ckpt["ema"]["shadow_params"]
    return state, shadow, str(path)


def infer_config(state: dict, n_heads: int = 12) -> DiTConfig:
    emb = state["vocab_embed.embedding"]
    n_blocks = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    cond_dim = state["sigma_map.mlp.2.weight"].shape[0]
    out_dim = state["output_layer.linear.weight"].shape[0]
    return DiTConfig(vocab_size=emb.shape[0], out_dim=None if out_dim == emb.shape[0] else out_dim,
                     hidden_size=emb.shape[1], cond_dim=cond_dim, n_blocks=n_blocks, n_heads=n_heads)


def load_upstream(source: str | Path, device: str | torch.device = "cpu", mask_id: int | None = None,
                  use_ema: bool = True, n_heads: int = 12, revision: str | None = None,
                  ) -> tuple[UpstreamDenoiser, dict]:
    """Load ``source`` (a file, a directory, or a Hugging Face repo id).

    ``mask_id`` defaults to the last input id (upstream's choice when the
    tokenizer has no mask token, e.g. GPT-2: 50257). Pass 103 for BERT
    checkpoints. Returns the model in eval mode with gradients off, and an
    info dict (path, sha256 of the weights file, parameter count, config).
    """
    path = Path(source)
    if not path.exists():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(str(source), "model.safetensors", revision=revision))
    state, shadow, used = _read_state(path, use_ema)
    if any(k.startswith("backbone.") for k in state):
        state = {k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")}
    cfg = infer_config(state, n_heads)
    model = UpstreamDenoiser(cfg, cfg.vocab_size - 1 if mask_id is None else mask_id)
    missing, unexpected = model.backbone.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {"rotary_emb.inv_freq"}:
        raise RuntimeError(f"state dict mismatch: missing {missing}, unexpected {unexpected}")
    if shadow is not None:
        load_upstream_ema_shadow(model.backbone, shadow)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    h = hashlib.sha256()
    with open(used, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    info = {"path": used, "sha256": h.hexdigest(), "ema": shadow is not None or used.endswith(".safetensors"),
            "params": model.backbone.num_params(), "mask_id": model.mask_id,
            "config": {"vocab_size": cfg.vocab_size, "hidden_size": cfg.hidden_size, "cond_dim": cfg.cond_dim,
                       "n_blocks": cfg.n_blocks, "n_heads": cfg.n_heads}}
    return model, info
