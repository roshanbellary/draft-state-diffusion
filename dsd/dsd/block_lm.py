"""Stateful left-to-right inference on a ``BlockDiT``: clean-context KV cache, draft and AR modes.

A ``BlockLM`` holds R rows that share nothing but the weights. Its state is the committed clean
prefix (cached keys/values) plus ``pending`` tokens: clean tokens that were committed by the sampler
but are not yet in the cache. Pending tokens ride along in the next forward call and are cached by
it, as upstream BlockGen does (the first denoising step of block i caches block i-1), so committing
costs no extra forward pass.

Calls (all return float32 log-probabilities over the 50,258 ids with the mask id excluded, i.e. the
model's ``p(x0 | state)`` after upstream's SUBS post-processing; no temperature):

    draft_logprobs(xt, block)  block kind. xt (R, n) is the current noisy block (mask id where
                               masked). Its queries see the whole clean prefix and the block itself
                               (bidirectional). Upstream ``forward_generate``.
    ar_logprobs(x)             next-token log-probs for every token of x (R, n) given the prefix and
                               x[:, :i]. Block kind: block size 1, one extra mask query per token that
                               sees the prefix, x[:, :i] and itself (upstream ``forward_ar_verify``);
                               needs a model trained with block size 1. AR kind: causal pass.
                               Does not commit x.
    commit(x)                  append clean tokens (R, n).

Masks, on the key layout [cache (P) | pending (n_p) | query tokens]:
    pending  -> cache all; pending token-causal (x0_causal) or block-causal (by absolute position)
    xt       -> cache, pending all; xt all (one block per call)
    gen      -> cache, pending all; gen token-causal          (ar mode, block kind)
    mask_i   -> cache, pending all; gen[:i]; itself           (ar mode, block kind)

Counters: ``nfe`` (forward calls) and ``query_tokens`` (rows x query tokens over all calls).
"""

from __future__ import annotations

import contextlib
import math

import torch

from .blockdit import BOS_ID, BlockDiT, CkptSpec


class BlockLM:
    def __init__(self, model: BlockDiT, spec: CkptSpec, precision: str = "fp32", ctx_block: int | None = None,
                 bos_id: int = BOS_ID):
        if precision not in ("fp32", "bf16"):
            raise ValueError(precision)
        self.model, self.spec, self.precision = model, spec, precision
        self.mask_id = model.cfg.vocab_size - 1  # upstream: mask_index = tokenizer.vocab_size (last id)
        self.bos_id = bos_id
        # block size that defines block-causal clean attention (x0_causal=False models)
        self.ctx_block = ctx_block or max(spec.block_sizes)
        self.device = next(model.parameters()).device
        self.nfe = 0
        self.query_tokens = 0
        self.rows = 0
        self.reset(0)

    # ------------------------------------------------------------------ state
    def reset(self, rows: int) -> None:
        self.rows = rows
        self.cache = self.model.new_cache()
        self.cached = 0  # number of cached tokens (same for every row)
        self.pending = torch.zeros(rows, 0, dtype=torch.long, device=self.device)

    @property
    def length(self) -> int:
        """Number of committed tokens (cached + pending) = position of the next token."""
        return self.cached + self.pending.shape[1]

    def commit(self, x: torch.Tensor) -> None:
        if x.shape[0] != self.rows:
            raise ValueError(f"commit of {x.shape[0]} rows into a state of {self.rows}")
        self.pending = torch.cat([self.pending, x.to(self.device, torch.long)], dim=1)

    def reset_counters(self) -> None:
        self.nfe, self.query_tokens = 0, 0

    # ------------------------------------------------------------------ helpers
    def _autocast(self):
        if self.precision == "bf16" and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _pending_mask(self, n_p: int) -> torch.Tensor:
        """(n_p, P + n_p) attention of the pending tokens."""
        P, dev = self.cached, self.device
        qpos = torch.arange(P, P + n_p, device=dev)[:, None]
        kpos = torch.arange(0, P + n_p, device=dev)[None, :]
        if self.spec.kind == "ar" or self.spec.x0_causal:
            return kpos <= qpos
        return (kpos // self.ctx_block) <= (qpos // self.ctx_block)

    def _run(self, tokens, positions, mask, commit, out_from):
        self.nfe += 1
        self.query_tokens += tokens.shape[0] * tokens.shape[1]
        with torch.no_grad(), self._autocast():
            logits = self.model(tokens, positions, mask=mask, cache=self.cache, commit=commit, out_from=out_from)
        self.cached += commit
        return logits

    def _logprobs(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        logits[..., self.mask_id] = -math.inf
        return torch.log_softmax(logits, dim=-1)

    def _flush_pending(self, keep_last: int = 0):
        """Split pending into (to commit in this call, to keep)."""
        n_p = self.pending.shape[1]
        n_c = max(n_p - keep_last, 0)
        return self.pending[:, :n_c], self.pending[:, n_c:]

    # ------------------------------------------------------------------ modes
    def draft_logprobs(self, xt: torch.Tensor) -> torch.Tensor:
        if self.spec.kind != "block":
            raise ValueError("draft_logprobs needs a block-diffusion checkpoint")
        n = xt.shape[1]
        if n not in self.spec.block_sizes:
            raise ValueError(f"block size {n} not trained for this checkpoint ({self.spec.block_sizes})")
        pend = self.pending
        n_p, P, dev = pend.shape[1], self.cached, self.device
        S = n_p + n
        mask = torch.zeros(S, P + S, dtype=torch.bool, device=dev)
        mask[:n_p, :P + n_p] = self._pending_mask(n_p)
        mask[n_p:, :] = True  # xt sees all clean context and the whole block
        positions = torch.arange(P, P + S, device=dev)
        logits = self._run(torch.cat([pend, xt], 1), positions, mask, commit=n_p, out_from=n_p)
        self.pending = pend[:, :0]
        return self._logprobs(logits)

    def ar_logprobs(self, x: torch.Tensor) -> torch.Tensor:
        """(R, n, V): log p(x_i | prefix, x_<i) for i < n. Does not commit x."""
        if self.spec.kind == "ar":
            return self._ar_logprobs_causal(x)
        if 1 not in self.spec.block_sizes:
            raise ValueError("this checkpoint has no AR mode (block size 1 was not trained)")
        pend = self.pending
        n_p, n, P, dev = pend.shape[1], x.shape[1], self.cached, self.device
        S = n_p + 2 * n
        mask = torch.zeros(S, P + S, dtype=torch.bool, device=dev)
        mask[:n_p, :P + n_p] = self._pending_mask(n_p)
        mask[n_p:, :P + n_p] = True  # gen and mask queries see all clean context
        g0, m0 = P + n_p, P + n_p + n  # key offsets of gen and mask tokens
        tri = torch.ones(n, n, dtype=torch.bool, device=dev)
        mask[n_p:n_p + n, g0:g0 + n] = torch.tril(tri)  # gen -> gen, token-causal
        mask[n_p + n:, g0:g0 + n] = torch.tril(tri, diagonal=-1)  # mask_i -> gen[:i]
        mask[n_p + n:, m0:m0 + n] = torch.eye(n, dtype=torch.bool, device=dev)  # mask_i -> itself
        gen_pos = torch.arange(P + n_p, P + n_p + n, device=dev)
        positions = torch.cat([torch.arange(P, P + n_p, device=dev), gen_pos, gen_pos])
        tokens = torch.cat([pend, x, torch.full_like(x, self.mask_id)], 1)
        logits = self._run(tokens, positions, mask, commit=n_p, out_from=n_p + n)
        self.pending = pend[:, :0]
        return self._logprobs(logits)

    def _ar_logprobs_causal(self, x: torch.Tensor) -> torch.Tensor:
        """Causal next-token model. The last committed token stays pending so its output (which
        predicts the next token) can be recomputed; at sequence start, position 0 is BOS by
        construction of the data (``[BOS] ... [EOS]`` blocks), so log p(x_0) = 0 if x_0 is BOS."""
        commit_now, keep = self._flush_pending(keep_last=1)
        n_c, n, P, dev = commit_now.shape[1], x.shape[1], self.cached, self.device
        head = []
        if keep.shape[1] == 0:  # nothing committed yet: x[:, 0] is position 0
            assert P == 0 and n_c == 0
            lp0 = torch.full((x.shape[0], 1, self.model.cfg.vocab_size), -math.inf, device=dev)
            lp0[:, :, self.bos_id] = 0.0
            head = [lp0]
            inp = x[:, :-1]
        else:
            inp = torch.cat([commit_now, keep, x[:, :-1]], 1)
        if inp.shape[1] == 0:
            return torch.cat(head, 1)
        S = inp.shape[1]
        mask = torch.arange(P, P + S, device=dev)[None, :] <= torch.arange(P, P + S, device=dev)[:, None]
        mask = torch.cat([torch.ones(S, P, dtype=torch.bool, device=dev), mask], 1)
        positions = torch.arange(P, P + S, device=dev)
        out_from = n_c  # outputs from the kept token on predict x[:, 0], x[:, 1], ...
        if not head:
            logits = self._run(inp, positions, mask, commit=n_c, out_from=out_from)
            self.pending = keep
            return self._logprobs(logits)
        logits = self._run(inp, positions, mask, commit=0, out_from=0)
        return torch.cat(head + [self._logprobs(logits)], 1)

    def next_logprobs(self) -> torch.Tensor:
        """(R, V) log p(next token | committed prefix): block kind uses block size 1."""
        if self.spec.kind == "block":
            xt = torch.full((self.rows, 1), self.mask_id, dtype=torch.long, device=self.device)
            return self.draft_logprobs(xt)[:, 0]
        commit_now, keep = self._flush_pending(keep_last=1)
        if keep.shape[1] == 0:
            raise ValueError("the AR checkpoint needs at least one committed token (BOS)")
        inp = torch.cat([commit_now, keep], 1)
        n_c, P, dev = commit_now.shape[1], self.cached, self.device
        S = inp.shape[1]
        mask = torch.arange(P, P + S, device=dev)[None, :] <= torch.arange(P, P + S, device=dev)[:, None]
        mask = torch.cat([torch.ones(S, P, dtype=torch.bool, device=dev), mask], 1)
        logits = self._run(inp, torch.arange(P, P + S, device=dev), mask, commit=n_c, out_from=S - 1)
        self.pending = keep
        return self._logprobs(logits)[:, 0]
