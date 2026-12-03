"""Correction diagnostics for ``dsd.teacher_draft`` models on held-out text.

A held-out sequence x is corrupted to a draft state at time t (stage
marginals of the forward process) and every draft is reviewed in one network
call, as the sampler would. Because x is known, each review is one of

    W->C  wrong draft, finalized correctly      (repair)
    W->W  wrong draft, finalized incorrectly
    C->W  correct draft, finalized incorrectly  (damage)
    C->C  correct draft, kept

Reported rates (``04-experiment-plan.md``, "Correction diagnostics"):

    w2c          P(final = x | draft != x)
    c2w          P(final != x | draft = x)
    net_repair   (#W->C - #C->W) / #reviewed
    wrong_final  (#W->W + #C->W) / #reviewed
    wrong_draft  #wrong drafts / #reviewed

Draft sources:

    kernel  drafts from the training kernel (teacher or uniform)
    self    the model's own proposals: the draft positions are shown as masks,
            the model proposes all of them in one call, and those proposals
            are then reviewed (errors of parallel proposal, action item A6)

``final_error_rate`` > 0 replaces that fraction of the final (committed)
context tokens with wrong tokens before proposing and reviewing; they stay
marked as final. Finals are always clean in training, so this measures the
train/generation mismatch of action item A7.
"""

from __future__ import annotations

import numpy as np
import torch

from .mdlm import autocast, make_generator
from .teacher_draft import DRAFT, FINAL, MASK, TeacherDraft, UniformKernel, sample_rows

COUNTS = ("reviewed", "wrong", "w2c", "w2w", "c2w", "c2c")


def _decide(logits: torch.Tensor, decide: str, generator) -> torch.Tensor:
    if decide == "argmax":
        return logits.argmax(-1)
    if decide == "sample":
        return sample_rows(logits, generator)
    raise ValueError("decide must be 'sample' or 'argmax'")


@torch.no_grad()
def review_counts(model: TeacherDraft, x0, values, stage, valid, generator=None, decide: str = "sample",
                  amp: bool = False, t: float = 0.5) -> dict:
    """Review every valid draft of the state (values, stage) in one call and
    count the outcomes against the truth x0."""
    tt = torch.full((x0.shape[0],), float(t), device=x0.device)
    with autocast(x0.device, amp):
        hidden, c = model.trunk(values, stage, tt)
        b, l = ((stage == DRAFT) & valid).nonzero(as_tuple=True)
        logits = model.logits_at(hidden, c, b, l, values[b, l], torch.ones_like(b, dtype=torch.bool))
    out = _decide(logits, decide, generator)
    truth, draft = x0[b, l], values[b, l]
    wrong, fixed = draft != truth, out == truth
    return {"reviewed": int(len(b)), "wrong": int(wrong.sum()), "w2c": int((wrong & fixed).sum()),
            "w2w": int((wrong & ~fixed).sum()), "c2w": int((~wrong & ~fixed).sum()),
            "c2c": int((~wrong & fixed).sum())}


@torch.no_grad()
def self_drafts(model: TeacherDraft, context, stage, valid, generator=None, amp: bool = False,
                t: float = 0.5) -> torch.Tensor:
    """The model's own proposals for the draft positions of ``stage``, made in
    one call with those positions shown as masks. Returns values (B, L):
    ``context`` at finals, proposals at drafts."""
    tt = torch.full((context.shape[0],), float(t), device=context.device)
    as_mask = torch.where(stage == DRAFT, MASK, stage)
    with autocast(context.device, amp):
        hidden, c = model.trunk(context, as_mask, tt)
        b, l = ((stage == DRAFT) & valid).nonzero(as_tuple=True)
        logits = model.logits_at(hidden, c, b, l)
    values = context.clone()
    values[b, l] = sample_rows(logits, generator)
    return values


def rates(c: dict) -> dict:
    n, w = max(c["reviewed"], 1), c["wrong"]
    correct = c["reviewed"] - w
    return {**c,
            "w2c": c["w2c"] / w if w else float("nan"),
            "c2w": c["c2w"] / correct if correct else float("nan"),
            "net_repair": (c["w2c"] - c["c2w"]) / n,
            "wrong_final": (c["w2w"] + c["c2w"]) / n,
            "wrong_draft": w / n,
            "counts": dict(c)}


@torch.no_grad()
def correction_diagnostics(model: TeacherDraft, blocks, kernel=None, *, drafts: str = "kernel",
                           times=(0.25, 0.5, 0.75), final_error_rate: float = 0.0,
                           final_error_source: str = "uniform", decide: str = "sample",
                           batch_size: int = 64, seed: int = 0, amp: bool = False) -> dict:
    """Outcome rates over an (N, L) array of held-out blocks, pooled over
    ``times`` and per time. ``kernel`` is required for drafts = 'kernel' and
    for final_error_source = 'kernel' (wrong final tokens drawn from the
    kernel's wrong-token distribution; 'uniform' draws them uniformly)."""
    if model.cfg.arm == "mdlm":
        raise ValueError("the MDLM control has no review step")
    if drafts not in ("kernel", "self"):
        raise ValueError("drafts must be 'kernel' or 'self'")
    if drafts == "kernel" and kernel is None:
        raise ValueError("drafts = 'kernel' needs the kernel")
    blocks = np.asarray(blocks)
    was_training = model.training
    model.eval()
    device = model.device
    uniform = UniformKernel(model.cfg)
    per_t = {float(t): dict.fromkeys(COUNTS, 0) for t in times}
    n_final_err = n_final = 0
    for i, start in enumerate(range(0, len(blocks), batch_size)):
        x0 = torch.from_numpy(blocks[start: start + batch_size].astype(np.int64)).to(device)
        g = make_generator(int(np.random.SeedSequence([int(seed), i]).generate_state(1)[0]), device)
        valid = model.valid_mask(x0)
        for t in times:
            tt = torch.full((x0.shape[0],), float(t), device=device)
            stage = model.q_stage(x0.shape, tt, g)
            context = x0
            if final_error_rate > 0:
                bad = (torch.rand(x0.shape, generator=g, device=device) < final_error_rate) & (stage == FINAL) & valid
                if final_error_source == "kernel":
                    with autocast(device, amp):
                        wrong_tok = kernel.wrong_tokens(x0, g, valid)
                else:
                    wrong_tok = uniform.wrong_tokens(x0, g)
                context = torch.where(bad, wrong_tok, x0)
                n_final_err += int(bad.sum())
            n_final += int(((stage == FINAL) & valid).sum())
            if drafts == "kernel":
                with autocast(device, amp):
                    d, _, _ = kernel.sample(x0, valid, g)
                values = torch.where(stage == DRAFT, d, context)
            else:
                values = self_drafts(model, context, stage, valid, g, amp, t)
            c = review_counts(model, x0, values, stage, valid, g, decide, amp, t)
            for k in COUNTS:
                per_t[float(t)][k] += c[k]
    model.train(was_training)
    pooled = {k: sum(v[k] for v in per_t.values()) for k in COUNTS}
    return {"drafts": drafts, "decide": decide, "final_error_rate": final_error_rate,
            "final_error_source": final_error_source if final_error_rate > 0 else None,
            "final_error_observed": n_final_err / max(n_final, 1),
            "sequences": int(len(blocks)), **rates(pooled),
            "per_time": {t: rates(c) for t, c in per_t.items()}}


__all__ = ["correction_diagnostics", "review_counts", "self_drafts", "rates"]
