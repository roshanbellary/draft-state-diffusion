"""Extra sample-quality metrics for the trained draft-state LM1B arms.

    python scripts/eval_lm1b_extra.py --arm uniform --out results/lm1b/extra_uniform.json
    python scripts/eval_lm1b_extra.py --arm mdlm --stages seeds mauve --out results/lm1b/extra_mdlm.json

Nothing here changes ``eval_lm1b.py`` or ``dsd/draft_state.py``; the scoring
functions (``gen_ppl``, ``unigram_entropy``, ``decode``) are imported from them.

Stages (``--stages``, default all that apply to the arm):

``seeds``     Samples at each NFE for several seeds (``draft_state.sample``'s
              algorithm, re-implemented in ``sample_traced`` with the same RNG
              order so that seed 0 reproduces ``results/lm1b/<arm>.json``; the
              equality with ``draft_state.sample`` is asserted on a small batch).
              For every (seed, NFE): gen-PPL and unigram entropy, scored
                ``full``      over all 128 positions (the existing protocol), and
                ``sentence``  truncated after the first ``[SEP]`` (samples
                              without one are kept whole and counted);
              the same two scores for the *all-drafts* sequence (the token each
              position held when it was proposed), ``changed_frac``, and the
              length statistics (where the first ``[SEP]`` falls, what follows).
              Real test sentences are scored the same way as a reference.
``ablate_bound``  The review term of the bound (nats/token) on a test subset,
              estimated one review event per sentence: a position i uniform
              over the non-pad tokens, t with density 2(1-t) (= beta(t)/t, the
              density of review times), position i forced to the draft stage,
              the others drawn from the forward marginals at t. The estimate
              is n_i * CE_i. Three inputs on the same draws:
                ``base``         unchanged,
                ``hide_others``  every other draft replaced by the mask id,
                ``random_self``  position i's draft replaced by a uniformly
                                 random draft token.
``ablate_sample`` The same two ablations inside the sampler. Proposals use the
              ordinary network call; every review is re-computed in its own
              row (one extra forward row per reviewed token) with the ablated
              input, so each review sees exactly the ablated state.
``infill``    Real test sentences with 25% / 50% of the ordinary tokens blanked
              (the rest, and the padding, kept as finals); the blanks are
              filled with NFE 2 (propose all, review all) and NFE 32. Token
              accuracy and GPT-2 Large PPL of the completed sentences; PPL of
              the originals as the ceiling.
``mauve``     MAUVE (``mauve-text`` defaults, GPT-2 Large features) of ~5,000
              sentence-truncated samples against 5,000 real test sentences, and
              real-vs-real between two disjoint test subsets as the ceiling.

The first-[SEP] truncation turned out to change almost nothing (the arms put
[SEP] near position 126 and never emit [PAD]), so ``seeds``, ``ablate_sample``
and ``mauve`` also report ``lencond``: length-conditioned samples, where each
sample gets the length l of a random real test sentence, positions after l are
fixed to final [PAD] and positions 0..l are generated (see ``draw_lencond``).

``--arm mdlm`` runs the third-party MDLM checkpoint (packed-data recipe, so the
comparison is confounded) through ``seeds`` and ``mauve`` only. Its samples are
``[CLS]``-separated streams that start mid-sentence, so its ``sentence`` variant
is the first complete sentence: the tokens between the first and the second
inner ``[CLS]``; samples with fewer than two are dropped and counted.

Run from ``dsd/``. The JSON is rewritten after every stage.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dsd.draft_state import DRAFT, FINAL, MASK, load_draft_state, sample  # noqa: E402
from dsd.lm1b_data import CLS_ID, PAD_ID, SEP_ID, SEQ_LEN, decode, load_lm1b  # noqa: E402
from dsd.mdlm import autocast, make_generator, sample_categorical  # noqa: E402
from eval_lm1b import gen_ppl, unigram_entropy  # noqa: E402


# --------------------------------------------------------------------------
# length handling
# --------------------------------------------------------------------------
def first_sep(ids: np.ndarray) -> np.ndarray:
    """Index of the first [SEP] per row, -1 if none."""
    is_sep = ids == SEP_ID
    idx = is_sep.argmax(1)
    idx[~is_sep.any(1)] = -1
    return idx


def truncate_at_sep(ids: np.ndarray) -> np.ndarray:
    """Everything after the first [SEP] replaced by [PAD]; rows without a
    [SEP] are returned whole."""
    idx = first_sep(ids)
    out = ids.copy()
    pos = np.arange(ids.shape[1])[None]
    out[(idx[:, None] >= 0) & (pos > idx[:, None])] = PAD_ID
    return out


def mdlm_first_sentence(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Packed samples are ``[CLS] tail [CLS] sentence [CLS] ...``. Returns the
    tokens between the first and second inner [CLS] (others -> [PAD]) and a
    bool row mask saying where such a complete sentence exists."""
    L = ids.shape[1]
    out = np.full_like(ids, PAD_ID)
    ok = np.zeros(len(ids), dtype=bool)
    for r, row in enumerate(ids):
        seps = np.flatnonzero((row[1:] == CLS_ID) | (row[1:] == SEP_ID)) + 1
        if len(seps) >= 2 and seps[1] > seps[0] + 1:
            out[r, seps[0] + 1: seps[1]] = row[seps[0] + 1: seps[1]]
            ok[r] = True
    return out, ok


def length_stats(ids: np.ndarray) -> dict:
    idx = first_sep(ids)
    has = idx >= 0
    pos = np.arange(ids.shape[1])[None]
    after = has[:, None] & (pos > idx[:, None])
    n_after = max(int(after.sum()), 1)
    q = [5, 25, 50, 75, 95]
    return {
        "rows": int(len(ids)),
        "cls_at_0_frac": float((ids[:, 0] == CLS_ID).mean()),
        "has_sep_frac": float(has.mean()),
        "first_sep_mean": float(idx[has].mean()) if has.any() else None,
        "first_sep_quantiles": ({str(k): float(v) for k, v in zip(q, np.percentile(idx[has], q))}
                                if has.any() else None),
        "sep_per_row": float((ids == SEP_ID).sum(1).mean()),
        "cls_per_row": float((ids == CLS_ID).sum(1).mean()),
        "pad_per_row": float((ids == PAD_ID).sum(1).mean()),
        "tokens_after_first_sep_per_row": float(after.sum(1).mean()),
        "after_first_sep": {
            "pad_frac": float(((ids == PAD_ID) & after).sum() / n_after),
            "sep_frac": float(((ids == SEP_ID) & after).sum() / n_after),
            "cls_frac": float(((ids == CLS_ID) & after).sum() / n_after),
            "other_frac": float(((ids != PAD_ID) & (ids != SEP_ID) & (ids != CLS_ID) & after).sum() / n_after),
        },
    }


def score(ids: np.ndarray, device, lm: bool = True) -> dict:
    texts = decode(ids)
    out = {"unigram_entropy": unigram_entropy(ids), "empty_texts": int(sum(len(t.strip()) == 0 for t in texts))}
    if lm:
        g = gen_ppl(texts, device)
        out |= {"gen_ppl": g["gen_ppl"], "gen_ppl_tokens": g["gen_ppl_tokens"]}
    return out


def score_both(ids: np.ndarray, device, arm: str) -> dict:
    """``full`` (128 positions) and ``sentence`` scoring of one sample set."""
    out = {"full": score(ids, device)}
    if arm == "mdlm":
        sent, ok = mdlm_first_sentence(ids)
        out["sentence"] = score(sent[ok], device) | {"rows_used": int(ok.sum()), "rows_dropped": int((~ok).sum())}
    else:
        out["sentence"] = score(truncate_at_sep(ids), device) | {"rows_without_sep": int((first_sep(ids) < 0).sum())}
    return out


# --------------------------------------------------------------------------
# samplers
# --------------------------------------------------------------------------
@torch.no_grad()
def sample_traced(model, num_samples: int, seq_len: int, nfe: int, generator=None, amp: bool = False,
                  init: tuple[torch.Tensor, torch.Tensor] | None = None):
    """``dsd.draft_state.sample`` with the same operations in the same order
    (so the same generator gives the same samples), plus:

    - the draft token every position held when it was proposed is returned;
    - ``init = (x0, blank)`` starts from x0 with only ``blank`` positions
      masked; the other positions are finals and never change (infilling).

    Returns (ids, draft_val, drafted, stats).
    """
    if nfe < 2:
        raise ValueError("nfe >= 2")
    device = model.device
    V = model.num_classes
    if init is None:
        z = torch.full((num_samples, seq_len), model.mask_id, dtype=torch.int64, device=device)
        stage = torch.full_like(z, MASK)
    else:
        x0, blank = init
        z = torch.where(blank, model.mask_id, x0)
        stage = torch.where(blank, MASK, FINAL)
    drafted = stage == MASK
    draft_val = torch.zeros_like(z)
    ts = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64, device=device)
    reviewed, changed = 0, 0
    for i in range(nfe):
        t, s = ts[i], ts[i + 1]
        with autocast(device, amp):
            logits = model.logits(z, t.float().expand(z.shape[0]))
        probs = torch.softmax(logits.double(), dim=-1)
        tok = sample_categorical(probs, generator)
        u = torch.rand(z.shape, generator=generator, device=device, dtype=torch.float64)
        p_md = 1.0 if i >= nfe - 2 else float(1 - (s / t) ** 2)
        p_df = float((t - s) / t)
        go_d = (stage == MASK) & (u < p_md)
        go_f = (stage == DRAFT) & (u < p_df)
        reviewed += int(go_f.sum())
        changed += int((go_f & (tok != draft_val)).sum())
        z = torch.where(go_d, tok + V, torch.where(go_f, tok, z))
        draft_val = torch.where(go_d, tok, draft_val)
        stage = torch.where(go_d, DRAFT, torch.where(go_f, FINAL, stage))
    if (stage != FINAL).any():
        raise RuntimeError("non-final positions left after the last step")
    return z, draft_val, drafted, {"reviewed": reviewed, "changed": changed}


@torch.no_grad()
def sample_ablated(model, num_samples: int, seq_len: int, nfe: int, generator, amp: bool, mode: str,
                   row_batch: int = 1024, init=None):
    """The sampler with every review recomputed on an ablated input.

    Proposals (mask -> draft) use the ordinary call on the true state. Each
    review (draft -> final) of position i gets its own forward row:
      ``hide_others``  the state with every other draft replaced by the mask;
      ``random_self``  the state with position i's draft replaced by a
                       uniformly random draft token.
    The state itself is never ablated, only what the reviewing call sees.
    """
    assert mode in ("hide_others", "random_self")
    device = model.device
    V = model.num_classes
    if init is None:
        z = torch.full((num_samples, seq_len), model.mask_id, dtype=torch.int64, device=device)
        stage = torch.full_like(z, MASK)
    else:
        z = torch.where(init[1], model.mask_id, init[0])
        stage = torch.where(init[1], MASK, FINAL)
    draft_val = torch.zeros_like(z)
    ts = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64, device=device)
    reviewed, changed, extra_rows = 0, 0, 0
    for i in range(nfe):
        t, s = ts[i], ts[i + 1]
        with autocast(device, amp):
            logits = model.logits(z, t.float().expand(z.shape[0]))
        tok = sample_categorical(torch.softmax(logits.double(), dim=-1), generator)
        u = torch.rand(z.shape, generator=generator, device=device, dtype=torch.float64)
        p_md = 1.0 if i >= nfe - 2 else float(1 - (s / t) ** 2)
        p_df = float((t - s) / t)
        go_d = (stage == MASK) & (u < p_md)
        go_f = (stage == DRAFT) & (u < p_df)
        bi_all, pi_all = go_f.nonzero(as_tuple=True)
        for c in range(0, len(bi_all), row_batch):
            bi, pi = bi_all[c: c + row_batch], pi_all[c: c + row_batch]
            ar = torch.arange(len(bi), device=device)
            rows = z[bi].clone()
            if mode == "hide_others":
                other = stage[bi] == DRAFT
                other[ar, pi] = False
                rows[other] = model.mask_id
            else:
                rows[ar, pi] = V + torch.randint(0, V, (len(bi),), generator=generator, device=device)
            with autocast(device, amp):
                lg = model.logits(rows, t.float().expand(len(bi)))
            tok[bi, pi] = sample_categorical(torch.softmax(lg[ar, pi].double(), dim=-1), generator)
            extra_rows += len(bi)
        reviewed += int(go_f.sum())
        changed += int((go_f & (tok != draft_val)).sum())
        z = torch.where(go_d, tok + V, torch.where(go_f, tok, z))
        draft_val = torch.where(go_d, tok, draft_val)
        stage = torch.where(go_d, DRAFT, torch.where(go_f, FINAL, stage))
    if (stage != FINAL).any():
        raise RuntimeError("non-final positions left after the last step")
    return z, {"reviewed": reviewed, "changed": changed, "extra_rows": extra_rows}


def draw(sampler, n_total: int, batch: int):
    """Run ``sampler(n)`` in chunks and concatenate every tensor it returns;
    dict outputs are summed."""
    outs, stats = None, {}
    for start in range(0, n_total, batch):
        r = sampler(min(batch, n_total - start))
        tens = [x.cpu().numpy() for x in r if torch.is_tensor(x)]
        for d in (x for x in r if isinstance(x, dict)):
            for k, v in d.items():
                stats[k] = stats.get(k, 0) + v
        outs = [[x] for x in tens] if outs is None else [o + [x] for o, x in zip(outs, tens)]
    return [np.concatenate(o) for o in outs], stats


def draw_lencond(model, test, n_total: int, batch: int, nfe: int, generator, amp: bool, seed: int,
                 mode: str | None = None):
    """Length-conditioned samples: every sample gets the length of a random
    real test sentence (the position l of its [SEP]); positions 0..l start as
    masks and positions after l are fixed to final [PAD], which is what a
    padded training row looks like once its padding is final. Nothing else
    is fixed: [CLS] and [SEP] are left to the model.

    Returns (ids, draft_val, lengths, stats); draft_val is [PAD] outside 0..l
    and is None for the ablated sampler."""
    rng = np.random.default_rng(50_000 + seed)
    rows = np.asarray(test[np.sort(rng.choice(len(test), size=n_total, replace=False))]).astype(np.int64)
    lengths = first_sep(rows)
    rng.shuffle(lengths)
    device = model.device
    blank_all = torch.from_numpy(np.arange(SEQ_LEN)[None] <= lengths[:, None]).to(device)
    outs, dvs, stats = [], [], {}
    for s in range(0, n_total, batch):
        blank = blank_all[s: s + batch]
        x0 = torch.full(blank.shape, PAD_ID, dtype=torch.int64, device=device)
        if mode is None:
            z, dv, _, st = sample_traced(model, 0, SEQ_LEN, nfe, generator, amp, init=(x0, blank))
            dvs.append(dv.cpu().numpy())
        else:
            z, st = sample_ablated(model, 0, SEQ_LEN, nfe, generator, amp, mode, init=(x0, blank))
        outs.append(z.cpu().numpy())
        for k, v in st.items():
            stats[k] = stats.get(k, 0) + v
    return np.concatenate(outs), (np.concatenate(dvs) if dvs else None), lengths, stats


def score_lencond(ids: np.ndarray, lengths: np.ndarray, device) -> dict:
    """Score length-conditioned samples as sentences (cut after the first
    [SEP], which is normally at the conditioned length)."""
    idx = first_sep(ids)
    return score(truncate_at_sep(ids), device) | {
        "rows_without_sep": int((idx < 0).sum()),
        "sep_at_conditioned_length_frac": float((idx == lengths).mean()),
        "sep_before_conditioned_length_frac": float(((idx >= 0) & (idx < lengths)).mean()),
        "cls_at_0_frac": float((ids[:, 0] == CLS_ID).mean()),
        "mean_first_sep": float(idx[idx >= 0].mean()) if (idx >= 0).any() else None,
        "mean_conditioned_length": float(lengths.mean())}


def mean_sd(vals) -> dict:
    v = np.asarray([x for x in vals if x is not None], dtype=np.float64)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "n": int(len(v)),
            "values": [float(x) for x in v]}


def summarize(per_seed: list[dict]) -> dict:
    """Mean / sd over seeds of every numeric leaf of a list of same-shape dicts."""
    out = {}
    for k, v in per_seed[0].items():
        if isinstance(v, dict):
            out[k] = summarize([d[k] for d in per_seed])
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = mean_sd([d[k] for d in per_seed])
    return out


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------
def test_subset(test: np.ndarray, n: int, seed: int, min_tokens: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(test), size=min(len(test), n * 2), replace=False))
    rows = np.asarray(test[idx]).astype(np.int64)
    if min_tokens:
        ordinary = ((rows != PAD_ID) & (rows != CLS_ID) & (rows != SEP_ID)).sum(1)
        rows = rows[ordinary >= min_tokens]
    return rows[:n]


def stage_reference(a, device, test) -> dict:
    """Real test sentences scored like sentence-level samples."""
    per_seed = []
    for seed in a.seeds:
        rows = test_subset(test, a.num_samples, 10_000 + seed)
        per_seed.append(score(rows, device))
    full = np.asarray(test[np.linspace(0, len(test) - 1, 50_000).round().astype(np.int64)]).astype(np.int64)
    return {"what": f"{a.num_samples} real test sentences per subset, one subset per seed",
            "scores": summarize(per_seed), "length": length_stats(full)}


def stage_seeds(a, device, arm, model, amp, test) -> dict:
    res = {"num_samples": a.num_samples, "seeds": a.seeds, "nfe": {}}
    if arm != "mdlm":
        g1, g2 = make_generator(123, device), make_generator(123, device)
        ref, _, _ = sample(model, 64, SEQ_LEN, 16, generator=g1, amp=amp)
        mine, _, _, _ = sample_traced(model, 64, SEQ_LEN, 16, generator=g2, amp=amp)
        res["traced_equals_reference_sampler"] = bool((ref == mine).all())
        print("sample_traced == draft_state.sample:", res["traced_equals_reference_sampler"], flush=True)
    for nfe in a.nfe:
        per_seed, t0 = [], time.time()
        for seed in a.seeds:
            g = make_generator(seed, device)
            if arm == "mdlm":
                from eval_mdlm_lm1b import ancestral_sample
                (ids,), _ = draw(lambda n: ancestral_sample(model, n, SEQ_LEN, nfe, g, amp)[:1], a.num_samples,
                                 a.sample_batch)
                entry = {"final": score_both(ids, device, arm)}
            else:
                (ids, dv, _), st = draw(lambda n: sample_traced(model, n, SEQ_LEN, nfe, g, amp), a.num_samples,
                                        a.sample_batch)
                entry = {"final": score_both(ids, device, arm), "drafts": score_both(dv, device, arm),
                         "changed_frac": st["changed"] / max(st["reviewed"], 1),
                         "token_changed_frac": float((ids != dv).mean())}
                lc, lc_dv, lens, lc_st = draw_lencond(model, test, a.num_samples, a.sample_batch, nfe,
                                                      make_generator(seed, device), amp, seed)
                entry["lencond"] = {"final": score_lencond(lc, lens, device),
                                    "drafts": score(lc_dv, device),
                                    "changed_frac": lc_st["changed"] / max(lc_st["reviewed"], 1)}
                if seed == a.seeds[0]:
                    entry["examples_lencond"] = decode(truncate_at_sep(lc[:6]))
                    entry["examples_lencond_drafts"] = decode(lc_dv[:6])
            entry["length"] = {k: v for k, v in length_stats(ids).items() if not isinstance(v, dict) or k == "after_first_sep"}
            if seed == a.seeds[0]:
                entry["examples_full"] = decode(ids[:4])
                if arm != "mdlm":
                    idx = first_sep(ids[:4])
                    tail = ids[:4].copy()
                    pos = np.arange(ids.shape[1])[None]
                    tail[(idx[:, None] < 0) | (pos <= idx[:, None])] = PAD_ID
                    entry["examples_sentence"] = decode(truncate_at_sep(ids[:4]))
                    entry["examples_after_first_sep"] = decode(tail)
                    entry["examples_drafts"] = decode(dv[:4])
            per_seed.append(entry)
        summ = summarize(per_seed)
        res["nfe"][str(nfe)] = {"summary": summ, "per_seed": per_seed}
        f, s = summ["final"]["full"], summ["final"]["sentence"]
        msg = (f"nfe {nfe}: full gen_ppl {f['gen_ppl']['mean']:.1f} +- {f['gen_ppl']['sd'] or 0:.1f} "
               f"ent {f['unigram_entropy']['mean']:.3f} | sentence gen_ppl {s['gen_ppl']['mean']:.1f} "
               f"+- {s['gen_ppl']['sd'] or 0:.1f} ent {s['unigram_entropy']['mean']:.3f}")
        if "lencond" in summ:
            c = summ["lencond"]["final"]
            msg += (f" | lencond gen_ppl {c['gen_ppl']['mean']:.1f} +- {c['gen_ppl']['sd'] or 0:.1f} "
                    f"ent {c['unigram_entropy']['mean']:.3f} sep@len {c['sep_at_conditioned_length_frac']['mean']:.3f}")
        print(msg + f"  ({time.time() - t0:.0f}s)", flush=True)
    return res


@torch.no_grad()
def stage_ablate_bound(a, device, model, amp, test) -> dict:
    V = model.num_classes
    idx = np.linspace(0, len(test) - 1, a.ablate_blocks).round().astype(np.int64)
    blocks = np.asarray(test[idx])
    names = ("base", "hide_others", "random_self")
    tot = {k: 0.0 for k in names}
    per_seq = {k: [] for k in names}
    split = {k: {"correct": [0.0, 0], "wrong": [0.0, 0]} for k in names}
    n_tok = 0.0
    for b, start in enumerate(range(0, len(blocks), a.batch_size)):
        x0 = torch.from_numpy(blocks[start: start + a.batch_size].astype(np.int64)).to(device)
        B = x0.shape[0]
        g = make_generator(int(np.random.SeedSequence([a.ablate_seed, b]).generate_state(1)[0]), device)
        valid = model.valid_mask(x0)
        n_valid = valid.double().sum(1)
        n_tok += float(n_valid.sum())
        ar = torch.arange(B, device=device)
        acc = {k: torch.zeros(B, dtype=torch.float64, device=device) for k in names}
        for _ in range(a.ablate_mc):
            u = (torch.rand(B, generator=g, device=device, dtype=torch.float64)
                 + torch.arange(B, device=device)) / B
            u = u[torch.randperm(B, generator=g, device=device)]
            t = (1.0 - torch.sqrt(1.0 - u)).clamp(1e-9, 1.0).float()  # density 2(1 - t)
            d = model.sample_drafts(x0, g)
            z, stage = model.q_zt(x0, d, t, g)
            r = torch.rand(x0.shape, generator=g, device=device)
            pos = torch.where(valid, r, -1.0).argmax(1)
            z[ar, pos] = d[ar, pos] + V
            stage[ar, pos] = DRAFT
            other = stage == DRAFT
            other[ar, pos] = False
            z_hide = torch.where(other, model.mask_id, z)
            z_rand = z.clone()
            z_rand[ar, pos] = V + torch.randint(0, V, (B,), generator=g, device=device)
            correct = d[ar, pos] == x0[ar, pos]
            for k, zz in zip(names, (z, z_hide, z_rand)):
                with autocast(device, amp):
                    lg = model.logits(zz, t)
                ce = F.cross_entropy(lg[ar, pos].float(), x0[ar, pos], reduction="none").double()
                acc[k] += n_valid * ce / a.ablate_mc
                for nm, m in (("correct", correct), ("wrong", ~correct)):
                    split[k][nm][0] += float(ce[m].sum())
                    split[k][nm][1] += int(m.sum())
        for k in names:
            tot[k] += float(acc[k].sum())
            per_seq[k].append(acc[k].cpu().numpy())
    per_seq = {k: np.concatenate(v) for k, v in per_seq.items()}
    N = len(blocks)
    out = {"what": "review term, nats per non-pad token; one review event per sentence per MC draw",
           "sentences": int(N), "tokens": int(n_tok), "mc": a.ablate_mc}
    for k in names:
        e = {"review_term_nats": tot[k] / n_tok,
             "se": float(per_seq[k].std(ddof=1) * math.sqrt(N) / n_tok),
             "ce_when_draft_correct": split[k]["correct"][0] / max(split[k]["correct"][1], 1),
             "ce_when_draft_wrong": split[k]["wrong"][0] / max(split[k]["wrong"][1], 1),
             "draft_correct_frac": split[k]["correct"][1] / max(split[k]["correct"][1] + split[k]["wrong"][1], 1)}
        if k != "base":
            diff = per_seq[k] - per_seq["base"]
            e["delta_vs_base_nats"] = float(diff.sum() / n_tok)
            e["delta_se"] = float(diff.std(ddof=1) * math.sqrt(N) / n_tok)
        out[k] = e
        print(f"ablate_bound {k}: {e['review_term_nats']:.4f} +- {e['se']:.4f}"
              + (f"  delta {e['delta_vs_base_nats']:+.4f} +- {e['delta_se']:.4f}" if k != "base" else ""), flush=True)
    return out


def stage_ablate_sample(a, device, arm, model, amp, test) -> dict:
    res = {"num_samples": a.num_samples, "seeds": a.seeds, "modes": {}}
    for mode in ("hide_others", "random_self"):
        res["modes"][mode] = {}
        for nfe in a.ablate_nfe:
            per_seed, t0 = [], time.time()
            for seed in a.seeds:
                g = make_generator(seed, device)
                (ids,), st = draw(lambda n: sample_ablated(model, n, SEQ_LEN, nfe, g, amp, mode), a.num_samples,
                                  a.sample_batch)
                lc, _, lens, lc_st = draw_lencond(model, test, a.num_samples, a.sample_batch, nfe,
                                                  make_generator(seed, device), amp, seed, mode=mode)
                per_seed.append({"final": score_both(ids, device, arm),
                                 "changed_frac": st["changed"] / max(st["reviewed"], 1),
                                 "lencond": {"final": score_lencond(lc, lens, device),
                                             "changed_frac": lc_st["changed"] / max(lc_st["reviewed"], 1)}})
            summ = summarize(per_seed)
            res["modes"][mode][str(nfe)] = {"summary": summ, "per_seed": per_seed}
            f, c = summ["final"]["full"], summ["lencond"]["final"]
            print(f"ablate_sample {mode} nfe {nfe}: full {f['gen_ppl']['mean']:.1f} +- {f['gen_ppl']['sd'] or 0:.1f} "
                  f"ent {f['unigram_entropy']['mean']:.3f} | lencond {c['gen_ppl']['mean']:.1f} "
                  f"+- {c['gen_ppl']['sd'] or 0:.1f} ent {c['unigram_entropy']['mean']:.3f}  "
                  f"changed {summ['changed_frac']['mean']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return res


def stage_infill(a, device, model, amp, test) -> dict:
    rows = test_subset(test, a.infill_sentences, 20_000, min_tokens=4)
    x0 = torch.from_numpy(rows).to(device)
    ordinary = (rows != PAD_ID) & (rows != CLS_ID) & (rows != SEP_ID)
    res = {"sentences": int(len(rows)), "mean_ordinary_tokens": float(ordinary.sum(1).mean()),
           "original": score(rows, device), "frac": {}}
    print(f"infill: {len(rows)} sentences, original gen_ppl {res['original']['gen_ppl']:.2f}", flush=True)
    for frac in a.infill_fracs:
        rng = np.random.default_rng(30_000 + int(round(frac * 100)))
        k = np.maximum(1, np.round(frac * ordinary.sum(1))).astype(np.int64)
        scores = np.where(ordinary, rng.random(rows.shape), np.inf)
        rank = scores.argsort(1).argsort(1)
        blank_np = ordinary & (rank < k[:, None])
        blank = torch.from_numpy(blank_np).to(device)
        res["frac"][str(frac)] = {"blanks": int(blank_np.sum()), "nfe": {}}
        for nfe in a.infill_nfe:
            per_seed = []
            for seed in a.seeds:
                g = make_generator(seed, device)
                outs, dvs = [], []
                for s in range(0, len(rows), a.sample_batch):
                    sl = slice(s, s + a.sample_batch)
                    z, dv, _, _ = sample_traced(model, 0, SEQ_LEN, nfe, g, amp, init=(x0[sl], blank[sl]))
                    outs.append(z.cpu().numpy())
                    dvs.append(dv.cpu().numpy())
                z, dv = np.concatenate(outs), np.concatenate(dvs)
                assert (z[~blank_np] == rows[~blank_np]).all()
                drafted = np.where(blank_np, dv, rows)
                per_seed.append({
                    "token_accuracy": float((z[blank_np] == rows[blank_np]).mean()),
                    "draft_token_accuracy": float((dv[blank_np] == rows[blank_np]).mean()),
                    "review_changed_frac": float((z[blank_np] != dv[blank_np]).mean()),
                    "gen_ppl": score(z, device)["gen_ppl"],
                    "gen_ppl_with_drafts": score(drafted, device)["gen_ppl"]})
            summ = summarize(per_seed)
            res["frac"][str(frac)]["nfe"][str(nfe)] = {"summary": summ, "per_seed": per_seed}
            print(f"infill frac {frac} nfe {nfe}: acc {summ['token_accuracy']['mean']:.4f} "
                  f"(draft {summ['draft_token_accuracy']['mean']:.4f})  gen_ppl {summ['gen_ppl']['mean']:.1f} "
                  f"(with drafts {summ['gen_ppl_with_drafts']['mean']:.1f})", flush=True)
    return res


def stage_mauve(a, device, arm, model, amp, test) -> dict:
    import mauve

    def run(p_text, q_text):
        o = mauve.compute_mauve(p_text=p_text, q_text=q_text, device_id=0 if device.type == "cuda" else -1,
                                featurize_model_name="gpt2-large", batch_size=64, verbose=False)
        return {"mauve": float(o.mauve), "frontier_integral": float(o.frontier_integral),
                "num_buckets": int(getattr(o, "num_buckets", -1)), "p": len(p_text), "q": len(q_text)}

    n = a.mauve_samples
    both = test_subset(test, 2 * n, 40_000)
    ref_a = [t for t in decode(both[:n]) if t.strip()]
    ref_b = [t for t in decode(both[n:]) if t.strip()]
    res = {"settings": {"package": f"mauve-text {getattr(mauve, '__version__', '0.4.0')}",
                        "featurize_model_name": "gpt2-large", "num_buckets": "auto (n/10)",
                        "kmeans_explained_var": 0.9, "kmeans_num_redo": 5, "kmeans_max_iter": 500,
                        "mauve_scaling_factor": 5, "max_text_length": 1024, "seed": 25,
                        "batch_size": 64, "samples": n, "sample_seed": a.mauve_seed,
                        "text": "decode() of BERT ids, lower-cased, special tokens dropped; "
                                "p = real test sentences, q = sentence-level samples"},
           "real_vs_real": run(ref_a, ref_b), "nfe": {}}
    print(f"mauve real vs real: {res['real_vs_real']['mauve']:.4f}", flush=True)
    for nfe in a.mauve_nfe:
        g = make_generator(a.mauve_seed, device)
        if arm == "mdlm":
            from eval_mdlm_lm1b import ancestral_sample
            (ids,), _ = draw(lambda m: ancestral_sample(model, m, SEQ_LEN, nfe, g, amp)[:1], n, a.sample_batch)
            sent, ok = mdlm_first_sentence(ids)
            sent = sent[ok]
        else:
            (ids, _, _), _ = draw(lambda m: sample_traced(model, m, SEQ_LEN, nfe, g, amp), n, a.sample_batch)
            sent = truncate_at_sep(ids)
        texts = [t for t in decode(sent) if t.strip()]
        e = run(ref_a, texts) | {"samples_drawn": int(len(ids)), "texts_used": len(texts)}
        print(f"mauve nfe {nfe}: {e['mauve']:.4f}  ({len(texts)} texts)", flush=True)
        if arm != "mdlm":
            lc, _, _, _ = draw_lencond(model, test, n, a.sample_batch, nfe, make_generator(a.mauve_seed, device),
                                       amp, a.mauve_seed)
            texts = [t for t in decode(truncate_at_sep(lc)) if t.strip()]
            e = {"unconditional_truncated_at_first_sep": e,
                 "lencond": run(ref_a, texts) | {"samples_drawn": int(len(lc)), "texts_used": len(texts)}}
            print(f"mauve nfe {nfe} lencond: {e['lencond']['mauve']:.4f}  ({len(texts)} texts)", flush=True)
        res["nfe"][str(nfe)] = e
    return res


# --------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, choices=["uniform", "spike_half", "mdlm"])
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default=str(ROOT / "data" / "lm1b"))
    p.add_argument("--stages", nargs="*", default=None)
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--nfe", type=int, nargs="*", default=[8, 16, 32, 64, 128, 256])
    p.add_argument("--num-samples", type=int, default=1024)
    p.add_argument("--sample-batch", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--amp", type=int, default=1)
    p.add_argument("--ablate-blocks", type=int, default=50_000)
    p.add_argument("--ablate-mc", type=int, default=4)
    p.add_argument("--ablate-seed", type=int, default=0)
    p.add_argument("--ablate-nfe", type=int, nargs="*", default=[32, 128])
    p.add_argument("--infill-sentences", type=int, default=2000)
    p.add_argument("--infill-fracs", type=float, nargs="*", default=[0.25, 0.5])
    p.add_argument("--infill-nfe", type=int, nargs="*", default=[2, 32])
    p.add_argument("--mauve-samples", type=int, default=5000)
    p.add_argument("--mauve-nfe", type=int, nargs="*", default=[32, 128])
    p.add_argument("--mauve-seed", type=int, default=1000)
    a = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(a.amp) and device.type == "cuda"
    all_stages = ["reference", "seeds", "ablate_bound", "ablate_sample", "infill", "mauve"]
    stages = a.stages or (["reference", "seeds", "mauve"] if a.arm == "mdlm" else all_stages)
    if a.arm == "mdlm":
        from eval_mdlm_lm1b import load_model
        ckpt = a.ckpt or "checkpoints/mdlm_lm1b_emoe_baseline/model.safetensors"
        model = load_model(ckpt, device)
        note = ("third-party MDLM trained on sentence-packed LM1B: confounded reference, not a like-for-like "
                "baseline; `sentence` = first complete sentence between inner [CLS] separators")
    else:
        ckpt = a.ckpt or f"checkpoints/draft_lm1b_{a.arm}/final.pt"
        model, _ = load_draft_state(ckpt, device, use_ema=True)
        note = "`sentence` = sample truncated after its first [SEP]; samples without one are kept whole"
    test = load_lm1b("test", a.data_dir)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    res |= {"arm": a.arm, "ckpt": str(Path(ckpt).resolve()), "device": str(device), "amp": amp, "note": note}

    for st in stages:
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if st == "reference":
            r = stage_reference(a, device, test)
        elif st == "seeds":
            r = stage_seeds(a, device, a.arm, model, amp, test)
        elif st == "ablate_bound":
            r = stage_ablate_bound(a, device, model, amp, test)
        elif st == "ablate_sample":
            r = stage_ablate_sample(a, device, a.arm, model, amp, test)
        elif st == "infill":
            r = stage_infill(a, device, model, amp, test)
        elif st == "mauve":
            try:
                r = stage_mauve(a, device, a.arm, model, amp, test)
            except Exception as e:  # report, do not substitute
                r = {"error": f"{type(e).__name__}: {e}"}
                print("mauve failed:", r["error"], flush=True)
        else:
            raise ValueError(st)
        r["seconds"] = round(time.time() - t0, 1)
        res[st] = r
        out.write_text(json.dumps(res, indent=2, allow_nan=False))
        print(f"[{st}] done in {r['seconds']}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
