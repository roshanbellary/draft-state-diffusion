"""OpenWebText (length 1024) evaluation of released MDLM-lineage checkpoints
under the protocol of the ReMDM and ProSeCo papers (experiment E0 of
``brainstorming/10-openwebtext-experiment-slate.md``; details in
``docs/results_owt_round1.md``, section "Protocol").

    # validation perplexity of the official MDLM checkpoint
    python scripts/eval_owt.py bound --ckpt checkpoints/mdlm_owt_official --name mdlm

    # the "Data" row: metrics of real validation blocks
    python scripts/eval_owt.py data

    # samples + metrics for one row of the published table, T = sampling-step budget
    python scripts/eval_owt.py sample --config mdlm    --ckpt checkpoints/mdlm_owt_official    --T 128 256
    python scripts/eval_owt.py sample --config remdm   --ckpt checkpoints/mdlm_owt_official    --T 128 1024
    python scripts/eval_owt.py sample --config proseco --ckpt checkpoints/proseco_owt_official --T 128

``--config`` selects the settings each paper used for its table row
(``paper_spec``); ``--precision exact`` replaces upstream's low-precision
nucleus filter by a float64 one.

The fine-tuned arms of ``dsd.train_teacher_draft`` (experiments E1 / E2,
``docs/owt_arm_eval.md``) use the same stages; ``--ckpt`` is then a training
checkpoint (``final.pt``). The MDLM control goes through ``--config mdlm`` (or
``remdm``), i.e. the code path of the released checkpoint; the visible and
hidden arms through ``--config draft``:

    python scripts/eval_owt.py sample --config mdlm  --ckpt checkpoints/td_owt_r1_mdlm_control/final.pt --name td-mdlm-control --T 32 64 128
    python scripts/eval_owt.py sample --config draft --ckpt checkpoints/td_owt_r1_teacher_visible/final.pt --name td-teacher-visible --T 32 64 128 --score-drafts
    python scripts/eval_owt.py sample --config draft --ckpt ... --name td-teacher-visible-hide_others --T 32 128 --ablation hide_others
    python scripts/eval_owt.py bound --ckpt checkpoints/td_owt_r1_mdlm_control/final.pt --name td-mdlm-control

Samples are written to
``<out-dir>/samples/<name>_T<T>_seed<seed>.npz`` batch by batch, so an
interrupted job resumes, and the metrics to ``<out-dir>/<name>/T<T>_seed<seed>.json``.
Run from ``dsd/``. With ``WANDB_PROJECT`` set, every result is also logged
(``dsd/tracking.py``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsd import owt_data, owt_metrics, tracking  # noqa: E402
from dsd.draft_samplers import ABLATIONS, DraftSpec, as_upstream, load_arm, sample_draft  # noqa: E402
from dsd.upstream_samplers import SamplerSpec, sample  # noqa: E402

LN2 = math.log(2.0)
NOISE_EPS = 1e-3

# Published OpenWebText numbers (MAUVE, gen-PPL, entropy) per sampling-step budget T.
# MDLM and ReMDM: Wang et al. 2025 (arXiv 2503.00307), Table 1; ProSeCo: Schiff et al.
# 2026 (arXiv 2602.11590), Table 2. 5,000 samples, length 1024, nucleus p = 0.9.
PUBLISHED = {
    "data": {0: (1.00, 14.8, 5.44)},
    "mdlm": {128: (0.015, 61.5, 5.52), 256: (0.023, 55.8, 5.49), 512: (0.031, 53.0, 5.48),
             1024: (0.042, 51.3, 5.46)},
    "remdm": {128: (0.057, 42.5, 5.43), 256: (0.216, 30.5, 5.34), 512: (0.350, 21.1, 5.21),
              1024: (0.403, 28.6, 5.38)},
    "proseco": {128: (0.295, 23.1, 5.45), 256: (0.557, 16.5, 5.39), 512: (0.597, 13.2, 5.29),
                1024: (0.604, 10.9, 5.22)},
}
PUBLISHED_VAL_PPL = {"mdlm": 23.21}  # Sahoo et al. 2024, Table 2 (upper bound, last 100k documents)


def paper_spec(config: str, T: int, precision: str = "upstream", nucleus_p: float = 0.9) -> SamplerSpec:
    """The sampler settings behind each published row, for a step budget T.

    mdlm     MDLM ancestral sampling with caching, T steps.
    remdm    ReMDM as in the main table of Wang et al.: for T < L the max-capped
             schedule with eta = 0.04; for T >= L the loop strategy with
             eta = 0.02, t_on = 0.55, t_off = 0.05, alpha_on = 0.9.
    proseco  T / 4 unmasking steps, a corrector loop after every step with
             S = 3 corrector steps, each updating the 100 most confident
             changes (Schiff et al., Appendix C.3), so about T network calls.
    """
    kw = dict(nucleus_p=nucleus_p, precision=precision)
    if config == "mdlm":
        return SamplerSpec(method="mdlm", steps=T, **kw)
    if config == "remdm":
        if T < owt_data.SEQ_LEN:
            return SamplerSpec(method="remdm-cap", steps=T, eta=0.04, **kw)
        return SamplerSpec(method="remdm-loop", steps=T, eta=0.02, t_on=0.55, t_off=0.05, alpha_on=0.9, **kw)
    if config == "proseco":
        if T % 4:
            raise ValueError("the ProSeCo budget T must be a multiple of 4")
        return SamplerSpec(method="proseco", steps=T // 4, corrector_steps=3, corrector_top_k=100,
                           corrector_every=1, **kw)
    raise ValueError(f"unknown config {config!r}")


def load_for_eval(a, device):
    """(model, info) for ``a.ckpt``. A released checkpoint and the ``mdlm`` arm
    of a training run come back as an ``UpstreamDenoiser`` (one code path for
    both); a visible or hidden arm as the ``TeacherDraft`` model, which only
    ``sample --config draft`` can use."""
    ov = None
    if a.arm_step0 and a.step0_draft_source:
        ov = {"draft_source": a.step0_draft_source, "renoise_rate": a.step0_renoise_rate,
              "renoise_source": a.step0_renoise_source}
    model, info = load_arm(a.ckpt, device, step0=a.arm_step0, step0_overrides=ov)
    arm = info.get("arm")
    draft_arm = arm in ("visible", "hidden")
    wants_draft = a.stage == "sample" and a.config == "draft"
    if draft_arm and not wants_draft:
        raise SystemExit(f"{a.ckpt} is a {arm} arm: use `sample --config draft` (its bound is in the training report)")
    if wants_draft and not draft_arm:
        raise SystemExit("--config draft needs a visible or hidden arm (a training checkpoint, or --arm-step0)")
    if arm == "mdlm":
        model = as_upstream(model)
    return model, info


def result_name(a) -> str:
    """Directory of the results: ``--name``, or the config with the nucleus
    precision and the ablation appended when they are not the defaults."""
    if a.name:
        return a.name
    name = a.config if a.precision == "upstream" else f"{a.config}-{a.precision}"
    return name if a.ablation == "none" else f"{name}-{a.ablation}"


def device_of(arg: str) -> torch.device:
    return torch.device("cuda" if arg == "auto" and torch.cuda.is_available() else ("cpu" if arg == "auto" else arg))


def reference_blocks(data_dir: Path, n: int, seed: int, offset: int = 0) -> np.ndarray:
    """``n`` validation blocks at random without replacement (upstream draws its
    MAUVE references at random from the validation loader). ``offset`` skips
    the first ``offset`` draws, which gives a disjoint second set."""
    valid = owt_data.load_owt("valid", data_dir)
    perm = np.random.default_rng(seed).permutation(len(valid))[offset: offset + n]
    return np.asarray(valid[np.sort(perm)]).astype(np.int64)


def reference_features(out_dir: Path, data_dir: Path, n: int, seed: int, offset: int = 0) -> np.ndarray:
    path = out_dir / f"mauve_ref_features_n{n}_seed{seed}_off{offset}.npy"
    if path.exists():
        return np.load(path)
    feats = owt_metrics.mauve_features(owt_data.decode(reference_blocks(data_dir, n, seed, offset)), name="p")
    np.save(path, feats)
    return feats


def score(tokens: np.ndarray, device, out_dir: Path, data_dir: Path, ref_seed: int, mauve: bool,
          gen_ppl_batch: int) -> dict:
    texts = owt_data.decode(tokens)
    res = {"num_samples": int(len(tokens)), **owt_metrics.sample_entropy(tokens),
           **owt_metrics.gen_ppl(texts, device, batch_size=gen_ppl_batch),
           "masks_in_samples": int((tokens == owt_data.MASK_ID).sum()),
           "eos_per_sample": float((tokens == owt_data.EOS_ID).sum(1).mean())}
    if mauve:
        ref = reference_features(out_dir, data_dir, len(tokens), ref_seed)
        res.update(owt_metrics.mauve_score(ref, owt_metrics.mauve_features(texts, name="q")))
        res["mauve_reference"] = f"{len(ref)} random validation blocks, seed {ref_seed}"
    res["examples"] = [t[:600] for t in texts[:3]]
    return res


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------
@torch.no_grad()
def run_bound(a) -> dict:
    """Continuous-time MDLM NELBO on validation blocks, all 1024 positions
    counted (upstream counts BOS and EOS). ``upstream`` follows the released
    evaluation: t stratified on [1e-3, 1]; ``full`` uses (0, 1]."""
    device = device_of(a.device)
    model, info = load_for_eval(a, device)
    blocks = owt_data.load_owt("valid", a.data_dir)
    if a.bound_blocks and a.bound_blocks < len(blocks):
        idx = np.linspace(0, len(blocks) - 1, a.bound_blocks).round().astype(int)
        blocks = np.asarray(blocks[idx])
    out = {"checkpoint": info, "blocks": int(len(blocks)), "tokens": int(len(blocks)) * owt_data.SEQ_LEN,
           "published_ppl": PUBLISHED_VAL_PPL.get(a.name)}
    t0 = time.time()
    tot = {"upstream": 0.0, "full": 0.0}
    g = torch.Generator(device=device).manual_seed(a.seed)
    for lo in range(0, len(blocks), a.batch):
        x0 = torch.from_numpy(np.asarray(blocks[lo: lo + a.batch]).astype(np.int64)).to(device)
        B = x0.shape[0]
        u = torch.rand(B, generator=g, device=device, dtype=torch.float64)
        u = (u / B + torch.arange(B, device=device) / B) % 1  # one t per stratum (antithetic)
        for key, t in (("upstream", (1 - 1e-3) * u + 1e-3), ("full", 1.0 - u)):
            masked = torch.rand(x0.shape, generator=g, device=device, dtype=torch.float64) < ((1 - NOISE_EPS) * t)[:, None]
            xt = torch.where(masked, model.mask_id, x0)
            ce = -torch.gather(model.log_p(xt, torch.float32, a.amp), -1, x0[..., None]).squeeze(-1)
            tot[key] += float((torch.where(masked, ce.double(), 0.0) / t[:, None]).sum())
        if (lo // a.batch) % 50 == 0:
            done = lo + B
            print(f"bound {done}/{len(blocks)}  ppl(upstream) {math.exp(tot['upstream'] / (done * owt_data.SEQ_LEN)):.3f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
    for key, v in tot.items():
        nats = v / out["tokens"]
        out[key] = {"nelbo_nats": nats, "nelbo_bits": nats / LN2, "ppl": math.exp(nats)}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def run_data(a) -> dict:
    """Metrics of real text: the published "Data" row, and MAUVE between two
    disjoint sets of validation blocks as the ceiling of our MAUVE setup."""
    device = device_of(a.device)
    out_dir, data_dir = Path(a.out_dir), Path(a.data_dir)
    toks = reference_blocks(data_dir, a.num_samples, a.ref_seed)
    res = score(toks, device, out_dir, data_dir, a.ref_seed, False, a.gen_ppl_batch)
    if not a.no_mauve:
        p = reference_features(out_dir, data_dir, a.num_samples, a.ref_seed)
        q = reference_features(out_dir, data_dir, a.num_samples, a.ref_seed, offset=a.num_samples)
        res.update(owt_metrics.mauve_score(p, q))
        res["mauve_reference"] = "two disjoint sets of random validation blocks"
    res["published"] = dict(zip(("mauve", "gen_ppl", "entropy"), PUBLISHED["data"][0]))
    return res


def run_sample(a, T: int, model, info, tracker) -> dict:
    device = device_of(a.device)
    out_dir, data_dir = Path(a.out_dir), Path(a.data_dir)
    draft = a.config == "draft"
    if draft:
        spec = DraftSpec(steps=T, nucleus_p=a.nucleus_p, precision=a.precision, ablation=a.ablation,
                         ablation_groups=a.ablation_groups, redraft_eta=a.redraft_eta,
                         review_temperature=a.review_temperature)
    else:
        spec = paper_spec(a.config, T, a.precision, a.nucleus_p)
        if a.remdm_eta is not None:
            if a.config != "remdm":
                raise ValueError("--remdm-eta applies to --config remdm")
            spec = dataclasses.replace(spec, eta=a.remdm_eta)
    name = result_name(a)
    tag = f"{name}_T{T}_seed{a.seed}"
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    (out_dir / name).mkdir(parents=True, exist_ok=True)
    npz = out_dir / "samples" / f"{tag}.npz"
    toks, stats, aux, secs = [], {}, {}, 0.0
    if npz.exists():
        z = np.load(npz)
        toks = [z["tokens"]]
        stats = {k[6:]: [z[k]] for k in z.files if k.startswith("stats_")}
        aux = {k[4:]: [z[k]] for k in z.files if k.startswith("aux_")}  # per-token arrays (first drafts)
        secs = float(z["seconds"])
    done = sum(len(t) for t in toks)
    while done < a.num_samples:
        b = min(a.batch, a.num_samples - done)
        # one generator per batch, a function of (seed, batch start): resuming gives the same samples
        g = torch.Generator(device=device).manual_seed(int(np.random.SeedSequence([a.seed, T, done]).generate_state(1)[0]))
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        x, st = (sample_draft if draft else sample)(model, spec, b, a.seq_len, g, a.amp, a.fwd_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        batch_secs = time.time() - t0
        secs += batch_secs
        projected = batch_secs / b * a.num_samples / 3600
        if a.max_hours and projected > a.max_hours:
            # refuse a run that would cost more than was budgeted for it
            print(f"SKIP {tag}: one batch of {b} took {batch_secs:.0f}s, so {a.num_samples} samples need about "
                  f"{projected:.1f} h, above --max-hours {a.max_hours}", flush=True)
            return {"name": name, "T": T, "skipped": True, "projected_hours": projected}
        toks.append(x.cpu().numpy().astype(np.uint16))
        for k, v in st.items():
            if k.startswith("aux_"):
                aux.setdefault(k[4:], []).append(np.asarray(v).astype(np.uint16))
            else:
                stats.setdefault(k, []).append(np.atleast_1d(np.asarray(v)))
        done += b
        np.savez(npz.with_suffix(".tmp.npz"), tokens=np.concatenate(toks), seconds=secs,
                 **{f"stats_{k}": np.concatenate(v) for k, v in stats.items()},
                 **{f"aux_{k}": np.concatenate(v) for k, v in aux.items()})
        os.replace(npz.with_suffix(".tmp.npz"), npz)
        print(f"{tag}: {done}/{a.num_samples} samples, {secs:.0f}s sampling, "
              f"mean nfe {np.concatenate(stats['nfe']).mean():.1f}", flush=True)
    tokens = np.concatenate(toks)[: a.num_samples].astype(np.int64)
    stats = {k: np.concatenate(v) for k, v in stats.items()}
    res = {"name": name, "config": a.config, "T": T, "seed": a.seed, "spec": spec.to_dict(), "checkpoint": info,
           "nfe_mean": float(stats["nfe"].mean()), "nfe_sd": float(stats["nfe"].std()),
           "sampler_stats": {k: float(v.mean()) for k, v in stats.items() if k not in ("nfe", "row_forwards")},
           "network_row_forwards": int(stats["row_forwards"].sum()) if "row_forwards" in stats else None,
           "sampling_seconds": round(secs, 1), "samples_per_second": round(len(tokens) / max(secs, 1e-9), 4),
           "batch": a.batch, "amp": bool(a.amp)}
    if draft:
        n_reviews = float(stats["reviews"].sum())
        res["changed_frac"] = float(stats["changed"].sum()) / max(n_reviews, 1.0)  # reviews that changed the draft
        res["reviews_per_token"] = n_reviews / tokens.size
        res["ablation_forwards_per_sample"] = float(stats["ablation_forwards"].mean())
    if not a.no_score:
        t0 = time.time()
        res.update(score(tokens, device, out_dir, data_dir, a.ref_seed, not a.no_mauve, a.gen_ppl_batch))
        if draft and a.score_drafts:
            # the sequence of first drafts (every position as it was proposed), scored like a sample
            d = np.concatenate(aux["first_draft"])[: a.num_samples].astype(np.int64)
            res["drafts"] = {**owt_metrics.sample_entropy(d),
                             **owt_metrics.gen_ppl(owt_data.decode(d), device, batch_size=a.gen_ppl_batch),
                             "differs_from_final_frac": float((d != tokens).mean())}
        res["scoring_seconds"] = round(time.time() - t0, 1)
    pub = PUBLISHED.get(a.config, {}).get(T) if info.get("arm") is None else None
    if pub and a.precision == "upstream":
        res["published"] = dict(zip(("mauve", "gen_ppl", "entropy"), pub))
    (out_dir / name / f"T{T}_seed{a.seed}.json").write_text(json.dumps(res, indent=2) + "\n")
    line = {k: res.get(k) for k in ("mauve", "gen_ppl", "entropy", "nfe_mean", "samples_per_second")}
    print(f"RESULT {tag}: {json.dumps(line)}  published: {res.get('published')}", flush=True)
    tracker.log(tracking.scalars({k: v for k, v in res.items() if k != "T"}, "owt/"), T)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["bound", "data", "sample"])
    p.add_argument("--ckpt", default=None, help="checkpoint file, directory or Hugging Face repo id")
    p.add_argument("--config", choices=["mdlm", "remdm", "proseco", "draft"], default="mdlm",
                   help="draft: the visible / hidden arms of dsd.teacher_draft (dsd/draft_samplers.py)")
    p.add_argument("--arm-step0", choices=["visible", "hidden"], default=None,
                   help="build this arm at step 0 on a released checkpoint (pipeline checks, step-0 reference)")
    p.add_argument("--step0-draft-source", default=None, help="--arm-step0: draft source of the step-0 arm (e.g. copy)")
    p.add_argument("--step0-renoise-rate", type=float, default=0.0, help="--arm-step0 copy: re-noise rate g")
    p.add_argument("--step0-renoise-source", default="uniform", help="--arm-step0 copy: uniform | self")
    p.add_argument("--ablation", choices=list(ABLATIONS), default="none", help="--config draft: review ablation")
    p.add_argument("--ablation-groups", type=int, default=1,
                   help="extra forward passes per step and sequence for an ablation (0 = one per review, exact)")
    p.add_argument("--redraft-eta", type=float, default=0.0, help="--config draft: final -> draft remasking strength")
    p.add_argument("--remdm-eta", type=float, default=None,
                   help="--config remdm: remasking strength in place of the published value (give a --name)")
    p.add_argument("--review-temperature", type=float, default=1.0,
                   help="--config draft: temperature of the review draw (0 = argmax; proposals stay at 1)")
    p.add_argument("--score-drafts", action="store_true",
                   help="--config draft: also score the sequence of first drafts (gen-PPL, entropy)")
    p.add_argument("--seq-len", type=int, default=owt_data.SEQ_LEN, help=argparse.SUPPRESS)
    p.add_argument("--name", default=None, help="result name (default: the config)")
    p.add_argument("--T", type=int, nargs="+", default=[128])
    p.add_argument("--num-samples", type=int, default=5000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--fwd-batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--ref-seed", type=int, default=1)
    p.add_argument("--precision", choices=["upstream", "exact", "upstream-seq"], default="upstream")
    p.add_argument("--nucleus-p", type=float, default=0.9)
    p.add_argument("--max-hours", type=float, nargs="+", default=None,
                   help="per-T cap on the projected sampling time (one value, or one per T); a T whose "
                        "first batch projects above it is skipped")
    p.add_argument("--no-mauve", action="store_true")
    p.add_argument("--no-score", action="store_true")
    p.add_argument("--gen-ppl-batch", type=int, default=16)
    p.add_argument("--bound-blocks", type=int, default=0, help="evenly spaced validation blocks (0 = all)")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default="data/owt")
    p.add_argument("--out-dir", default="results/owt")
    p.add_argument("--wandb-group", default=None,
                   help="wandb run group ('' for none; default E0 for released checkpoints, E2-eval for trained arms)")
    p.add_argument("--wandb-tags", default=None,
                   help="comma-separated wandb tags, e.g. 'pilot,diagnostic' (default e0 / e2-eval)")
    a = p.parse_args(argv)

    def wandb_labels(arm):
        group = a.wandb_group if a.wandb_group is not None else ("E0" if arm is None else "E2-eval")
        tags = a.wandb_tags if a.wandb_tags is not None else ("e0" if arm is None else "e2-eval")
        if group:
            os.environ.setdefault("WANDB_RUN_GROUP", group)
        if tags:
            os.environ.setdefault("WANDB_TAGS", tags)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.stage == "data":
        wandb_labels(None)
        res = run_data(a)
        (out_dir / "data.json").write_text(json.dumps(res, indent=2) + "\n")
        t = tracking.start(out_dir / "wandb_data", {"stage": "data"}, job_type="eval-owt", name="owt-data", step_key="T")
        t.summary(tracking.scalars(res, "owt/"))
        t.finish()
        print("RESULT data:", json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=2))
        return
    if not a.ckpt:
        p.error("--ckpt is required for this stage")
    if a.stage == "bound":
        a.name = a.name or a.config
        res = run_bound(a)
        wandb_labels(res["checkpoint"].get("arm"))
        (out_dir / f"bound_{a.name}.json").write_text(json.dumps(res, indent=2) + "\n")
        t = tracking.start(out_dir / f"wandb_bound_{a.name}", {"stage": "bound", "ckpt": a.ckpt},
                           job_type="eval-owt", name=f"owt-bound-{a.name}", step_key="T")
        t.summary({f"owt/val_ppl_{k}": res[k]["ppl"] for k in ("upstream", "full")})
        t.finish()
        print("RESULT bound:", json.dumps(res, indent=2))
        return
    model, info = load_for_eval(a, device_of(a.device))
    wandb_labels(info.get("arm"))
    name = result_name(a)
    # self-describing run: method, nucleus variant, step budgets, batch, seed; filterable config
    budgets = f"T{min(a.T)}" + (f"-{max(a.T)}" if len(a.T) > 1 else "")
    run_name = f"owt-{name}-nucleus_{a.precision}-p{a.nucleus_p:g}-{budgets}-b{a.batch}-seed{a.seed}"
    tracker = tracking.start(out_dir / f"wandb_{name}_{budgets}_seed{a.seed}",
                             {"stage": "sample", "config": a.config, "result_name": name,
                              "precision": a.precision, "nucleus_precision": a.precision,
                              "nucleus_p": a.nucleus_p, "step_budgets": list(a.T), "batch": a.batch,
                              "fwd_batch": a.fwd_batch, "ckpt": a.ckpt, "seed": a.seed,
                              "arm": info.get("arm"), "draft_source": info.get("draft_source"),
                              "rho": info.get("rho"), "train_step": info.get("step"),
                              "ablation": a.ablation, "ablation_groups": a.ablation_groups,
                              "redraft_eta": a.redraft_eta, "review_temperature": a.review_temperature,
                              "num_samples": a.num_samples, "out_dir": str(out_dir)},
                             job_type="eval-owt", name=run_name, step_key="T")
    caps = a.max_hours or [0.0]
    if len(caps) not in (1, len(a.T)):
        p.error("--max-hours takes one value or one per T")
    for i, T in enumerate(a.T):
        a.max_hours = caps[i if len(caps) > 1 else 0]
        run_sample(a, T, model, info, tracker)
    tracker.finish()


if __name__ == "__main__":
    main()
