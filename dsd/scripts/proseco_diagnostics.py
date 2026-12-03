"""Diagnostics for ProSeCo training dynamics (CPU smoke scale; never for results).

Runs the real training loop (``dsd.train_mdlm.train`` with the ProSeCo model,
exactly as ``dsd.train_proseco`` does) for one configuration and several
seeds, and records what the loop itself does not log:

  per step        pre-clip gradient norm (so: how often clipping is active),
                  draft error at masked / unmasked positions of the training
                  batch, both loss terms
  every N steps   gradient norm of the MDLM term alone, of the corrector term
                  alone, and their cosine similarity (two extra backward passes)
  at each eval    (EMA weights, fixed validation blocks and noise)
                  nelbo_full     MDLM-term NELBO, t in [1e-3, 1]      (bits/char)
                  nelbo_lo/hi    its parts from draws with t < 0.1 / t >= 0.1
                  mdlm_t01       MDLM loss averaged over t ~ U[0.1, 1] (bits/char):
                                 the like-for-like number for models trained on
                                 different time ranges
                  draft error, corrector cross-entropy and corrected error,
                  split by masked / unmasked position, and how the draft at an
                  unmasked position depends on the visible token there
                  (``unmasked_draft_*``: see ``draft_map``)

Every configuration is the smoke config plus ``--set key=value`` overrides
(``model.*`` keys go to ProSeCoConfig, ``model.backbone.*`` to the DiT). Plain
MDLM is ``model.corrector_loss_weight=0 model.sampling_eps_training=0.001``
(tests/test_proseco.py checks that this trains exactly like ``train_mdlm``).

    python scripts/proseco_diagnostics.py --name recipe --out-root /scratch/dir --seeds 0 1 2
    python scripts/proseco_diagnostics.py --name mdlm --out-root /scratch/dir --seeds 0 1 2 \
        --set model.corrector_loss_weight=0 model.sampling_eps_training=0.001
    python scripts/proseco_diagnostics.py --summarize /scratch/dir

One process, one run at a time; a finished seed (``diag.json`` present) is
skipped, so the command can be repeated after an interruption.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsd import train_mdlm  # noqa: E402
from dsd.mdlm import LN2, MDLM, make_generator  # noqa: E402
from dsd.proseco import ProSeCo  # noqa: E402
from dsd.train_proseco import ProSeCoTrainConfig  # noqa: E402

T_SPLIT = 0.1  # upstream's training minimum time; fixed here for every model


# --------------------------------------------------------------------------
# held-out diagnostics
# --------------------------------------------------------------------------
def draft_map(xt_tok: torch.Tensor, draft_tok: torch.Tensor, num_classes: int) -> dict:
    """How the draft at an unmasked position depends on the visible token.

    For each visible symbol a, pi(a) is the most frequent draft symbol.
    determinism  share of unmasked positions whose draft is pi(visible token)
                 (1.0 = the draft there is a function of the token alone)
    fixed        number of symbols with pi(a) == a (identity = all present)
    two_cycles   number of symbols with pi(pi(a)) == a and pi(a) != a
    present      number of symbols seen
    """
    counts = torch.zeros(num_classes, num_classes, dtype=torch.long)
    counts.index_put_((xt_tok, draft_tok), torch.ones_like(xt_tok), accumulate=True)
    present = counts.sum(1) > 0
    pi = counts.argmax(1)
    idx = torch.arange(num_classes)
    return {
        "unmasked_draft_determinism": counts.max(1).values.sum().item() / max(1, counts.sum().item()),
        "unmasked_draft_fixed": int((present & (pi == idx)).sum()),
        "unmasked_draft_two_cycles": int((present & (pi != idx) & (pi[pi] == idx)).sum()),
        "unmasked_draft_present": int(present.sum()),
        "unmasked_draft_pi": pi.tolist(),
    }


@torch.no_grad()
def heldout(model: ProSeCo, blocks, batch_size: int, seed: int) -> dict:
    blocks = torch.as_tensor(np.asarray(blocks).astype(np.int64))
    was_training = model.training
    model.eval()
    s = dict.fromkeys(("nelbo_full", "nelbo_lo", "mdlm_t01", "draft_err_m", "draft_err_u", "n_m", "n_u",
                       "corr_ce_m", "corr_ce_u", "corr_err_m", "corr_err_u"), 0.0)
    toks, drafts = [], []
    for i, start in enumerate(range(0, len(blocks), batch_size)):
        x0 = blocks[start : start + batch_size].to(model.device)
        B = len(x0)
        # (1) the standard bound, t stratified over [sampling_eps, 1], split at T_SPLIT
        g = make_generator(int(np.random.SeedSequence([seed, 11, i]).generate_state(1)[0]), model.device)
        t = MDLM.sample_t(model, B, g, x0.device)
        nll = MDLM.nll(model, x0, g, t=t)["nll"].double().mean(1) / LN2
        s["nelbo_full"] += nll.sum().item()
        s["nelbo_lo"] += nll[t < T_SPLIT].sum().item()
        # (2) t stratified over [T_SPLIT, 1]: MDLM loss and the corrector on the model's own drafts
        g = make_generator(int(np.random.SeedSequence([seed, 12, i]).generate_state(1)[0]), model.device)
        t = model.sample_t(B, g, x0.device, eps=T_SPLIT)
        sigma, _ = model.noise(t)
        xt = model.q_xt(x0, model.noise.move_chance(t)[:, None], g)
        masked = xt == model.mask_id
        logp = model.log_p_full(xt, sigma).double()
        lp = torch.gather(logp, -1, x0[..., None]).squeeze(-1)
        s["mdlm_t01"] += (torch.where(masked, -lp / t[:, None], 0.0).mean(1) / LN2).sum().item()
        pred = logp.argmax(-1)
        draft = pred if model.cfg.use_model_outputs_as_corrector_input else torch.where(masked, pred, x0)
        clogp = model.log_p_full(draft, sigma).double()
        cce = -torch.gather(clogp, -1, x0[..., None]).squeeze(-1) / LN2
        cerr = clogp.argmax(-1) != x0
        derr = pred != x0  # the first pass's own output, also where the draft keeps x0
        for tag, sel in (("m", masked), ("u", ~masked)):
            s[f"n_{tag}"] += sel.sum().item()
            s[f"draft_err_{tag}"] += derr[sel].sum().item()
            s[f"corr_ce_{tag}"] += cce[sel].sum().item()
            s[f"corr_err_{tag}"] += cerr[sel].sum().item()
        toks.append(xt[~masked].cpu())
        drafts.append(pred[~masked].cpu())
    model.train(was_training)
    n = len(blocks)
    out = {"nelbo_full": s["nelbo_full"] / n, "nelbo_lo": s["nelbo_lo"] / n,
           "nelbo_hi": (s["nelbo_full"] - s["nelbo_lo"]) / n, "mdlm_t01": s["mdlm_t01"] / n}
    for tag in ("m", "u"):
        for k in ("draft_err", "corr_ce", "corr_err"):
            out[f"{k}_{tag}"] = s[f"{k}_{tag}"] / max(1.0, s[f"n_{tag}"])
    out.update(draft_map(torch.cat(toks), torch.cat(drafts), model.num_classes))
    return out


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------
def run(cfg: ProSeCoTrainConfig, grad_every: int, bucket: int, segment: int = 0) -> dict | None:
    """Train one configuration with the recorders attached. With ``segment``
    > 0 at most that many steps are run per call (the loop's own --resume
    machinery; the recorders are kept in ``rec.json``); returns None until the
    run is complete."""
    rec_path = Path(cfg.out_dir) / "rec.json"
    rec = {"clip_norm": [], "g_mdlm": [], "g_corr": [], "cos": [], "g_step": [],
           "mdlm_bits": [], "corr": [], "derr_m": [], "derr_u": [], "seconds": 0.0}
    if rec_path.exists():
        rec = json.loads(rec_path.read_text())

    def loss_fn(model, x0, generator, step):
        out = model.losses(x0, generator, step=step)
        mdlm = model.cfg.mdlm_loss_weight * out["mdlm_loss"].mean()
        active = out["corrector_xt"] is not None
        corr = model.cfg.corrector_loss_weight * out["corrector_loss"].mean() if active else None
        rec["mdlm_bits"].append(out["mdlm_loss"].detach().mean().item() / LN2)
        rec["corr"].append(out["corrector_loss"].detach().mean().item())
        if active:
            masked = out["xt"] == model.mask_id
            wrong = out["model_draft"] != x0
            rec["derr_m"].append(wrong[masked].float().mean().item())
            rec["derr_u"].append(wrong[~masked].float().mean().item() if (~masked).any() else float("nan"))
        if step % grad_every == 0:
            params = [p for p in model.parameters() if p.requires_grad]

            def flat(loss):
                gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                                  for g, p in zip(gs, params)])

            gm = flat(mdlm)
            rec["g_step"].append(step)
            rec["g_mdlm"].append(gm.norm().item())
            if active:
                gc = flat(corr)
                rec["g_corr"].append(gc.norm().item())
                rec["cos"].append((torch.dot(gm, gc) / (gm.norm() * gc.norm() + 1e-30)).item())
        return out["loss"].mean(), {}

    mark = {"n": len(rec["clip_norm"])}

    def eval_fn(model, blocks, cfg_, use_amp, n_mc):
        h = heldout(model, blocks, cfg_.eval_batch_size, cfg_.val_seed)
        # progressive record (EMA held-out numbers + raw-weight training means since
        # the last eval), so an interrupted or timed-out run still leaves data
        a, b = mark["n"], len(rec["clip_norm"])
        if b > a:
            mark["n"] = b
            norms = np.asarray(rec["clip_norm"][a:b])
            gi = [i for i, st in enumerate(rec["g_step"]) if a <= st < b]
            off = len(rec["g_step"]) - len(rec["g_corr"])
            line = {"step": b, **{k: v for k, v in h.items() if k != "unmasked_draft_pi"},
                    "train_mdlm_bits": float(np.mean(rec["mdlm_bits"][a:b])),
                    "train_corr": float(np.mean(rec["corr"][a:b])),
                    "grad_norm_total": float(norms.mean()),
                    "clip_active_frac": float((norms > cfg.grad_clip).mean()),
                    "grad_norm_mdlm": float(np.mean([rec["g_mdlm"][i] for i in gi])) if gi else None}
            gc = [i - off for i in gi if i - off >= 0]
            if gc:
                line["grad_norm_corr"] = float(np.mean([rec["g_corr"][i] for i in gc]))
                line["grad_cos"] = float(np.mean([rec["cos"][i] for i in gc]))
            n_d = len(rec["derr_m"])  # draft entries exist only while the corrector is active
            lo = max(0, n_d - (b - a))
            if n_d > lo:
                line["train_draft_err_masked"] = float(np.nanmean(rec["derr_m"][lo:]))
                line["train_draft_err_unmasked"] = float(np.nanmean(rec["derr_u"][lo:]))
            with open(Path(cfg.out_dir) / "evals.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
            print("EVAL " + json.dumps(line), flush=True)
        return h["nelbo_full"], h  # the loop keeps h in its history (and across resumes)

    real_clip = torch.nn.utils.clip_grad_norm_

    def spy_clip(parameters, max_norm, *a, **k):
        total = real_clip(parameters, max_norm, *a, **k)
        rec["clip_norm"].append(float(total))
        return total

    torch.nn.utils.clip_grad_norm_ = spy_clip
    try:
        t0 = time.time()
        done = len(rec["clip_norm"])
        report = train_mdlm.train(cfg, resume=done > 0, stop_at=done + segment if segment else None,
                                  model_cls=ProSeCo, loss_fn=loss_fn, eval_fn=eval_fn)
        rec["seconds"] += time.time() - t0
    finally:
        torch.nn.utils.clip_grad_norm_ = real_clip
    if report is None:
        rec_path.write_text(json.dumps(rec))
        return None
    rec_path.unlink(missing_ok=True)
    history, seconds = report["history"], rec["seconds"]

    def buckets(xs, steps=None):
        """Means over consecutive ``bucket``-step windows."""
        xs = np.asarray(xs, dtype=float)
        steps = np.arange(len(xs)) if steps is None else np.asarray(steps)
        return [float(np.nanmean(xs[(steps >= a) & (steps < a + bucket)]))
                if ((steps >= a) & (steps < a + bucket)).any() else None
                for a in range(0, cfg.max_steps, bucket)]

    norms = np.asarray(rec["clip_norm"])
    gs = rec["g_step"]
    gs_c = gs[len(gs) - len(rec["g_corr"]):]  # corrector entries exist only once it is active
    return {
        "history": history, "seconds": seconds, "bucket": bucket,
        "grad_norm_total": buckets(norms),
        "clip_active_frac": buckets(norms > cfg.grad_clip) if cfg.grad_clip else None,
        "grad_norm_mdlm": buckets(rec["g_mdlm"], gs),
        "grad_norm_corr": buckets(rec["g_corr"], gs_c) if rec["g_corr"] else None,
        "grad_cos": buckets(rec["cos"], gs_c) if rec["cos"] else None,
        "train_mdlm_bits": buckets(rec["mdlm_bits"]),
        "train_corr": buckets(rec["corr"]),
        "train_draft_err_masked": buckets(rec["derr_m"]) if len(rec["derr_m"]) == cfg.max_steps else None,
        "train_draft_err_unmasked": buckets(rec["derr_u"]) if len(rec["derr_u"]) == cfg.max_steps else None,
    }


def set_key(raw: dict, dotted: str, value):
    d = raw
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def parse_value(text: str):
    v = yaml.safe_load(text)
    if isinstance(v, str):
        try:
            return float(v)  # yaml reads "1e9" as a string
        except ValueError:
            return v
    return v


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------
def summarize(out_root: Path, keys: list[str]) -> None:
    def ms(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return "     -     "
        return f"{np.mean(vals):6.3f}±{np.std(vals, ddof=1) if len(vals) > 1 else 0:5.3f}"

    for d in sorted(p for p in out_root.iterdir() if p.is_dir()):
        runs = [json.loads(f.read_text()) for f in sorted(d.glob("seed*/diag.json"))]
        if not runs:
            continue
        print(f"\n== {d.name}  seeds={[r['seed'] for r in runs]}  overrides={runs[0]['overrides']}")
        steps = [h["step"] for h in runs[0]["history"]]
        print("  step   " + "  ".join(f"{k:>12s}" for k in keys))
        for j, st in enumerate(steps):
            print(f"  {st:5d}  " + "  ".join(f"{ms([r['history'][j][k] for r in runs]):>12s}" for k in keys))
        print("  per-seed final:", {k: [round(r["history"][-1][k], 3) for r in runs] for k in keys[:3]})
        b = runs[0]["bucket"]
        for k in ("grad_norm_mdlm", "grad_norm_corr", "grad_cos", "grad_norm_total", "clip_active_frac",
                  "train_draft_err_masked", "train_draft_err_unmasked"):
            if runs[0].get(k) is None:
                continue
            n = len(runs[0][k])
            print(f"  {k:26s} per {b} steps: " + " ".join(
                f"{np.mean([r[k][i] for r in runs if r[k][i] is not None]):7.3f}" for i in range(n)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summarize", default=None, help="print tables for every configuration under this directory")
    p.add_argument("--keys", nargs="*", default=["nelbo_full", "mdlm_t01", "nelbo_lo", "draft_err_m", "draft_err_u",
                                                 "corr_err_m", "corr_err_u", "unmasked_draft_fixed"])
    p.add_argument("--name")
    p.add_argument("--out-root")
    p.add_argument("--config", default=str(ROOT / "configs" / "proseco_smoke.yaml"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--grad-every", type=int, default=5)
    p.add_argument("--bucket", type=int, default=50)
    p.add_argument("--val-blocks", type=int, default=256)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--segment", type=int, default=0,
                   help="run at most this many steps per invocation (repeat the command to continue)")
    args = p.parse_args(argv)
    if args.summarize:
        summarize(Path(args.summarize), args.keys)
        return
    for seed in args.seeds:
        out_dir = Path(args.out_root) / args.name / f"seed{seed}"
        if (out_dir / "diag.json").exists():
            print(f"skip {out_dir} (done)")
            continue
        with open(args.config) as f:
            raw = yaml.safe_load(f)
        raw.update(val_blocks=args.val_blocks, eval_batch_size=args.eval_batch_size, final_eval_blocks=16, log_every=10**9)
        for kv in args.set:
            k, v = kv.split("=", 1)
            set_key(raw, k, parse_value(v))
        raw.update(seed=seed, out_dir=str(out_dir), device=args.device, smoke=True)
        if args.device == "cuda" and not torch.cuda.is_available():
            sys.exit("--device cuda requested but torch.cuda.is_available() is False")
        cfg = ProSeCoTrainConfig.from_dict(raw)
        res = run(cfg, args.grad_every, args.bucket, args.segment)
        if res is None:
            print(f"[{args.name} seed {seed}] segment done, not finished; repeat the command to continue")
            return
        res.update(name=args.name, seed=seed, overrides=args.set, max_steps=cfg.max_steps)
        (out_dir / "last.pt").unlink(missing_ok=True)  # keep best.pt only
        with open(out_dir / "diag.json", "w") as f:
            json.dump(res, f)
        h = res["history"][-1]
        print(f"[{args.name} seed {seed}] {res['seconds']:.0f}s  step {h['step']}  nelbo_full {h['nelbo_full']:.3f}  "
              f"mdlm_t01 {h['mdlm_t01']:.3f}  draft_err m/u {h['draft_err_m']:.3f}/{h['draft_err_u']:.3f}  "
              f"corr_err m/u {h['corr_err_m']:.3f}/{h['corr_err_u']:.3f}", flush=True)


if __name__ == "__main__":
    main()
