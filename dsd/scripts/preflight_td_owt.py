"""Pre-flight of the OpenWebText teacher-draft runs on the official MDLM checkpoint.

    python scripts/preflight_td_owt.py [--blocks 32] [--batch-size 4] [--device cpu] [--out results/...json]
    python scripts/preflight_td_owt.py --arms mdlm_control r3_copy_g025 r3_copy_g05   # configs/td_owt_<arm>.yaml

For the four ``configs/td_owt_*.yaml`` arms, exactly as the training CLI
builds them:

1. loads the checkpoint named by the config through ``dsd.teacher_draft``
   and, independently, through ``dsd.upstream_ckpt.load_upstream`` (the loader
   that reproduced the published validation perplexity), and compares the
   visible arm's step-0 logits (drafts shown as masks) and the MDLM arm's
   logits with the reference network's on the same validation blocks;
2. estimates each arm's step-0 bound on evenly spaced validation blocks, and
   on the same blocks the reference MDLM NELBO with the evaluation code's own
   estimator (``scripts/eval_owt.py``, t on (0, 1]);
3. with ``--train-steps N`` runs N optimizer steps of each arm on the real
   ``data/owt`` train split in a temporary directory (wiring check only).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsd import owt_data  # noqa: E402
from dsd.mdlm import make_generator  # noqa: E402
from dsd.teacher_draft import DRAFT, FINAL, MASK, build_kernel, build_model, estimate_bound  # noqa: E402
from dsd.train_mdlm import subsample_blocks  # noqa: E402
from dsd.train_teacher_draft import TeacherDraftTrainConfig, resolve_spec, teacher_spec, train  # noqa: E402
from dsd.upstream_ckpt import load_upstream  # noqa: E402

ARMS = ("mdlm_control", "teacher_visible", "teacher_hidden", "uniform_visible")


def reference_nelbo(ref, blocks, batch, seed, amp):
    """MDLM NELBO in nats per token with t stratified on (0, 1] (the 'full' estimator of eval_owt.run_bound)."""
    device = ref.device
    g = torch.Generator(device=device).manual_seed(seed)
    tot = 0.0
    for lo in range(0, len(blocks), batch):
        x0 = torch.from_numpy(np.asarray(blocks[lo: lo + batch]).astype(np.int64)).to(device)
        B = x0.shape[0]
        u = torch.rand(B, generator=g, device=device, dtype=torch.float64)
        t = 1.0 - (u / B + torch.arange(B, device=device) / B) % 1
        masked = torch.rand(x0.shape, generator=g, device=device, dtype=torch.float64) < ((1 - 1e-3) * t)[:, None]
        xt = torch.where(masked, ref.mask_id, x0)
        ce = -torch.gather(ref.log_p(xt, torch.float32, amp), -1, x0[..., None]).squeeze(-1)
        tot += float((torch.where(masked, ce.double(), 0.0) / t[:, None]).sum())
    return tot / (len(blocks) * blocks.shape[1])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--blocks", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--bound-mc", type=int, default=1)
    p.add_argument("--train-steps", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="")
    p.add_argument("--arms", nargs="+", default=list(ARMS),
                   help="config names after td_owt_ (the first one supplies the checkpoint and the data)")
    a = p.parse_args(argv)
    arms = tuple(a.arms)
    device = torch.device(a.device)
    amp = device.type == "cuda"
    cfgs = {arm: TeacherDraftTrainConfig.from_yaml(ROOT / "configs" / f"td_owt_{arm}.yaml") for arm in arms}
    c0 = cfgs[arms[0]]
    init = resolve_spec(c0.init_from)
    valid = owt_data.load_owt("valid", str(ROOT / c0.data_dir) if not Path(c0.data_dir).is_absolute() else c0.data_dir)
    blocks = np.asarray(subsample_blocks(valid, a.blocks))
    res = {"init_from": init, "blocks": int(len(blocks)), "device": str(device)}

    ref, info = load_upstream(init["path"], device)
    res["reference"] = {k: info[k] for k in ("sha256", "params", "mask_id", "config")}
    print(f"reference: {info['params']:,} parameters, mask id {info['mask_id']}, sha256 {info['sha256'][:12]}", flush=True)

    # 1. step-0 logits against the reference network
    x0 = torch.from_numpy(blocks[:2].astype(np.int64)).to(device)
    d = torch.randint(0, 50000, x0.shape, generator=make_generator(0, device), device=device)
    for arm in [n for n in arms if n != "uniform_visible"]:  # the uniform arm is the visible network again
        m = cfgs[arm].model
        model = build_model(m, init).eval().to(device)
        stage = model.q_stage(x0.shape, torch.full((len(x0),), 0.5, device=device), make_generator(1, device))
        if m.arm == "mdlm":
            assert not (stage == DRAFT).any()
        values = torch.where(stage == DRAFT, d, x0)
        with torch.no_grad():
            out = model.logits(values, stage, torch.zeros(len(x0), device=device)).float()
            shown = torch.where(stage == FINAL, x0, ref.mask_id) if m.arm == "visible" else \
                torch.where(stage == MASK, ref.mask_id, values)
            want = ref.logits(shown, amp=False).float()
        if out.shape[-1] == want.shape[-1] - 1:  # the model drops the mask logit
            want = torch.cat([want[..., :ref.mask_id], want[..., ref.mask_id + 1:]], -1)
        else:
            want[..., ref.mask_id] = float("-inf")
        finite = torch.isfinite(want) & torch.isfinite(out)
        diff = float((out[finite] - want[finite]).abs().max())
        res[f"{arm}_step0"] = {"max_abs_logit_diff": diff, "bit_identical": bool(torch.equal(out, want)),
                               "new_params": model.num_params() - info["params"],
                               "positions": {n: int((stage == s).sum()) for n, s in
                                             (("mask", MASK), ("draft", DRAFT), ("final", FINAL))}}
        print(f"{arm:16s} step-0 logits vs reference: max |diff| {diff:.3g}  new params "
              f"{res[f'{arm}_step0']['new_params']}", flush=True)
        del model

    # 2. step-0 bounds
    t0 = time.time()
    nats = reference_nelbo(ref, blocks, a.batch_size, 0, amp)
    res["reference_nelbo"] = {"nelbo_nats": nats, "ppl": math.exp(nats), "seconds": round(time.time() - t0, 1)}
    print(f"reference MDLM NELBO on these blocks: {nats:.4f} nats/token (ppl {math.exp(nats):.2f})", flush=True)
    res["step0_bounds"] = {}
    for arm in arms:
        cfg = cfgs[arm]
        model = build_model(cfg.model, init).eval().to(device)
        kernel = build_kernel(cfg.model, teacher_spec(cfg), device, cfg.kernel_chunk)
        t0 = time.time()
        r = estimate_bound(model, kernel, blocks, a.batch_size, seed=0, n_mc=a.bound_mc, amp=amp)
        r["seconds"] = round(time.time() - t0, 1)
        res["step0_bounds"][arm] = r
        print(f"{arm:16s} B {r['nelbo_nats']:.4f} nats/token (ppl {r['ppl']:.2f})  propose "
              f"{r['mask_term_nats']:.4f}  review {r['draft_term_nats']:.4f}  credit {r['credit_nats']:.4f}"
              f"  [{r['seconds']}s]", flush=True)
        del model, kernel

    # 3. a few optimizer steps on the real training data
    if a.train_steps:
        res["train_steps"] = {}
        for arm in arms:
            with tempfile.TemporaryDirectory() as tmp:
                raw = __import__("yaml").safe_load(open(ROOT / "configs" / f"td_owt_{arm}.yaml"))
                raw.update(out_dir=tmp, device=str(device), batch_size=2, grad_accum=2, max_steps=a.train_steps,
                           warmup_steps=1, log_every=1, eval_every=a.train_steps, save_every=0, val_blocks=2,
                           eval_batch_size=2, final_eval_blocks=2, smoke=True)
                cfg = TeacherDraftTrainConfig.from_dict(raw)
                t0 = time.time()
                report = train(cfg)
                res["train_steps"][arm] = {"steps": a.train_steps, "seconds": round(time.time() - t0, 1),
                                           "valid_nelbo_bpc": report.get("valid_nelbo_bpc") if report else None,
                                           "wrote_final": report is not None}
                print(f"{arm:16s} {a.train_steps} optimizer steps on data/owt ok [{res['train_steps'][arm]['seconds']}s]",
                      flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2, default=str))
    return res


if __name__ == "__main__":
    main()
