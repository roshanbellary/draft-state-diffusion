"""Sample-quality evaluation of the DNA / codon arms at equal network calls.

    python scripts/eval_bio.py --modality dna --ckpt checkpoints/td_dna_teacher_visible_rho050/final.pt \
        --judge checkpoints/judge_dna/best.pt --out results/bio/dna/teacher_visible_rho050.json
    python scripts/eval_bio.py --modality dna --ckpt checkpoints/td_dna_mdlm_control/final.pt ...   # MDLM / ReMDM
    python scripts/eval_bio.py --modality dna --ckpt checkpoints/mdlm_dna/best.pt ...               # stage-1 MDLM

What is sampled (every cell: ``--num-samples`` sequences of 1024 tokens, unconditional):

* a draft-state arm (visible / hidden): ``dsd.draft_samplers.sample_draft`` with repeated review
  ``redraft_eta`` = eta (0 = the default sampler, each draft reviewed once);
* an MDLM checkpoint (the stage-2 ``mdlm`` control arm, or the stage-1 ``mdlm_<modality>/best.pt``):
  ``dsd.upstream_samplers.sample``, MDLM ancestral for eta = 0 and ReMDM (max-capped remasking,
  sigma = min(eta, (1 - alpha_s) / alpha_t)) for eta > 0.

Both samplers run T steps on linspace(1, 1e-5, T + 1) plus one final call, so T is matched in
network calls (NFE = T + 1 per sequence, measured and stored). No nucleus (top-p = 1), float64
sampling (``precision="exact"``) for every model. Sampling seeds: ``--seeds``.

Metrics per (T, eta, seed): judge bits/token (all positions and content positions; lower = the
judge finds the samples more likely), and every metric of ``dsd.bio_metrics`` (k-mer JS, GC,
entropy, and for codons stop codons, codon usage, gene length), against ``--ref-split`` held-out
rows. The held-out rows get the same metrics once (``reference``), and ``data_baseline`` scores
``--num-samples`` rows of the other held-out split as if they were a sample set (the floor of the
finite-sample k-mer JS, the data's own train overlap and diversity). For codons the headline judge
number is ``judge_seq_bits`` (total bits per gene over content positions), next to gene length.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsd import bio_metrics, codon_data, dna_data  # noqa: E402
from dsd.bio_judge import load_judge, score  # noqa: E402
from dsd.draft_samplers import DraftSpec, as_upstream, sample_draft  # noqa: E402
from dsd.teacher_draft import TeacherDraft, TeacherDraftConfig, load_backbone_into, load_teacher_draft  # noqa: E402
from dsd.upstream_samplers import SamplerSpec, sample as sample_mdlm  # noqa: E402

LOADERS = {"dna": dna_data.load_dna, "codon": codon_data.load_codon}
DECODE = {"dna": dna_data.decode, "codon": lambda r: " ".join(codon_data.decode_row(r))}


def load_model(path: str, device):
    """(model, kind, info): kind 'draft' for a visible / hidden arm, 'mdlm' (an UpstreamDenoiser)
    for the stage-2 mdlm arm or a stage-1 MDLM checkpoint of ``dsd.train_mdlm``."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    mc = raw.get("model_cfg") or {}
    if "arm" in mc:
        model, meta = load_teacher_draft(path, device)
        c = model.cfg
        info = {"path": path, "arm": c.arm, "rho": c.rho, "step": meta.get("step")}
        return (as_upstream(model), "mdlm", info) if c.arm == "mdlm" else (model, "draft", info)
    # stage-1 MDLM (dsd.mdlm.MDLM): the same backbone, wrapped as the mdlm arm
    from dsd.dit import DiTConfig

    bb = mc["backbone"] if isinstance(mc["backbone"], dict) else mc["backbone"].__dict__
    cfg = TeacherDraftConfig(backbone=DiTConfig(**bb), mask_id=int(mc["num_classes"]), arm="mdlm",
                             seq_len=int(mc["seq_len"]), time_conditioning=bool(mc.get("time_conditioning", False)))
    model = TeacherDraft(cfg)
    load_backbone_into(model.backbone, {"path": path, "use_ema": True})
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return as_upstream(model), "mdlm", {"path": path, "arm": "mdlm_stage1", "step": raw.get("step")}


def run_cell(model, kind, T, eta, seed, n, batch, L, device, amp, fwd_batch):
    rows, nfe, extra = [], [], {}
    for start in range(0, n, batch):
        b = min(batch, n - start)
        g = torch.Generator(device=device).manual_seed(
            int(np.random.SeedSequence([seed, T, int(round(eta * 1000)), start]).generate_state(1)[0]))
        if kind == "draft":
            x, st = sample_draft(model, DraftSpec(steps=T, nucleus_p=1.0, precision="exact", redraft_eta=eta),
                                 b, L, g, amp, fwd_batch)
            for k in ("reviews", "changed", "redrafted"):
                extra[k] = extra.get(k, 0.0) + float(np.asarray(st[k]).sum())
        else:
            spec = SamplerSpec(method="mdlm" if eta == 0 else "remdm-cap", steps=T, nucleus_p=1.0, eta=eta,
                               precision="exact")
            x, st = sample_mdlm(model, spec, b, L, g, amp, fwd_batch)
            extra["remasked"] = extra.get("remasked", 0.0) + float(np.asarray(st["remasked"]).sum())
        rows.append(x.cpu().numpy().astype(np.uint8))
        nfe.append(np.asarray(st["nfe"]))
    out = {k: v / n for k, v in extra.items()}
    if kind == "draft" and extra.get("reviews"):
        out["changed_frac"] = extra["changed"] / extra["reviews"]
    return np.concatenate(rows)[:n], float(np.concatenate(nfe).mean()), out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", required=True, choices=sorted(LOADERS))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--judge", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--T", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    p.add_argument("--etas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--num-samples", type=int, default=512)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--fwd-batch", type=int, default=128)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--ref-split", default="test", choices=["valid", "test"])
    p.add_argument("--ref-rows", type=int, default=2048, help="evenly spaced held-out rows (0 = all)")
    p.add_argument("--examples", type=int, default=4)
    p.add_argument("--train-rows", type=int, default=50000,
                   help="evenly spaced train rows whose k-grams form the train-overlap set (0 = all)")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(a.data_dir) if a.data_dir else ROOT / "data" / a.modality
    ref_all = LOADERS[a.modality](a.ref_split, data_dir)
    sel = np.linspace(0, len(ref_all) - 1, min(a.ref_rows, len(ref_all))).astype(int) if a.ref_rows else np.arange(len(ref_all))
    ref_rows = np.asarray(ref_all[sel])
    tr_all = LOADERS[a.modality]("train", data_dir)
    tsel = np.linspace(0, len(tr_all) - 1, min(a.train_rows, len(tr_all))).astype(int) if a.train_rows else np.arange(len(tr_all))
    ref = bio_metrics.Reference(ref_rows, a.modality, train_rows=np.asarray(tr_all[tsel]))
    judge = load_judge(a.judge, device)
    ref_judge = score(judge, ref_rows, a.modality, device=device)
    # data-vs-data baseline: num_samples held-out rows of the other split, scored like a sample set
    other = "valid" if a.ref_split == "test" else "test"
    oth_all = LOADERS[a.modality](other, data_dir)
    osel = np.linspace(0, len(oth_all) - 1, min(a.num_samples, len(oth_all))).astype(int)
    oth_rows = np.asarray(oth_all[osel])
    oth_judge = score(judge, oth_rows, a.modality, device=device)
    baseline = {"split": other, "rows": int(len(oth_rows)), "judge_bits_all": float(oth_judge["all"].mean()),
                "judge_bits_content": float(oth_judge["content"].mean()),
                "judge_seq_bits": float(oth_judge["content_sum"].mean()),
                **bio_metrics.sample_metrics(oth_rows, ref)}
    model, kind, info = load_model(a.ckpt, device)
    L = ref_rows.shape[1]
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    res.update({"name": a.name or out_path.stem, "modality": a.modality, "checkpoint": info, "kind": kind,
                "sampler": "draft (redraft_eta)" if kind == "draft" else "mdlm / remdm-cap (eta)",
                "num_samples": a.num_samples, "nucleus_p": 1.0, "precision": "exact",
                "reference": {"split": a.ref_split, "rows": int(len(ref_rows)), "train_rows": int(len(tsel)),
                              **ref.summary(), "judge_bits_all": float(ref_judge["all"].mean()),
                              "judge_bits_content": float(ref_judge["content"].mean()),
                              "judge_seq_bits": float(ref_judge["content_sum"].mean())},
                "data_baseline": baseline})
    cells = {(c["T"], c["eta"], c["seed"]): c for c in res.get("cells", [])}
    for T in a.T:
        for eta in a.etas:
            for seed in a.seeds:
                if (T, eta, seed) in cells:
                    continue
                t0 = time.time()
                rows, nfe, extra = run_cell(model, kind, T, eta, seed, a.num_samples, a.batch, L, device,
                                            a.amp, a.fwd_batch)
                js = score(judge, rows, a.modality, device=device)
                cell = {"T": T, "eta": eta, "seed": seed, "nfe_mean": nfe, "seconds": round(time.time() - t0, 1),
                        "judge_bits_all": float(js["all"].mean()),
                        "judge_bits_all_se": float(js["all"].std() / np.sqrt(len(rows))),
                        "judge_bits_content": float(js["content"].mean()),
                        "judge_seq_bits": float(js["content_sum"].mean()),
                        "judge_seq_bits_se": float(js["content_sum"].std() / np.sqrt(len(rows))),
                        **bio_metrics.sample_metrics(rows, ref), **extra,
                        "examples": [DECODE[a.modality](r)[:300] for r in rows[: a.examples]]}
                cells[(T, eta, seed)] = cell
                res["cells"] = sorted(cells.values(), key=lambda c: (c["T"], c["eta"], c["seed"]))
                tmp = out_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(res, indent=1))
                tmp.replace(out_path)
                print(f"{res['name']} T={T:4d} eta={eta:.2f} seed={seed}  nfe {nfe:6.1f}  judge {cell['judge_bits_all']:.4f}"
                      f"  js6 {cell['kmer_js_6']:.4f}  H1 {cell['unigram_entropy']:.3f}  ({cell['seconds']}s)", flush=True)
    print(f"done -> {out_path}")


if __name__ == "__main__":
    main()
