"""List, and optionally relabel, the OpenWebText evaluation runs in Weights & Biases.

    python scripts/owt_wandb_curate.py                 # list job_type eval-owt runs
    python scripts/owt_wandb_curate.py --apply rules.json

``rules.json`` maps a run id to ``{"tags": [...], "group": "...", "notes": "...", "name": "..."}``;
only the given fields are changed and tags are added to the existing ones. Nothing is deleted.
Needs ``WANDB_ENTITY`` / ``WANDB_PROJECT`` (defaults: the project's team and ``draft-state-diffusion``).
"""

from __future__ import annotations

import argparse
import json
import os


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apply", default=None)
    p.add_argument("--job-type", default="eval-owt")
    a = p.parse_args(argv)
    import wandb

    api = wandb.Api()
    path = f"{os.environ.get('WANDB_ENTITY', 'pedbb-university-of-pennsylvania')}/" \
           f"{os.environ.get('WANDB_PROJECT', 'draft-state-diffusion')}"
    if a.apply:
        rules = json.load(open(a.apply))
        for rid, r in rules.items():
            run = api.run(f"{path}/{rid}")
            if "tags" in r:
                run.tags = sorted(set(run.tags) | set(r["tags"]))
            for k in ("group", "notes", "name"):
                if k in r:
                    setattr(run, k, r[k])
            run.update()
            print("updated", rid, run.name, run.tags, run.group)
        return
    for run in sorted(api.runs(path, filters={"jobType": a.job_type}), key=lambda r: r.created_at):
        c, s = run.config, run.summary
        meta = c.get("run_meta") or {}
        print(json.dumps({"id": run.id, "name": run.name, "state": run.state, "created": run.created_at,
                          "group": run.group, "tags": run.tags, "config": c.get("config"),
                          "precision": c.get("precision"), "nucleus_p": c.get("nucleus_p"),
                          "n": c.get("num_samples"), "slurm": meta.get("slurm_job_id"),
                          "out_dir": (meta.get("out_dir") or "")[-40:], "commit": (meta.get("git_commit") or "")[:7],
                          "T": s.get("T"), "gen_ppl": s.get("owt/gen_ppl")}))


if __name__ == "__main__":
    main()
