# SLURM job for the text8 evaluator

`train_evaluator.sbatch` runs `text8_pipeline.train_evaluator` on one GPU. The
launch logic (shared with `dsd/slurm/train_mdlm.sbatch`) is in
`../../scripts/slurm_train_common.sh`; every environment variable is listed at
the top of that file.

Always submit **from `text8/`**: paths, the log directory and the virtualenv
are relative to the submit directory. The account comes from your Slurm
default or `--account`.

```bash
cd text8

# single run (config seed 0 -> checkpoints/evaluator/)
sbatch slurm/train_evaluator.sbatch

# continue a run that stopped at its time limit: the same command
sbatch slurm/train_evaluator.sbatch

# three seeds, one GPU per array task -> checkpoints/evaluator_seed{0,1,2}/
sbatch --array=0-2 slurm/train_evaluator.sbatch

# one explicit seed / directory / config
sbatch --export=ALL,SEED=1 slurm/train_evaluator.sbatch
sbatch --export=ALL,SEED=1,OUT_DIR=checkpoints/ev_b512,CONFIG=configs/my_evaluator.yaml slurm/train_evaluator.sbatch

# full GPU instead of the 90 GB slice, different time limit
sbatch --partition=dgx-b200 --qos=dgx --time=06:00:00 slurm/train_evaluator.sbatch
```

A seed given through `SEED` or a job array appends `_seed<N>` to the config's
`out_dir`; with neither, the config's seed and `out_dir` are used unchanged
(so `checkpoints/evaluator/best.pt`, the path the other READMEs use, is the
plain single run). Batch size has no command-line override: change it in the
YAML or point `CONFIG` at another file.

## Defaults

| | default | why |
|---|---|---|
| partition / QOS | `b200-mig90` / `mig` | shortest queue; `evaluator.yaml` (batch 256) peaked at 23 GB, batch 512 at 45.4 GB (too big for `b200-mig45`) |
| time limit | `12:00:00` | 200k steps at the measured 6.54 steps/s (batch 256, bf16, uncompiled) is 8.6 h; recompute when batch size or steps change |
| `--signal` | `B:USR1@900` | more than one `last.pt` interval (2000 steps = 5 to 10 min) |
| CPUs / memory | not requested | the site sets 14 CPUs / 112 GB per slice; asking for more raises the charge |

Admission compares GPUs x time limit with the remaining monthly budget, so set
`--time` from the benchmark:

```bash
# batch 512 measured on b200-mig90: 3.50 steps/s (4.51 with torch.compile, which the trainer does not use yet)
python3 ../scripts/slurm_estimate.py --steps-per-sec 3.50 --steps 200000 --gpu mig90 \
    --eval-every 2000 --eval-sec 2 --save-every 2000
#   expected wall-clock 16.0 h, 1 segment, suggestion --time=18:30:00, --signal=B:USR1@1080
```

## Restart behaviour

- The trainer writes `last.pt` (and `best.pt` when validation improves) every
  `eval_every` steps, atomically (temporary file, then rename). The job always
  passes `--resume`, so it continues from `last.pt` when there is one.
- The trainer has no signal handling. Shortly before the time limit Slurm
  sends `SIGUSR1` to the job script, which waits for the next `last.pt`
  refresh and stops the trainer right after it, so a time-limited segment
  loses seconds, not up to `eval_every` steps. The job then exits 0 and the
  log says `SEGMENT ENDED`. A finished run says `RUN COMPLETE` and leaves a
  `DONE` file in the output directory; submitting again is then a no-op.
- Keep `MAX_STEPS`, the config and the seed identical across segments (the
  cosine schedule depends on `max_steps`).
- Failures exit non-zero: 3 = CUDA unavailable in the venv on the node (the
  job refuses to train on CPU), 4 = too little free disk, 75 = time limit
  reached before the first checkpoint, 143 = cancelled.

## Chaining segments

Two ways, both bounded:

```bash
# (a) self-resubmitting: a segment that ends at its limit *with a new last.pt*
#     submits the next one; at most MAX_SEGMENTS jobs in total (default 6).
#     A job that crashes, is cancelled or wrote no checkpoint never resubmits.
sbatch --export=ALL,CHAIN=1,MAX_SEGMENTS=3 slurm/train_evaluator.sbatch

# (b) fixed chain submitted up front (accrues queue priority while waiting)
j1=$(sbatch --parsable slurm/train_evaluator.sbatch)
j2=$(sbatch --parsable --dependency=afterok:$j1 --kill-on-invalid-dep=yes slurm/train_evaluator.sbatch)
```

In (b) a failed segment cancels the rest, and segments left over after
`RUN COMPLETE` exit immediately (or `scancel` them). Each pending job counts
its own time limit against the budget check. With (a), partition, QOS,
account, job name and time limit are copied from the running job; a
`--signal` given on the command line is not, so change it in the file or via
`SBATCH_SIGNAL`.

## Logs

`slurm/logs/<job-name>-<jobid>.out` (gitignored). Each log starts with the
node, `nvidia-smi`, the git commit, the config and the resolved overrides.
The job runs the working tree as it is when the job *starts*, not when it was
submitted.

## Dry run on the login node

The login node has no GPU and caps each user at **8 GB RAM and 4 cores in
total**; tests and anything heavier than a tiny smoke run belong in a job.
To exercise the launch logic only:

```bash
OMP_NUM_THREADS=2 ALLOW_CPU=1 CONFIG=configs/evaluator_smoke.yaml MAX_STEPS=100 \
    OUT_DIR=/tmp/$USER-ev-dryrun bash slurm/train_evaluator.sbatch
```

`ALLOW_CPU=1` bypasses the CUDA guard and must never be set for a real job.
`sbatch --test-only slurm/train_evaluator.sbatch` validates the request and
prints an estimated start time without submitting.
