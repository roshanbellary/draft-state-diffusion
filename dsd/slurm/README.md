# SLURM job for MDLM on text8

`train_mdlm.sbatch` runs `dsd.train_mdlm` on one GPU with the shared
virtualenv `../text8/.venv`. The launch logic (shared with
`text8/slurm/train_evaluator.sbatch`) is in
`../../scripts/slurm_train_common.sh`; every environment variable is listed at
the top of that file.

Always submit **from `dsd/`**: paths, the log directory and the virtualenv are
relative to the submit directory. The account comes from your Slurm default
or `--account`.

```bash
cd dsd

# single run (config seed 0 -> checkpoints/mdlm_text8/)
sbatch slurm/train_mdlm.sbatch

# continue a run that stopped at its time limit: the same command
sbatch slurm/train_mdlm.sbatch

# three seeds, one GPU per array task -> checkpoints/mdlm_text8_seed{0,1,2}/
sbatch --array=0-2 slurm/train_mdlm.sbatch

# one explicit seed / step budget / config
sbatch --export=ALL,SEED=1,MAX_STEPS=500000 slurm/train_mdlm.sbatch
sbatch --export=ALL,CONFIG=configs/my_mdlm.yaml,OUT_DIR=checkpoints/mdlm_b256 slurm/train_mdlm.sbatch

# full GPU (7-day maximum) instead of the 90 GB slice
sbatch --partition=dgx-b200 --qos=dgx --time=2-00:00:00 slurm/train_mdlm.sbatch
```

A seed given through `SEED` or a job array appends `_seed<N>` to the config's
`out_dir`; with neither, the config's seed and `out_dir` are used unchanged
(`checkpoints/mdlm_text8/best.pt`, the path the other READMEs use). Batch size
has no command-line override: change it in the YAML or point `CONFIG` at
another file.

## Defaults

| | default | why |
|---|---|---|
| partition / QOS | `b200-mig90` / `mig` | shortest queue (about an hour when the full-GPU estimate was days); 2-day maximum, one GPU per job |
| time limit | `1-00:00:00` | **placeholder**: MDLM throughput is not measured yet; a full run needs several segments on the slice |
| `--signal` | `B:USR1@1200` | more than one `last.pt` interval (`save_every: 2000` steps) |
| CPUs / memory | not requested | the site sets 14 CPUs / 112 GB per slice; asking for more raises the charge |

Admission compares GPUs x time limit with the remaining monthly budget, so set
`--time` from a measurement. The only numbers so far are for the 85M
evaluator of the same width and depth (batch 512, bf16, `b200-mig90`: 3.50
steps/s uncompiled, 4.51 with `torch.compile`, 45.4 GB peak, so batch 512
does not fit the 45 GB slice). If MDLM matched 3.50 steps/s:

```bash
python3 ../scripts/slurm_estimate.py --steps-per-sec 3.50 --steps 1000000 --gpu mig90 \
    --time-limit 1-00:00:00 --eval-every 10000 --eval-sec 5 --save-every 2000 --seeds 3
#   79.6 h per run -> 4 segments of 24 h; 239 GPU-hours expected for 3 seeds;
#   24 GPU-hours per pending job at admission; --signal=B:USR1@1080 or more
```

Disk: a full-size run keeps about 0.75 GB (`best.pt`) + 1.5 GB (`last.pt`),
plus a 1.5 GB temporary while `last.pt` is rewritten. The job refuses to
start with less than `MIN_FREE_GB` (default 6) free; three seeds need about
11 GB. `last.pt` can be deleted once a run has its `DONE` file.

## Restart behaviour

- The trainer writes `last.pt` every `save_every` steps and at every
  evaluation, atomically (temporary file, then rename); it holds the
  optimizer, EMA and all RNG states. The job always passes `--resume`, so it
  continues from `last.pt` when there is one.
- The trainer has no signal handling. Shortly before the time limit Slurm
  sends `SIGUSR1` to the job script, which waits for the next `last.pt`
  refresh and stops the trainer right after it, so a time-limited segment
  loses seconds, not up to `save_every` steps. The job then exits 0 and the
  log says `SEGMENT ENDED`. A finished run says `RUN COMPLETE` and leaves a
  `DONE` file in the output directory; submitting again is then a no-op.
- Keep `MAX_STEPS`, the config and the seed identical across segments.
- Failures exit non-zero: 3 = CUDA unavailable in the venv on the node (the
  job refuses to train on CPU), 4 = too little free disk, 75 = time limit
  reached before the first checkpoint, 143 = cancelled.

## Chaining segments

Two ways, both bounded:

```bash
# (a) self-resubmitting: a segment that ends at its limit *with a new last.pt*
#     submits the next one; at most MAX_SEGMENTS jobs in total (default 6).
#     A job that crashes, is cancelled or wrote no checkpoint never resubmits.
sbatch --export=ALL,CHAIN=1,MAX_SEGMENTS=5 slurm/train_mdlm.sbatch
sbatch --array=0-2 --export=ALL,CHAIN=1,MAX_SEGMENTS=5 slurm/train_mdlm.sbatch   # each seed chains itself

# (b) fixed chain submitted up front (accrues queue priority while waiting)
j1=$(sbatch --parsable slurm/train_mdlm.sbatch)
j2=$(sbatch --parsable --dependency=afterok:$j1 --kill-on-invalid-dep=yes slurm/train_mdlm.sbatch)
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
OMP_NUM_THREADS=2 ALLOW_CPU=1 CONFIG=configs/mdlm_smoke.yaml MAX_STEPS=100 \
    OUT_DIR=/tmp/$USER-mdlm-dryrun bash slurm/train_mdlm.sbatch
```

`ALLOW_CPU=1` bypasses the CUDA guard and must never be set for a real job.
`sbatch --test-only slurm/train_mdlm.sbatch` validates the request and prints
an estimated start time without submitting.

## Draft-state diffusion on LM1B

`prepare_lm1b.sbatch` (data, once), `train_draft_lm1b.sbatch` (one arm per job, `CONFIG=` selects
the arm, chains 2-day segments on a full B200 by default) and `eval_draft_lm1b.sbatch` (`ARM=`).
The full run sequence and the checks to make are in `../../AGENTS.md`; the method is in
`../docs/draft_lm1b.md`. Throughput at batch 512 has not been measured, so the segment length is
a placeholder until a pilot gives it/s (AGENTS.md step 2).

## Teacher-draft fine-tuning and evaluation on OpenWebText

| script | what it does |
|---|---|
| `prepare_owt.sbatch` | downloads and tokenizes OpenWebText once into `data/owt` (CPU; `SPLITS=valid` for validation only) |
| `train_td_owt.sbatch` | fine-tunes one arm from the official MDLM checkpoint on a `b200-mig90` slice; `CONFIG=configs/td_owt_<arm>.yaml` selects the arm; chains segments and resumes from `last.pt` |
| `eval_owt.sbatch` | runs one stage of `scripts/eval_owt.py` (`STAGE=bound`, `data` or `sample`, arguments in `ARGS`) |
| `submit_owt_e0.sh` | submits the baseline evaluation of the released MDLM, ReMDM and ProSeCo checkpoints |
| `submit_owt_arms.sh` | submits the evaluation of our fine-tuned arms (`PRECISION`, `ABLATIONS`, `ARMS`, `DRY_RUN=1`) |
| `run_script.sbatch` | runs an arbitrary script on a slice (used for short diagnostics) |
| `bench_teacher_draft.sbatch`, `td_lm1b_pilot.sbatch` | per-step cost benchmark and the short LM1B fine-tuning smoke test |

- Measured at length 1024 with micro-batch 64 × `grad_accum` 4 on one slice: about 0.69 optimizer
  steps/s for the MDLM control and 0.33 for a teacher-draft arm (two extra teacher passes per step),
  so 20,000 steps took about 8 and 17 hours.
- `train_td_owt.sbatch` sets `RUN_LOCK=1`: a job holds `<out_dir>/RUN_LOCK` while training, so the same
  arm can also be queued on the full-GPU partition (`--partition=dgx-b200 --qos=dgx`) and only the copy
  that starts first trains. The lock is off by default for the other job scripts.
- Submit training from a pinned git worktree and do not edit it while its jobs are queued or running:
  the launcher, configs and code are read at run time. Commands and the remaining rules are in
  `../../AGENTS.md`.
