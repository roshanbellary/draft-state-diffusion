#!/bin/bash
# Train draft-state diffusion on LM1B (one arm per job, one GPU, restartable).
#
# Submit from dsd/ (see ../AGENTS.md and slurm/README.md):
#   sbatch --export=ALL,CONFIG=configs/draft_lm1b_uniform.yaml    slurm/train_draft_lm1b.sbatch
#   sbatch --export=ALL,CONFIG=configs/draft_lm1b_spike_half.yaml slurm/train_draft_lm1b.sbatch
# The same command continues a run from <out_dir>/last.pt. With CHAIN=1 (the
# default here) a segment that hits the time limit resubmits itself until
# max_steps (1M) is reached, up to MAX_SEGMENTS (default 6) segments.
# Other environment variables: ../../scripts/slurm_train_common.sh.
#
#SBATCH --job-name=draft-lm1b
# Full B200 (7-day maximum). Throughput is NOT measured yet; the 2-day segment
# is a placeholder (see slurm/README.md for how to set it from a measurement).
#SBATCH --partition=dgx-b200
#SBATCH --qos=dgx
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
# SIGUSR1 this many seconds before the limit: more than one last.pt interval
# (save_every 2000 steps) plus one monitor evaluation (10k sentences).
#SBATCH --signal=B:USR1@1800
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

RUN_LABEL="draft-state LM1B"
PY_MODULE="dsd.train_draft_state"
DEFAULT_CONFIG="configs/draft_lm1b_uniform.yaml"
DEFAULT_PYTHON="../text8/.venv/bin/python"
SELF_SBATCH="slurm/train_draft_lm1b.sbatch"
# final.pt ~1.3 GB + last.pt ~2.6 GB (+ one temporary copy while rewriting)
DEFAULT_MIN_FREE_GB=10
CHAIN="${CHAIN:-1}"

COMMON="${SLURM_SUBMIT_DIR:-$PWD}/../scripts/slurm_train_common.sh"
if [[ ! -f "${COMMON}" ]]; then
    echo "ERROR: ${COMMON} not found; submit this script from the dsd/ directory" >&2
    exit 2
fi
# shellcheck source=../../scripts/slurm_train_common.sh
source "${COMMON}"
