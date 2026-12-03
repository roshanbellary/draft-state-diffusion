#!/bin/bash
# Train the frozen autoregressive text8 evaluator (one GPU, restartable).
#
# Submit from text8/ (see slurm/README.md):
#   sbatch [--account=<account>] slurm/train_evaluator.sbatch
# The same command starts a run and continues it from <out_dir>/last.pt.
#
# Defaults below are overridden from the command line, e.g.
#   sbatch --partition=dgx-b200 --qos=dgx --time=06:00:00 slurm/train_evaluator.sbatch
# Run parameters are environment variables (SEED, OUT_DIR, CONFIG, MAX_STEPS,
# CHAIN, ...), documented in ../scripts/slurm_train_common.sh.
#
# CPUs and memory are deliberately not requested: the site sets them per GPU
# and asking for more raises the charge.
#
#SBATCH --job-name=t8-evaluator
# 90 GB slice: evaluator.yaml at batch 256 peaked at 23 GB in the benchmark,
# and this partition has had the shortest queue. The slice partitions need
# --qos=mig; the full-GPU partition dgx-b200 needs --qos=dgx.
#SBATCH --partition=b200-mig90
#SBATCH --qos=mig
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
# Admission checks GPUs x this limit against the remaining monthly budget, so
# set it from the benchmark with scripts/slurm_estimate.py, not by habit.
#SBATCH --time=12:00:00
# SIGUSR1 to this script this many seconds before the limit; must exceed one
# last.pt interval (eval_every steps) plus one validation pass.
#SBATCH --signal=B:USR1@900
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

RUN_LABEL="text8 evaluator"
PY_MODULE="text8_pipeline.train_evaluator"
DEFAULT_CONFIG="configs/evaluator.yaml"
DEFAULT_PYTHON=".venv/bin/python"
SELF_SBATCH="slurm/train_evaluator.sbatch"
DEFAULT_MIN_FREE_GB=4

COMMON="${SLURM_SUBMIT_DIR:-$PWD}/../scripts/slurm_train_common.sh"
if [[ ! -f "${COMMON}" ]]; then
    echo "ERROR: ${COMMON} not found; submit this script from the text8/ directory" >&2
    exit 2
fi
# shellcheck source=../../scripts/slurm_train_common.sh
source "${COMMON}"
