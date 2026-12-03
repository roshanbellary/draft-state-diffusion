#!/bin/bash
# Train the MDLM text8 baseline / teacher (one GPU, restartable).
#
# Submit from dsd/ (see slurm/README.md):
#   sbatch [--account=<account>] slurm/train_mdlm.sbatch
# The same command starts a run and continues it from <out_dir>/last.pt.
#
# Defaults below are overridden from the command line, e.g.
#   sbatch --partition=dgx-b200 --qos=dgx --time=2-00:00:00 slurm/train_mdlm.sbatch
# Run parameters are environment variables (SEED, OUT_DIR, CONFIG, MAX_STEPS,
# CHAIN, ...), documented in ../scripts/slurm_train_common.sh.
#
# CPUs and memory are deliberately not requested: the site sets them per GPU
# and asking for more raises the charge.
#
#SBATCH --job-name=mdlm-text8
# 90 GB slice by default (shortest queue; one GPU per job, 2-day maximum). The
# slice partitions need --qos=mig; the full-GPU partition dgx-b200 (7-day
# maximum) needs --qos=dgx. MDLM memory at batch 512 has not been measured.
#SBATCH --partition=b200-mig90
#SBATCH --qos=mig
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
# PLACEHOLDER until MDLM throughput is measured. Admission checks GPUs x this
# limit against the remaining monthly budget; set it with
# scripts/slurm_estimate.py and run the rest as further segments.
#SBATCH --time=1-00:00:00
# SIGUSR1 to this script this many seconds before the limit; must exceed one
# last.pt interval (save_every steps) plus one validation pass.
#SBATCH --signal=B:USR1@1200
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

RUN_LABEL="MDLM text8"
PY_MODULE="dsd.train_mdlm"
DEFAULT_CONFIG="configs/mdlm_text8.yaml"
DEFAULT_PYTHON="../text8/.venv/bin/python"
SELF_SBATCH="slurm/train_mdlm.sbatch"
# best.pt 0.75 GB + last.pt 1.5 GB + one 1.5 GB temporary while last.pt is rewritten
DEFAULT_MIN_FREE_GB=6

COMMON="${SLURM_SUBMIT_DIR:-$PWD}/../scripts/slurm_train_common.sh"
if [[ ! -f "${COMMON}" ]]; then
    echo "ERROR: ${COMMON} not found; submit this script from the dsd/ directory" >&2
    exit 2
fi
# shellcheck source=../../scripts/slurm_train_common.sh
source "${COMMON}"
