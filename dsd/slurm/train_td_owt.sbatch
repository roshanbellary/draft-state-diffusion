#!/bin/bash
# Fine-tune one teacher-draft arm (or the MDLM control) on OpenWebText from the
# official MDLM checkpoint. One arm per job, one 90 GB B200 slice, restartable.
#
# Submit from dsd/:
#   sbatch --time=12:00:00 --job-name=td-mdlm-control    --export=ALL,CONFIG=configs/td_owt_mdlm_control.yaml    slurm/train_td_owt.sbatch
#   sbatch --time=24:00:00 --job-name=td-teacher-visible --export=ALL,CONFIG=configs/td_owt_teacher_visible.yaml slurm/train_td_owt.sbatch
#   sbatch --time=24:00:00 --job-name=td-teacher-hidden  --export=ALL,CONFIG=configs/td_owt_teacher_hidden.yaml  slurm/train_td_owt.sbatch
#   sbatch --time=12:00:00 --job-name=td-uniform-visible --export=ALL,CONFIG=configs/td_owt_uniform_visible.yaml slurm/train_td_owt.sbatch
# The same arm may also be queued on the full-GPU partition (billed 1.0 PC/hour
# against 0.5 for a slice) by adding  --partition=dgx-b200 --qos=dgx : the copy
# that starts first trains, the other exits at once (RUN_LOCK below).
# The same command continues a run from <out_dir>/last.pt. With CHAIN=1 (the
# default here) a segment that hits the time limit resubmits itself until
# max_steps, up to MAX_SEGMENTS segments. NOTE: a chained segment is submitted
# with this file's defaults, so pass --time on the command line only to shorten
# the first segment. Other environment variables: ../../scripts/slurm_train_common.sh.
#
# Measured on one slice at micro-batch 64, length 1024 (scripts/bench_teacher_draft.py):
# MDLM control 2.72 micro-steps/s, teacher arms 2.15x slower, peak 64 GB for a teacher arm.
#
#SBATCH --job-name=td-owt
#SBATCH --partition=b200-mig90
#SBATCH --qos=mig
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
# SIGUSR1 this long before the limit: more than one last.pt interval of the
# slowest arm (500 optimizer steps, about 26 minutes) plus one monitor evaluation.
#SBATCH --signal=B:USR1@2400
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

RUN_LABEL="teacher-draft OpenWebText"
PY_MODULE="dsd.train_teacher_draft"
DEFAULT_CONFIG="configs/td_owt_mdlm_control.yaml"
DEFAULT_PYTHON="../text8/.venv/bin/python"
SELF_SBATCH="slurm/train_td_owt.sbatch"
# last.pt about 2.7 GB (model, EMA, optimizer) + final.pt (+ one temporary copy while rewriting)
DEFAULT_MIN_FREE_GB=12
CHAIN="${CHAIN:-1}"
# Hold <out_dir>/RUN_LOCK while training, so one arm can be queued on both B200
# partitions and only the first copy to start trains (../../scripts/slurm_run_lock.sh).
RUN_LOCK="${RUN_LOCK:-1}"
# wandb: every arm of one round in one group (dsd/dsd/tracking.py reads the standard variables)
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-E1E2-r1}"

COMMON="${SLURM_SUBMIT_DIR:-$PWD}/../scripts/slurm_train_common.sh"
if [[ ! -f "${COMMON}" ]]; then
    echo "ERROR: ${COMMON} not found; submit this script from the dsd/ directory" >&2
    exit 2
fi
# shellcheck source=../../scripts/slurm_train_common.sh
source "${COMMON}"
