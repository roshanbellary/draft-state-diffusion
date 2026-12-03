#!/bin/bash
# Pipeline smoke test of the teacher-draft arms on real MDLM weights (scripts/td_lm1b_pilot.py):
# a few thousand fine-tuning steps per arm from an LM1B MDLM checkpoint on packed LM1B,
# with step-0 and final bounds, correction diagnostics and sampler statistics.
# NOT an experiment: one seed, short, wandb off.
#
# Submit from dsd/:
#   sbatch --export=ALL,WEIGHTS=/abs/model.safetensors,DATA_DIR=/abs/data/lm1b slurm/td_lm1b_pilot.sbatch
# STEPS, BATCH, LR, ARMS override the defaults. Writes results/teacher_draft/pilot.json.
#SBATCH --job-name=td-lm1b-pilot
#SBATCH --partition=b200-mig90
#SBATCH --qos=mig
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f slurm/td_lm1b_pilot.sbatch ]] || { echo "submit from dsd/" >&2; exit 2; }
PYTHON="${PYTHON:-../text8/.venv/bin/python}"
WEIGHTS="${WEIGHTS:-checkpoints/mdlm_lm1b_emoe_baseline/model.safetensors}"
DATA_DIR="${DATA_DIR:-data/lm1b}"
echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)  weights=${WEIGHTS}"
nvidia-smi || true
export WANDB_MODE=disabled
# shellcheck disable=SC2086
"${PYTHON}" -u scripts/td_lm1b_pilot.py --weights "${WEIGHTS}" --data-dir "${DATA_DIR}" \
    --work-dir "${WORK_DIR:-checkpoints/td_lm1b_pilot}" --out "${OUT:-results/teacher_draft/pilot.json}" \
    --steps "${STEPS:-2000}" --batch-size "${BATCH:-128}" --lr "${LR:-1e-4}" ${ARMS:+--arms ${ARMS}} ${EXTRA:-}
