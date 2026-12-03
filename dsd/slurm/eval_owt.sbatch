#!/bin/bash
# OpenWebText (length 1024) evaluation of a released checkpoint under the published
# protocol (scripts/eval_owt.py, docs/results_owt_round1.md).
#
# Submit from dsd/. STAGE is bound, data or sample; the rest is passed through ARGS:
#   sbatch --export=ALL,STAGE=bound,ARGS="--ckpt checkpoints/mdlm_owt_official --name mdlm" slurm/eval_owt.sbatch
#   sbatch --export=ALL,STAGE=data slurm/eval_owt.sbatch
#   sbatch --export=ALL,STAGE=sample,ARGS="--config mdlm --ckpt checkpoints/mdlm_owt_official --T 128 256 512 1024" slurm/eval_owt.sbatch
#   sbatch --export=ALL,STAGE=sample,ARGS="--config remdm --ckpt checkpoints/mdlm_owt_official --T 128 256 512 1024" slurm/eval_owt.sbatch
#   sbatch --export=ALL,STAGE=sample,ARGS="--config proseco --ckpt checkpoints/proseco_owt_official --T 128 256 512 1024" slurm/eval_owt.sbatch
# Fine-tuned arms (docs/owt_arm_eval.md; slurm/submit_owt_arms.sh submits all of them):
#   sbatch --export=ALL,STAGE=sample,ARGS="--config draft --ckpt checkpoints/td_owt_r1_teacher_visible/final.pt --name td-teacher-visible --T 32 64 128 --score-drafts" slurm/eval_owt.sbatch
# Sampling resumes from results/owt/samples/, so a job that hits the time limit can be resubmitted.
# Results are logged to Weights & Biases (project draft-state-diffusion) unless WANDB_MODE=disabled.
#SBATCH --job-name=eval-owt
#SBATCH --partition=b200-mig90
#SBATCH --qos=mig
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f slurm/eval_owt.sbatch ]] || { echo "submit from dsd/" >&2; exit 2; }
PYTHON="${PYTHON:-../text8/.venv/bin/python}"
STAGE="${STAGE:?set STAGE=bound, data or sample}"
echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)  stage=${STAGE}  args=${ARGS:-}"
nvidia-smi || true
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"  # gpt2-large 404s on the Xet backend here
export DISABLE_TQDM=1 TQDM_DISABLE=1 TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT="${WANDB_PROJECT-draft-state-diffusion}"
export WANDB_ENTITY="${WANDB_ENTITY-pedbb-university-of-pennsylvania}"
"${PYTHON}" -c "import os, sys; sys.path.insert(0, '.'); from dsd import tracking; print('wandb: enabled=%s logged_in=%s project=%s' % (tracking.enabled(), tracking.logged_in(), os.environ.get('WANDB_PROJECT')))" || true
# shellcheck disable=SC2086
"${PYTHON}" -u scripts/eval_owt.py "${STAGE}" ${ARGS:-}
