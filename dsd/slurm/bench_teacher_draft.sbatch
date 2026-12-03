#!/bin/bash
# Short GPU check of the teacher-draft code (dsd/teacher_draft.py), about 15 minutes:
#   1. step-0 equivalence and step-0 bounds on real MDLM weights (scripts/check_step0.py);
#   2. training throughput and peak memory of each arm relative to the MDLM control
#      (scripts/bench_teacher_draft.py), at length 128 and at length 1024.
#
# Submit from dsd/:
#   sbatch --export=ALL,WEIGHTS=/abs/path/model.safetensors,DATA_DIR=/abs/path/data/lm1b slurm/bench_teacher_draft.sbatch
# Writes results/teacher_draft/{step0,bench_*}.json (OUT_DIR overrides the directory).
#SBATCH --job-name=bench-teacher-draft
#SBATCH --partition=b200-mig90
#SBATCH --qos=mig
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f slurm/bench_teacher_draft.sbatch ]] || { echo "submit from dsd/" >&2; exit 2; }
PYTHON="${PYTHON:-../text8/.venv/bin/python}"
WEIGHTS="${WEIGHTS:-checkpoints/mdlm_lm1b_emoe_baseline/model.safetensors}"
DATA_DIR="${DATA_DIR:-data/lm1b}"
OUT_DIR="${OUT_DIR:-results/teacher_draft}"
echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)  weights=${WEIGHTS}"
nvidia-smi || true

"${PYTHON}" -u scripts/check_step0.py --weights "${WEIGHTS}" --data-dir "${DATA_DIR}" --device cuda \
    --blocks "${BLOCKS:-2048}" --batch-size 128 --bound-mc 2 --out "${OUT_DIR}/step0.json"
"${PYTHON}" -u scripts/bench_teacher_draft.py --layout bert --seq-len 128 --batch-size 512 \
    --out "${OUT_DIR}/bench_bert_128.json"
for B in ${OWT_BATCHES:-16 32 64}; do
    "${PYTHON}" -u scripts/bench_teacher_draft.py --layout gpt2 --seq-len 1024 --batch-size "${B}" \
        --out "${OUT_DIR}/bench_gpt2_1024_b${B}.json"
done
