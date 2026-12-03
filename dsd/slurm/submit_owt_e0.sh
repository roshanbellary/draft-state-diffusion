#!/usr/bin/env bash
# Submit experiment E0: published OpenWebText numbers of the released checkpoints under our
# evaluation (brainstorming/10-openwebtext-experiment-slate.md, docs/results_owt_round1.md).
#   bash slurm/submit_owt_e0.sh            # from dsd/
# Every job resumes from results/owt/samples, so re-running this after a time-out is safe.
# --max-hours caps the projected sampling time of each step budget (GPU-slice hours).
set -euo pipefail
[[ -f slurm/eval_owt.sbatch ]] || { echo "run from dsd/" >&2; exit 2; }
MDLM=checkpoints/mdlm_owt_official
PROSECO=checkpoints/proseco_owt_official
# CONFIGS="mdlm remdm" PRECISION=exact reruns those rows with a float64 nucleus (results named <config>-exact).
PRECISION="${PRECISION:-upstream}"
COMMON="--num-samples ${NUM_SAMPLES:-5000} --batch ${BATCH:-128} --fwd-batch ${BATCH:-128} --seed ${SEED:-1} --precision ${PRECISION}"
sub() { sbatch --parsable --job-name="$1" --time="$2" --export=ALL,STAGE="$3",ARGS="$4" slurm/eval_owt.sbatch | tail -1; }
if [[ "${SEED:-1}" == 1 && "${PRECISION}" == upstream && -z "${CONFIGS:-}" ]]; then
    sub owt-bound-mdlm    01:00:00 bound "--ckpt ${MDLM} --name mdlm --batch 64"
    sub owt-bound-proseco 01:00:00 bound "--ckpt ${PROSECO} --name proseco --batch 64"
    sub owt-data          01:00:00 data  "--num-samples 5000"
fi
for cfg in ${CONFIGS:-mdlm remdm proseco}; do
    ckpt=${MDLM}; [[ ${cfg} == proseco ]] && ckpt=${PROSECO}
    sub "owt-${cfg}-${PRECISION:0:2}-a" 12:00:00 sample "--config ${cfg} --ckpt ${ckpt} --T 32 64 128 256 512 --max-hours 0.5 0.8 1.5 3 5 ${COMMON}"
    sub "owt-${cfg}-${PRECISION:0:2}-b" 12:00:00 sample "--config ${cfg} --ckpt ${ckpt} --T 1024 --max-hours 10 ${COMMON}"
done
