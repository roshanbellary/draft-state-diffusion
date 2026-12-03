#!/usr/bin/env bash
# Submit the sample-quality evaluation of the fine-tuned arms (E1 control and the E2 draft arms)
# under the E0 protocol (scripts/eval_owt.py, docs/owt_arm_eval.md). From dsd/:
#   bash slurm/submit_owt_arms.sh                    # published-protocol nucleus, all four arms
#   PRECISION=exact bash slurm/submit_owt_arms.sh    # float64 nucleus; results named <arm>-exact
#   ABLATIONS="hide_others random_self" ARMS="teacher_visible teacher_hidden" bash slurm/submit_owt_arms.sh
#   DRY_RUN=1 bash slurm/submit_owt_arms.sh          # print the sbatch lines, submit nothing
# Environment: RUN (checkpoint prefix, default td_owt_r1), CKPT (final.pt), ARMS, PRECISION,
# SEED, NUM_SAMPLES, BATCH, ABLATIONS, ABLATION_T (default "32 128"), ABLATION_GROUPS (1).
# Every job resumes from results/owt/samples, so re-running this after a time-out is safe.
# --max-hours caps the projected sampling time of each step budget (GPU-slice hours).
set -euo pipefail
[[ -f slurm/eval_owt.sbatch ]] || { echo "run from dsd/" >&2; exit 2; }
RUN="${RUN:-td_owt_r1}"
ARMS="${ARMS:-mdlm_control teacher_visible teacher_hidden uniform_visible}"
PRECISION="${PRECISION:-upstream}"
SUFFIX=""; [[ "${PRECISION}" == upstream ]] || SUFFIX="-${PRECISION}"
COMMON="--num-samples ${NUM_SAMPLES:-5000} --batch ${BATCH:-128} --fwd-batch ${BATCH:-128} --seed ${SEED:-1} --precision ${PRECISION}"
sub() {
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "sbatch --job-name=$1 --time=$2 --export=ALL,STAGE=$3,ARGS=\"$4\" slurm/eval_owt.sbatch"
    else
        sbatch --parsable --job-name="$1" --time="$2" --export=ALL,STAGE="$3",ARGS="$4" slurm/eval_owt.sbatch | tail -1
    fi
}
for arm in ${ARMS}; do
    ckpt="checkpoints/${RUN}_${arm}/${CKPT:-final.pt}"
    if [[ ! -f "${ckpt}" && -z "${DRY_RUN:-}" ]]; then
        echo "skip ${arm}: ${ckpt} not found (training not finished?)" >&2
        continue
    fi
    name="td-${arm//_/-}${SUFFIX}"
    job="owt-${arm//_/-}-${PRECISION:0:2}"
    if [[ "${arm}" == mdlm_control ]]; then
        # the control is an MDLM: the released checkpoint's config and code path
        [[ -n "${ABLATIONS:-}" ]] && continue
        if [[ "${SEED:-1}" == 1 && "${PRECISION}" == upstream ]]; then
            sub "owt-bound-${arm//_/-}" 01:00:00 bound "--ckpt ${ckpt} --name td-${arm//_/-} --batch 64"
        fi
        args="--config mdlm --ckpt ${ckpt} --name ${name}"
        caps_a="0.5 0.8 1.5 3 5"; cap_b=10
    else
        args="--config draft --ckpt ${ckpt} --name ${name} --score-drafts"
        caps_a="0.6 1 1.8 3.5 6"; cap_b=12
    fi
    if [[ -n "${ABLATIONS:-}" ]]; then
        for ab in ${ABLATIONS}; do
            sub "${job}-${ab}" 12:00:00 sample "--config draft --ckpt ${ckpt} --name ${name}-${ab} --ablation ${ab} --ablation-groups ${ABLATION_GROUPS:-1} --T ${ABLATION_T:-32 128} ${COMMON}"
        done
        continue
    fi
    sub "${job}-a" 12:00:00 sample "${args} --T 32 64 128 256 512 --max-hours ${caps_a} ${COMMON}"
    sub "${job}-b" 12:00:00 sample "${args} --T 1024 --max-hours ${cap_b} ${COMMON}"
done
