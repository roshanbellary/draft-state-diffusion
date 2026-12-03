#!/usr/bin/env bash
# GPU grid for the block self-correction study (dsd/docs/block_selfcorr.md). Run from dsd/.
#
#   bash scripts/selfcorr_grid.sh [stage ...]      stages: check main ablate blocksize baselines (default: all)
#
# Environment: PY (python, default ../text8/.venv/bin/python), N (samples per config, default 256),
# BS (sequences per batch, default 16), OUT (default results/selfcorr), SEEDS (default "0"),
# STEPS ("1 2 4 8 16"), KS ("2 4 8 16"), GENPPL (default gpt2-large), DRY=1 prints commands only.
# Every config writes OUT/<tag>_seed<s>.json and is skipped if that file exists (re-runs resume).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-../text8/.venv/bin/python}
N=${N:-256}; BS=${BS:-16}; OUT=${OUT:-results/selfcorr}; SEEDS=${SEEDS:-0}
STEPS=${STEPS:-"1 2 4 8 16"}; KS=${KS:-"2 4 8 16"}; GENPPL=${GENPPL:-gpt2-large}
stages=${*:-"check main ablate blocksize baselines"}
mkdir -p "$OUT"

run() {  # run <tag> <args...>
    local tag=$1; shift
    for s in $SEEDS; do
        local out="$OUT/${tag}_seed${s}.json"
        [[ -f $out ]] && { echo "skip $out"; continue; }
        local cmd=("$PY" scripts/eval_selfcorr.py --num-samples "$N" --batch-size "$BS" --seed "$s"
                   --gen-ppl-model "$GENPPL" --out "$out" "$@")
        echo "${cmd[*]}"
        [[ ${DRY:-0} == 1 ]] || "${cmd[@]}"
    done
}

for stage in $stages; do case $stage in
check)  # parity with upstream code, and AR-mode perplexity of the two AR models on validation data
    [[ ${DRY:-0} == 1 ]] || "$PY" scripts/parity_blockgen.py --upstream-dir "${UPSTREAM_DIR:-.upstream}" --device cuda
    run check_multi16_ar --drafter blockgen-multi16 --method ar --num-samples 16 --data-blocks 256
    run check_blockgen_ar --drafter blockgen-ar --method ar --num-samples 16 --data-blocks 256 ;;
main)   # SNIS / IMH vs plain drafting on the multi-block model, block 16
    for T in $STEPS; do
        run multi16_block_T$T --drafter blockgen-multi16 --method block --steps "$T"
        run multi16_s2d2_T$T --drafter blockgen-multi16 --method s2d2 --steps "$T"
        for K in $KS; do for sel in snis imh; do
            run multi16_${sel}_K${K}_T$T --drafter blockgen-multi16 --method selfcorr --select "$sel" --K "$K" --steps "$T"
        done; done
    done ;;
ablate) # weights, selection rule, position rule, external AR target (K = 8, T = 4)
    a=(--drafter blockgen-multi16 --method selfcorr --K 8 --steps 4)
    run multi16_snis_naive_K8_T4 "${a[@]}" --weight naive
    run multi16_bestofK_K8_T4 "${a[@]}" --select argmax_ar
    run multi16_snis_pl_K8_T4 "${a[@]}" --position-rule plackett_luce
    run multi16_snis_extAR_K8_T4 "${a[@]}" --target blockgen-ar
    run bd3lm16_snis_extAR_K8_T4 --drafter bd3lm-16 --method selfcorr --K 8 --steps 4 --target blockgen-ar ;;
blocksize) # ESS / acceptance vs block size, one network trained on block sizes 1..16
    for L in 2 4 8 16; do
        run uw_block_L${L} --drafter blockgen-multi16-uw --method block --block-size "$L" --steps "$L"
        run uw_snis_K8_L${L} --drafter blockgen-multi16-uw --method selfcorr --K 8 --block-size "$L" --steps "$L"
        run uw_imh_K8_L${L} --drafter blockgen-multi16-uw --method selfcorr --select imh --K 8 --block-size "$L" --steps "$L"
    done ;;
baselines) # traditional AR and block diffusion (released checkpoints)
    run blockgen_ar --drafter blockgen-ar --method ar
    run multi16_ar --drafter blockgen-multi16 --method ar
    for T in $STEPS; do
        run single16_block_T$T --drafter blockgen-single16 --method block --steps "$T"
        run bd3lm16_block_T$T --drafter bd3lm-16 --method block --steps "$T"
    done
    for L in 4 8; do run bd3lm${L}_block_T$L --drafter "bd3lm-$L" --method block --block-size "$L" --steps "$L"; done ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac; done
