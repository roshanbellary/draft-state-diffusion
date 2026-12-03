#!/usr/bin/env bash
# Quality-diversity curves for block self-correction (dsd/docs/block_selfcorr.md).
# "beta" = 1 / target temperature: --target-temperature tau makes the selfcorr target the AR mode
# sampled at temperature tau (per-token renormalized), the same distribution `--method ar
# --temperature tau` samples. beta = infinity is best-of-K by AR likelihood (--select argmax_ar).
#
#   SHARD=0 bash scripts/selfcorr_beta.sh      # GPU 0's half; SHARD=1 the other; SHARD=all everything
#
# Env as selfcorr_grid.sh: PY, N (256), BS (16), OUT (results/selfcorr), SEEDS ("0"), GENPPL, DRY.
# beta = 1 configs already exist in the main grid under their usual tags and are not repeated.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}; N=${N:-256}; BS=${BS:-16}; OUT=${OUT:-results/selfcorr}; SEEDS=${SEEDS:-0}
GENPPL=${GENPPL:-gpt2-large}; SHARD=${SHARD:-all}
TAUS=${TAUS:-"0.8 0.667 0.5 0.333 0.2"}          # beta = 1.25 1.5 2 3 5
mkdir -p "$OUT"
run() {  # run <shard 0|1> <tag> <args...>   (shards balanced by measured cost, ~75 GPU-min each)
    local sh=$1 tag=$2; shift 2
    [[ $SHARD == all || $SHARD == "$sh" ]] || return 0
    for s in $SEEDS; do
        local out="$OUT/${tag}_seed${s}.json"
        [[ -f $out ]] && { echo "skip $out"; continue; }
        local cmd=("$PY" scripts/eval_selfcorr.py --num-samples "$N" --batch-size "$BS" --seed "$s"
                   --gen-ppl-model "$GENPPL" --out "$out" "$@")
        echo "${cmd[*]}"
        [[ ${DRY:-0} == 1 ]] || "${cmd[@]}"
    done
}
A=(--drafter blockgen-multi16 --method selfcorr --select snis --K 16 --steps 16)
B=(--drafter blockgen-multi16 --method selfcorr --select snis --K 8 --steps 4)
C=(--drafter blockgen-multi16-uw --method selfcorr --select snis --K 8 --block-size 2 --steps 2)
for tau in $TAUS; do
    run 0 beta_A_snis_K16_T16_tau$tau "${A[@]}" --target-temperature "$tau"
    run 1 beta_B_snis_K8_T4_tau$tau "${B[@]}" --target-temperature "$tau"
    run 1 beta_C_uw_snis_K8_L2_tau$tau "${C[@]}" --target-temperature "$tau"
    run 0 beta_ar_multi16_tau$tau --drafter blockgen-multi16 --method ar --temperature "$tau"
    run 1 beta_ar_uw_tau$tau --drafter blockgen-multi16-uw --method ar --temperature "$tau"
    run 1 beta_ar_blockgen_tau$tau --drafter blockgen-ar --method ar --temperature "$tau"
    run 0 beta_block_multi16_T16_tau$tau --drafter blockgen-multi16 --method block --steps 16 --temperature "$tau"
    run 1 beta_block_multi16_T4_tau$tau --drafter blockgen-multi16 --method block --steps 4 --temperature "$tau"
done
# beta = infinity (best-of-K by AR likelihood) for A and C (B exists: multi16_bestofK_K8_T4)
run 0 beta_A_bestofK_K16_T16 --drafter blockgen-multi16 --method selfcorr --select argmax_ar --K 16 --steps 16
run 1 beta_C_uw_bestofK_K8_L2 --drafter blockgen-multi16-uw --method selfcorr --select argmax_ar --K 8 --block-size 2 --steps 2
# tau = 1 reference for the uw AR mode (not in the main grid)
run 1 beta_ar_uw_tau1 --drafter blockgen-multi16-uw --method ar
