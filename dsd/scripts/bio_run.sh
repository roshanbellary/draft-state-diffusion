#!/usr/bin/env bash
# DNA / codon experiments for draft-state diffusion (branch bio-modalities). Run from dsd/.
#
#   bash scripts/bio_run.sh setup                    # deps + data/dna + data/codon
#   MOD=dna   GPU=0 bash scripts/bio_run.sh pilot    # throughput of every stage, short runs in checkpoints/pilot_*
#   MOD=dna   GPU=0 bash scripts/bio_run.sh mdlm     # stage 1: MDLM from scratch (validation every eval_every)
#   MOD=dna   GPU=1 bash scripts/bio_run.sh judge    # AR judge on the train split
#   MOD=dna   GPUS="0 1 2" bash scripts/bio_run.sh finetune   # stage 2: three arms, one GPU each
#   MOD=dna   GPUS="0 1 2" bash scripts/bio_run.sh eval       # stage 3: samples at T x eta x seeds
#
# Env: MOD (dna | codon), GPU / GPUS, MDLM_STEPS, FT_STEPS (override max_steps; the same for all arms),
# JUDGE_STEPS, NUM_SAMPLES (512), TS ("16 32 64 128 256"), ETAS ("0 0.05 0.1 0.2"), SEEDS ("0 1 2").
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
MOD=${MOD:-dna}
ARMS=(mdlm_control teacher_visible_rho050 teacher_hidden_rho050)
LOG=logs/bio; mkdir -p "$LOG"

stage=${1:?usage: bio_run.sh setup|pilot|mdlm|judge|finetune|eval}
case $stage in
setup)
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq >/dev/null 2>&1 || true; apt-get install -y -qq python3-pip >/dev/null 2>&1 || true
  $PY -m pip install -q --break-system-packages torch numpy pyyaml pytest -r ../text8/requirements.txt \
      -r requirements-lm1b.txt 2>&1 | tail -1
  $PY -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())"
  $PY -m dsd.codon_data --out-dir data/codon 2>&1 | tail -3
  $PY -m dsd.dna_data --out-dir data/dna 2>&1 | tail -3
  $PY -m pytest -q tests/test_bio.py 2>&1 | tail -1
  ;;
pilot)
  export CUDA_VISIBLE_DEVICES=${GPU:-0}
  P=checkpoints/pilot_$MOD; rm -rf "$P"; mkdir -p "$P"
  sed -e "s#^out_dir: .*#out_dir: $P/mdlm#" -e "s/^eval_every: .*/eval_every: 200/" -e "s/^save_every: .*/save_every: 200/" \
      -e "s/^log_every: .*/log_every: 50/" -e "s/^final_eval_blocks: .*/final_eval_blocks: 256/" configs/mdlm_$MOD.yaml > "$P/mdlm.yaml"
  $PY -m dsd.train_mdlm --config "$P/mdlm.yaml" --max-steps 400 2>&1 | tee "$P/mdlm.log" | grep -E "params|^step|selected|Error"
  for a in "${ARMS[@]}"; do
    sed -e "s#^out_dir: .*#out_dir: $P/$a#" -e "s#path: checkpoints/mdlm_$MOD/best.pt#path: $P/mdlm/best.pt#" \
        -e "s/^eval_every: .*/eval_every: 100/" -e "s/^save_every: .*/save_every: 100/" -e "s/^log_every: .*/log_every: 50/" \
        -e "s/^final_eval_blocks: .*/final_eval_blocks: 256/" configs/td_${MOD}_$a.yaml > "$P/$a.yaml"
    $PY -m dsd.train_teacher_draft --config "$P/$a.yaml" --max-steps 200 2>&1 | tee "$P/$a.log" | grep -E "^step +(100|200) |selected|Error"
  done
  $PY -m dsd.bio_judge --modality $MOD --out-dir "$P/judge" --steps 300 --eval-every 100 --warmup 50 2>&1 | grep -E "judge|Error"
  for a in teacher_visible_rho050 mdlm_control; do
    $PY scripts/eval_bio.py --modality $MOD --ckpt "$P/$a/final.pt" --judge "$P/judge/best.pt" --out "$P/eval_$a.json" \
        --T 256 --etas 0.1 --seeds 0 --num-samples 128 --ref-rows 512 2>&1 | grep -E "T=|Error"
  done
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  ;;
mdlm)
  export CUDA_VISIBLE_DEVICES=${GPU:-0}
  $PY -m dsd.train_mdlm --config configs/mdlm_$MOD.yaml --resume ${MDLM_STEPS:+--max-steps $MDLM_STEPS} 2>&1 | tee -a "$LOG/mdlm_$MOD.log"
  ;;
judge)
  export CUDA_VISIBLE_DEVICES=${GPU:-0}
  $PY -m dsd.bio_judge --modality $MOD --out-dir checkpoints/judge_$MOD --steps ${JUDGE_STEPS:-20000} 2>&1 | tee -a "$LOG/judge_$MOD.log"
  ;;
finetune)
  read -r -a G <<< "${GPUS:-0 0 0}"
  for i in 0 1 2; do
    a=${ARMS[$i]}
    CUDA_VISIBLE_DEVICES=${G[$i]} $PY -m dsd.train_teacher_draft --config configs/td_${MOD}_$a.yaml --resume \
        ${FT_STEPS:+--max-steps $FT_STEPS} > "$LOG/td_${MOD}_$a.log" 2>&1 &
  done
  for p in $(jobs -p); do wait "$p" || { echo "a finetune job failed" >&2; exit 1; }; done
  ;;
eval)
  read -r -a G <<< "${GPUS:-0 0 0}"
  # train-overlap set: DNA 500k of ~2.2M train windows (~4 GB of 32-mer codes); codons: every train gene
  [ "$MOD" = dna ] && TR=${TRAIN_ROWS:-500000} || TR=${TRAIN_ROWS:-0}
  common=(--modality $MOD --judge checkpoints/judge_$MOD/best.pt --num-samples ${NUM_SAMPLES:-512} --train-rows $TR
          --T ${TS:-16 32 64 128 256} --etas ${ETAS:-0 0.05 0.1 0.2} --seeds ${SEEDS:-0 1 2})
  i=0
  for a in "${ARMS[@]}"; do
    CUDA_VISIBLE_DEVICES=${G[$((i % ${#G[@]}))]} $PY scripts/eval_bio.py --ckpt checkpoints/td_${MOD}_$a/final.pt \
        --out results/bio/$MOD/$a.json "${common[@]}" > "$LOG/eval_${MOD}_$a.log" 2>&1 &
    i=$((i + 1))
  done
  CUDA_VISIBLE_DEVICES=${G[$((i % ${#G[@]}))]} $PY scripts/eval_bio.py --ckpt checkpoints/mdlm_$MOD/best.pt \
      --out results/bio/$MOD/mdlm_stage1.json "${common[@]}" > "$LOG/eval_${MOD}_mdlm_stage1.log" 2>&1 &
  for p in $(jobs -p); do wait "$p" || { echo "an eval job failed" >&2; exit 1; }; done
  ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
