#!/usr/bin/env bash
# Copy process vs MDLM, both fine-tuned from the released MDLM OpenWebText
# checkpoint (kuleshov-group/mdlm-owt), one arm per GPU (branch copy-draft-noise).
#
#   STEPS=5000 bash scripts/owt_copy_run.sh setup    # deps, checkpoint, OWT data
#   STEPS=5000 bash scripts/owt_copy_run.sh probe    # 20 steps of the heaviest arm: memory + speed
#   STEPS=5000 bash scripts/owt_copy_run.sh train    # all arms in parallel, waits
#   bash scripts/owt_copy_run.sh eval                # samples at T = 32..256, gen-PPL / MAUVE / entropy
#
# Run from dsd/. Arms: configs/owt_copy_{mdlm,g0,g0.25,g0.5,g1}.yaml.
set -u
STEPS=${STEPS:-5000}
read -r -a ARMS <<< "${ARMS:-mdlm g0 g0.25 g0.5 g1}"
NS=${NUM_SAMPLES:-1000}
TS=${TS:-"32 64 128 256"}
OUT=checkpoints/owt_copy
RES=results/owt_copy

case "${1:-}" in
setup)
  set -x
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq python3-pip >/dev/null 2>&1
  pip3 install -q --break-system-packages torch numpy pyyaml transformers pyarrow huggingface_hub \
      safetensors mauve-text faiss-cpu scikit-learn 2>&1 | tail -2
  python3 -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())"
  python3 -c "from huggingface_hub import hf_hub_download as d; print(d('kuleshov-group/mdlm-owt', 'model.safetensors', local_dir='checkpoints/mdlm_owt_official'))"
  python3 -m dsd.owt_data --out-dir data/owt --workers "$(nproc)"
  ls -la data/owt
  ;;
probe)
  mkdir -p "$OUT"
  # heaviest arm (copy, g > 0) and the control, side by side, 40 steps; watch nvidia-smi meanwhile
  for a in g1 mdlm; do sed -e 's/^log_every: .*/log_every: 10/' -e 's/^eval_every: .*/eval_every: 100000/' \
      -e 's/^final_eval_blocks: .*/final_eval_blocks: 64/' -e 's/^save_every: .*/save_every: 0/' \
      "configs/owt_copy_$a.yaml" > "configs/probe_$a.yaml"; done
  CUDA_VISIBLE_DEVICES=0 python3 -m dsd.train_teacher_draft --config configs/probe_g1.yaml --max-steps 40 \
      --out-dir "$OUT/probe_copy" > "$OUT/probe_copy.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python3 -m dsd.train_teacher_draft --config configs/probe_mdlm.yaml --max-steps 40 \
      --out-dir "$OUT/probe_mdlm" > "$OUT/probe_mdlm.log" 2>&1 &
  for _ in $(seq 1 60); do sleep 10; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | head -2
    grep -qE "step +40 |Error" "$OUT/probe_copy.log" && grep -qE "step +40 |Error" "$OUT/probe_mdlm.log" && break; done
  wait
  grep -hE "params|^step|Error|out of memory" "$OUT/probe_copy.log" "$OUT/probe_mdlm.log" | tail -10
  ;;
train)
  mkdir -p "$OUT"
  i=0
  for a in "${ARMS[@]}"; do
    mkdir -p "$OUT/$a"
    CUDA_VISIBLE_DEVICES=$i nohup python3 -m dsd.train_teacher_draft --config "configs/owt_copy_$a.yaml" \
        --max-steps "$STEPS" > "$OUT/$a/train.log" 2>&1 &
    echo "$a -> GPU $i pid $!"
    i=$((i + 1))
  done
  wait
  echo "TRAIN DONE $(date -u)"
  ;;
eval)
  mkdir -p "$RES"
  # reference features for MAUVE and the data row, once
  CUDA_VISIBLE_DEVICES=0 python3 scripts/eval_owt.py data --num-samples "$NS" --out-dir "$RES" \
      --data-dir data/owt > "$RES/data.log" 2>&1
  i=0
  for a in "${ARMS[@]}"; do
    cfg=draft; [ "$a" = mdlm ] && cfg=mdlm
    CUDA_VISIBLE_DEVICES=$i nohup python3 scripts/eval_owt.py sample --ckpt "$OUT/$a/final.pt" --config $cfg \
        --name "$a" --T $TS --num-samples "$NS" --out-dir "$RES" --data-dir data/owt > "$RES/$a.log" 2>&1 &
    i=$((i + 1))
  done
  wait
  echo "EVAL DONE $(date -u)"
  ;;
*) echo "usage: $0 setup|probe|train|eval"; exit 2 ;;
esac
