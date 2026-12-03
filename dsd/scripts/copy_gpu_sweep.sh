#!/usr/bin/env bash
# Copy-process sweep vs MDLM on text8, one arm per GPU (branch copy-draft-noise).
#
#   bash scripts/copy_gpu_sweep.sh [MAX_STEPS]        # from dsd/, after text8/data is prepared
#
# Arms: MDLM control and the copy process at re-noise rates g in GS. All arms
# share model size, data, batch, steps, lr schedule, EMA and the final eval
# subset. Logs and reports land in checkpoints/copy_sweep/<arm>/.
set -u
STEPS=${1:-10000}
GS=(0 0.25 0.5 1 2 4)
OUT=checkpoints/copy_sweep
mkdir -p "$OUT" configs/sweep
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NGPU" -ge 1 ] || { echo "no GPU"; exit 1; }


shared_tail() {  # $1 out_dir
cat <<EOF
dataset: text8
data_dir: ../text8/data
out_dir: $1
seed: 0
device: auto
amp: true
batch_size: 128
max_steps: $STEPS
lr: 5.0e-4
warmup_steps: 500
ema_decay: 0.999
log_every: 100
eval_every: 1000
val_blocks: 256
eval_batch_size: 256
final_eval_blocks: 4000
select_best: false
EOF
}

BACKBONE="    hidden_size: 384
    cond_dim: 128
    n_blocks: 6
    n_heads: 6
    dropout: 0.0"

{ echo "# GPU sweep: MDLM control"; echo "model:"; echo "  seq_len: 256"; echo "  backbone:"; echo "$BACKBONE"; shared_tail "$OUT/mdlm"; } > configs/sweep/mdlm.yaml
for g in "${GS[@]}"; do
  { echo "# GPU sweep: copy process g=$g"; echo "model:"; echo "  num_classes: 27"; echo "  process: copy"
    echo "  renoise_rate: $g"; echo "  seq_len: 256"; echo "  pad_id: null"; echo "  backbone:"; echo "    vocab_size: 55"; echo "    out_dim: 27"
    echo "$BACKBONE"; shared_tail "$OUT/copy_g$g"; } > "configs/sweep/copy_g$g.yaml"
done

i=0
launch() {  # $1 name, $2 module, $3 config
  mkdir -p "$OUT/$1"
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) nohup python3 -m "$2" --config "$3" > "$OUT/$1/train.log" 2>&1 &
  echo "$1 -> GPU $((i % NGPU)) pid $!"
  i=$((i + 1))
}
launch mdlm dsd.train_mdlm configs/sweep/mdlm.yaml
for g in "${GS[@]}"; do launch "copy_g$g" dsd.train_draft_state "configs/sweep/copy_g$g.yaml"; done
wait
echo "ALL DONE"
for f in "$OUT"/*/report.json; do echo "== $f"; python3 -c "import json,sys; r=json.load(open('$f')); print({k: r[k] for k in r if 'nelbo' in k or k in ('step','params')})"; done
