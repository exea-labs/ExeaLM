#!/bin/bash
# One 3B's coding-agent fine-tune: bash experiments/agentic/train_one.sh <exealm|qwen> <sft data folder> <out folder>
# Starts from runs/ragpost_<model>_3b_final (library post-trained). Steps: one pass over the training file (its coding
# conversations already appear twice), counted from its size: about 4 characters a token, rows of 4,096 tokens, 16
# rows a step. STEPS, BATCH, ACCUM and GPUS override (the smoke job uses 3 steps on one GPU).
set -euo pipefail
M=$1 DATA=$2 OUT=$3
GPUS=${GPUS:-4} BATCH=${BATCH:-8} ACCUM=${ACCUM:-2}
TOK=$HOME/ExeaLM/data/exealm-pretrain/slice-30b-r2/tokenizer
if [ -z "${STEPS:-}" ]; then
  STEPS=$(python - "$DATA/train.jsonl.gz" "$BATCH" "$ACCUM" <<'EOF'
import gzip, json, math, sys
chars = sum(len(json.dumps(json.loads(l)["messages"], ensure_ascii=False)) for l in gzip.open(sys.argv[1], "rt"))
rows = chars / 4 / 4096
print(max(50, math.ceil(rows / (int(sys.argv[2]) * int(sys.argv[3])))))
EOF
)
fi
echo "training $M for $STEPS steps on $GPUS GPUs"
torchrun --standalone --nproc_per_node "$GPUS" -m exealm.train.sft --ckpt "$HOME/ExeaLM/runs/ragpost_${M}_3b_final" \
  --tokenizer "$TOK" --data "$DATA/train.jsonl.gz" --val "$DATA/val.jsonl.gz" --pack 1 --max_len 4096 --seq 512 \
  --batch "$BATCH" --accum "$ACCUM" --steps "$STEPS" --warmup $(( STEPS / 10 + 1 )) --lr 5e-5 --zero 1 --amp bf16 \
  --eval_every 50 --save_every 100 --out "$OUT"
