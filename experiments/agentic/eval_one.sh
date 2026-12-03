#!/bin/bash
# One checkpoint on the held-out coding tasks, four shards on four GPUs, then one file and report:
#     bash experiments/agentic/eval_one.sh <checkpoint folder> <tasks.jsonl> <out.jsonl>
set -euo pipefail
CK=$1 TASKS=$2 OUT=$3
PYBIN=$HOME/.conda/envs/exealm/bin
S=${S:-/scratch/$USER/job_${SLURM_JOB_ID:-local}}
for i in 0 1 2 3; do
  mkdir -p "$S/e$i"
  CUDA_VISIBLE_DEVICES=$i python experiments/agentic/coding_data.py eval --ckpt "$CK" --tasks "$TASKS" --shard "$i/4" \
    --python_bin "$PYBIN" --scratch "$S/e$i" --out "$OUT.shard$i" > "$OUT.shard$i.log" 2>&1 &
done
wait
tail -n 2 "$OUT".shard*.log
python experiments/agentic/coding_data.py merge --shards "$OUT".shard0 "$OUT".shard1 "$OUT".shard2 "$OUT".shard3 \
  --out "$OUT"
