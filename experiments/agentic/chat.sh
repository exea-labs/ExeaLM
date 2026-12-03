#!/bin/bash
# The demo chat fine-tune (experiments/agentic/chat_data.py says what each stage does). From ~/ExeaLM-tools on the
# Expanse login node:
#
#     bash experiments/agentic/chat.sh          # questions -> search -> rank -> answer + sft -> train -> compare
#
# The fine-tune starts from the demo's model (agentic2_exealm_3b, the coding agent) and mixes the coding rows back in
# (a quarter of the chat rows), so Heliod keeps working. The comparison: both models answer the same 200 held-out
# visitor questions with the demo's passages, and the teacher picks the better answer of each pair, in random order.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/expanse/lustre/projects/fli100/abhatia7
A=$P/agentic
C=$A/chat
N=$HOME/ExeaLM                                          # the nairr checkout: the library and the tokenizer
TEACHER=$P/hf/Qwen3-30B-A3B-Instruct-2507
RERANK=$P/models/bge-reranker-v2-m3
LIB="written=$N/data/library/v1/bm25+$N/data/library_v2/v2/bm25;human=$P/library_v2/bm25_pool_p100000"
START=$A/runs/agentic2_exealm_3b
OUT=$C/runs/chat1_exealm_3b
ENV='module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval "$(conda shell.bash hook)"; conda activate'
EXP='export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false'
D="python experiments/agentic/chat_data.py"
mkdir -p logs/expanse $C
gpu() {   # gpu <name> <time> <dependency or ""> <conda env> <gpus> <command>
  sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:$5 \
    --cpus-per-task=$((8 * $5)) --mem=$((80 * $5))G -t "$2" ${3:+-d "$3"} -J "exealm-$1" \
    -o "logs/expanse/%x-%j.out" --wrap "$ENV $4; $EXP; $6"
}
node() {  # node <name> <time> <dependency or ""> <command>: a whole node of 4 GPUs, the exealm environment
  sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu -N 1 --ntasks-per-node=1 --gpus=h100:4 \
    --cpus-per-task=32 -t "$2" ${3:+-d "$3"} -J "exealm-$1" -o "logs/expanse/%x-%j.out" --wrap "$ENV exealm; $EXP; $4"
}
j1=$(gpu chat-questions 01:00:00 "" vllm 2 "[ -f $C/questions.jsonl ] || $D questions --teacher $TEACHER --tp 2 --topics $N/data/library_v2/topics.jsonl \
  --code_topics $N/data/library_v2/code_entries.jsonl --tasks $N/data/library_v2/tasks.jsonl --out $C/questions.jsonl")
j2=$(gpu chat-search 01:00:00 "afterok:$j1" exealm 1 "[ -f $C/cands.jsonl.gz ] || $D search --questions $C/questions.jsonl --library '$LIB' \
  --tokenizer $N/data/exealm-pretrain/slice-30b-r2/tokenizer --out $C/cands.jsonl.gz")
j3=$(gpu chat-rank 01:00:00 "afterok:$j2" vllm 1 "[ -f $C/ranked.jsonl.gz ] || $D rank --cands $C/cands.jsonl.gz --reranker $RERANK \
  --out $C/ranked.jsonl.gz")
j4=$(gpu chat-answer 01:30:00 "afterok:$j3" vllm 2 "set -e; [ -f $C/answers.jsonl.gz ] || $D answer --ranked $C/ranked.jsonl.gz --teacher $TEACHER \
  --tp 2 --out $C/answers.jsonl.gz; [ -f $C/sft/heldout.jsonl ] || $D sft --answers $C/answers.jsonl.gz --coding $A/sft_v2/train.jsonl.gz --out $C/sft")
STEPS_PY='import gzip, json, math, sys
chars = sum(len(json.dumps(json.loads(l)["messages"], ensure_ascii=False)) for l in gzip.open(sys.argv[1], "rt"))
print(max(100, math.ceil(2 * chars / 4 / 2048 / 16)))'
j5=$(node chat-train 02:30:00 "afterok:$j4" "set -e; [ -f $OUT/model.pt ] && exit 0; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
  STEPS=\$(python -c '$STEPS_PY' $C/sft/train.jsonl.gz); echo training for \$STEPS steps; \
  torchrun --standalone --nproc_per_node 4 -m exealm.train.sft --ckpt $START --tokenizer auto \
    --data $C/sft/train.jsonl.gz --val $C/sft/val.jsonl.gz --pack 1 --max_len 2048 --seq 512 --batch 4 --accum 4 \
    --steps \$STEPS --warmup \$(( STEPS / 10 + 1 )) --lr 2e-5 --zero 1 --amp bf16 --eval_every 50 --save_every 100 \
    --out $OUT")
j6=$(gpu chat-gen-old 01:30:00 "afterok:$j4" exealm 1 "[ -f $C/gen_old.jsonl ] || $D generate --ckpt $START --heldout $C/sft/heldout.jsonl \
  --out $C/gen_old.jsonl")
j7=$(gpu chat-gen-new 01:30:00 "afterok:$j5" exealm 1 "[ -f $C/gen_new.jsonl ] || $D generate --ckpt $OUT --heldout $C/sft/heldout.jsonl \
  --out $C/gen_new.jsonl")
j8=$(gpu chat-judge 01:00:00 "afterok:$j6:$j7" vllm 2 "$D judge --teacher $TEACHER --tp 2 --old $C/gen_old.jsonl \
  --new $C/gen_new.jsonl --out $C/judge.jsonl")
echo "questions $j1, search $j2, rank $j3, answer+sft $j4, train $j5, old $j6, new $j7, judge $j8"
