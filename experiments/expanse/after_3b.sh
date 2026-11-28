#!/bin/bash
# Everything that scores the finished 3B pair (results/expanse/README.md, section 23), queued behind the two training
# jobs so the results are in on the morning after they finish. From the repo root on the login node:
#
#     bash experiments/expanse/after_3b.sh <ExeaLM 3B training job id> <Qwen3.5-style 3B training job id>
#
# Each job starts only when the training it needs has finished, and checks for the final model.pt first:
#   eval.sb on the pair (TAG=_3b): every held-out set, long documents streamed, the benchmarks
#       -> results/expanse/text_3b.json, stream8_3b.json, bench_exealm_3b_4.1x_s0.json, bench_qwen_3b_4.1x_s0.json
#   longctx_tasks.py on 8 and 16 windows (section 26: recall, pass keys and the other tasks as exact match)
#       -> results/expanse/longctx_3b.json/.npz, longctx16_3b.json/.npz
#   indep_build.py on the questions people wrote, without a library and with the general search (sections 30, 33)
#       -> $E/indep_3b.jsonl, $E/indep_general_3b.jsonl
#   library v2 post-training from each final model, with section 28's 3B recipe (4 GPUs, --zero 1, lr 1e-4,
#   3,000 steps, streams for both): ragpost_exealm_3b_final, ragpost_qwen_3b_final
#   then the library's held-out questions and the people's questions through the library
#       -> results/expanse/library_rag_3b_final.jsonl, $E/{indep_texts,indep_qasper_paper,indep_qasper_lib2xp,
#          indep_general}_3b_final.jsonl
# About 50 GPU-hours in all, 40 of them the two post-training runs. DRY=1 prints the commands instead.
set -euo pipefail
JE=${1:?the ExeaLM 3B training job id}
JQ=${2:?the Qwen3.5-style 3B training job id}
source experiments/expanse/env.sh
export SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-fli100}
DRY=${DRY:-0}
E=/expanse/lustre/projects/fli100/abhatia7/external
TOK=data/exealm-pretrain/slice-30b-r2/tokenizer
A=runs/exealm_3b_4.1x_s0
Q=runs/qwen_3b_4.1x_s0
PA=runs/ragpost_exealm_3b_final
PQ=runs/ragpost_qwen_3b_final
ENV="source experiments/expanse/env.sh; export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1"
need() { echo "for r in $*; do test -f \$r/model.pt || { echo \"\$r has no model.pt\"; exit 1; }; done"; }
run() { if [ "$DRY" = 1 ]; then printf '%q ' "$@" >&2; echo >&2; echo DRY; else "$@"; fi; }
one() {   # one <name> <time> <dependency> <command>: one GPU of the shared partition
  run sbatch --parsable -A "$SBATCH_ACCOUNT" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
    --cpus-per-task=8 --mem=120G -t "$2" -d "$3" -J "exealm-$1" -o "logs/expanse/%x-%j.out" --wrap "$ENV; $4"
}
post() {  # post <run> <args> <dependency>: library v2 post-training on one node of 4 GPUs, through train.sb
  local COMMON="--zero 1 --data data/mix_library_rag_v2.json --val data/mix_pretrain_val.json --seq 512 --stream 4 \
--stream_from 0 --stream_mix 0.5 --batch 4 --accum 8 --steps 3000 --warmup 300 --lr 1e-4 --seed 0 --eval_every 500 \
--eval_batches 8"
  RUN=$1 ARGS="$2 $COMMON" SAVE_MIN=30 SBATCH_JOB_NAME=exealm-$1 SBATCH_TIMELIMIT=08:00:00 \
    SBATCH_PARTITION=nairr-gpu SBATCH_GPUS=h100:4 run sbatch --parsable -N 1 --ntasks-per-node=1 -d "$3" \
    experiments/expanse/train.sb
}
BOTH=afterok:$JE:$JQ
j1=$(run sbatch --parsable -N 1 --mem=96G -d "$BOTH" --export=ALL,PICK='*_3b_4.1x_s0',TAG=_3b,BENCH=1 \
  experiments/expanse/eval.sb)
j2=$(one longctx-3b 08:00:00 "$BOTH" "$(need $A $Q); \
  python experiments/longctx_tasks.py $A $Q --mix data/mix_pretrain_val.json --tokenizer $TOK --windows 8 --docs 64 \
    --passkey 64 --batch 8 --out results/expanse/longctx_3b.json --save_targets results/expanse/longctx_3b.npz && \
  python experiments/longctx_tasks.py $A $Q --mix data/mix_pretrain_val.json --tokenizer $TOK --windows 16 --docs 48 \
    --passkey 32 --batch 8 --out results/expanse/longctx16_3b.json --save_targets results/expanse/longctx16_3b.npz")
j3=$(one indep-3b 04:00:00 "$BOTH" "$(need $A $Q); \
  python experiments/external/indep_build.py --library x --texts $E/indep_texts.jsonl --ckpts $A $Q \
    --out $E/indep_3b.jsonl && \
  python experiments/external/indep_build.py --library x --texts $E/indep_general.jsonl --ckpts $A $Q \
    --out $E/indep_general_3b.jsonl")
j4=$(post ragpost_exealm_3b_final "--search 0 --init $PWD/$A/model.pt" "afterok:$JE")
j5=$(post ragpost_qwen_3b_final "--model llama --init $PWD/$Q/model.pt" "afterok:$JQ")
j6=$(one ragscore-3b-final 08:00:00 "afterok:$j4:$j5" "$(need $PA $PQ); \
  python experiments/library/score.py --library data/library_v2/v2 $PA $PQ --conditions none,pasted,bm25 \
    --limit 4000 --batch 16 --out results/expanse/library_rag_3b_final.jsonl && \
  for t in indep_texts indep_qasper_paper indep_qasper_lib2xp indep_general; do \
    python experiments/external/indep_build.py --library x --texts $E/\$t.jsonl --ckpts $PA $PQ \
      --out $E/\${t}_3b_final.jsonl || exit 1; done")
echo "eval.sb: $j1   long-context tasks: $j2   people's questions: $j3"
echo "library post-training: ragpost_exealm_3b_final $j4, ragpost_qwen_3b_final $j5   their scoring: $j6"
