#!/bin/bash
# Everything that scores the finished 3B pair (results/expanse/README.md, section 23), queued behind the two training
# jobs so the results are in on the morning after they finish. From the repo root on the login node:
#
#     bash experiments/expanse/after_3b.sh <ExeaLM 3B training job id> <Qwen3.5-style 3B training job id>
#
# Expanse's submit check counts the time limit of every running and queued job against the project's balance, and
# each 3B job holds its full 48 hours until it ends: on 28 November a 12-hour, one-GPU job was refused. So this queued
# two launchers of a few minutes each, meant to submit the real jobs once the training they need had ended. They
# cannot: sbatch on an Expanse compute node fails to find the Slurm controller ("DNS SRV lookup failed"; launchers
# 56116060-1 failed in seconds on 30 November, 5:55 a.m., and nothing was submitted for six hours). Run the two
# modes from the login node once training has ended, ExeaLM's first:
#   after the ExeaLM job:   after_3b.sh exealm   library v2 post-training from ExeaLM's final model
#   after both jobs:        after_3b.sh rest     everything else, below
# The jobs:
#   eval.sb on the pair (TAG=_3b): every held-out set, long documents streamed, the benchmarks
#       -> results/expanse/text_3b.json, stream8_3b.json, bench_exealm_3b_4.1x_s0.json, bench_qwen_3b_4.1x_s0.json
#   longctx_tasks.py on 8 and 16 windows (section 26: recall, pass keys and the other tasks as exact match)
#       -> results/expanse/longctx_3b.json/.npz, longctx16_3b.json/.npz
#   indep_build.py on the questions people wrote, without a library and with the general search (sections 30, 33)
#       -> $E/indep_3b.jsonl, $E/indep_general_3b.jsonl
#   library v2 post-training from each final model, with section 28's 3B recipe (4 GPUs, --zero 1, lr 1e-4,
#   3,000 steps, streams for both): ragpost_exealm_3b_final (about 2.7 hours), ragpost_qwen_3b_final (about 7)
#   then the library's held-out questions and the people's questions through the library
#       -> results/expanse/library_rag_3b_final.jsonl, $E/{indep_texts,indep_qasper_paper,indep_qasper_lib2xp,
#          indep_general}_3b_final.jsonl
#   and draft and search again (experiments/trm/search_loop.py, section 35) on QASPER with the paper in hand, for both
#       -> results/expanse/search_loop_3b_final.json (in the environment with transformers, for E5)
# Time limits ask for about 65 GPU-hours in all; the jobs should use about 50, 40 of them the two post-training runs.
# DRY=1 prints the sbatch commands instead of submitting them.
set -euo pipefail
cd "$(dirname "$0")/../.."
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
one() {   # one <name> <time> <dependency or ""> <command>: one GPU of the shared partition
  run sbatch --parsable -A "$SBATCH_ACCOUNT" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
    --cpus-per-task=8 --mem=120G -t "$2" ${3:+-d "$3"} -J "exealm-$1" -o "logs/expanse/%x-%j.out" --wrap "$ENV; $4"
}
post() {  # post <run> <time> <args>: library v2 post-training on one node of 4 GPUs, through train.sb
  local COMMON="--zero 1 --data data/mix_library_rag_v2.json --val data/mix_pretrain_val.json --seq 512 --stream 4 \
--stream_from 0 --stream_mix 0.5 --batch 4 --accum 8 --steps 3000 --warmup 300 --lr 1e-4 --seed 0 --eval_every 500 \
--eval_batches 8"
  RUN=$1 ARGS="$3 $COMMON" SAVE_MIN=30 SBATCH_JOB_NAME=exealm-$1 SBATCH_TIMELIMIT=$2 \
    SBATCH_PARTITION=nairr-gpu SBATCH_GPUS=h100:4 run sbatch --parsable -N 1 --ntasks-per-node=1 \
    experiments/expanse/train.sb
}
live() {  # the job id of a queued or running job with this name, if there is one
  squeue -h -u "$USER" -n "$1" -o "%i" | head -1
}
if [ -n "${SLURM_JOB_ID:-}" ]; then   # a compute node: sbatch cannot reach the controller here (see above)
  echo "run this from the login node: sbatch fails on Expanse compute nodes"; exit 1
fi
if [ -n "${SLURM_JOB_ID:-}" ]; then   # in a launcher: the job's own Slurm variables must not reach the new jobs
  for v in $(compgen -e | grep '^SLURM_\|^SBATCH_' | grep -v '^SBATCH_ACCOUNT$'); do unset "$v"; done
fi

case ${1:?"<ExeaLM job id> <Qwen job id>, or exealm, or rest"} in
exealm)
  [ "$DRY" = 1 ] || eval "$(need $A)"
  j=$(post ragpost_exealm_3b_final 04:00:00 "--search 0 --init $PWD/$A/model.pt")
  echo "library post-training: ragpost_exealm_3b_final $j"
  ;;
rest)
  [ "$DRY" = 1 ] || eval "$(need $A $Q)"
  j1=$(run sbatch --parsable -N 1 --mem=96G -t 08:00:00 --export=ALL,PICK='*_3b_4.1x_s0',TAG=_3b,BENCH=1 \
    experiments/expanse/eval.sb)
  j2=$(one longctx-3b 04:00:00 "" "python experiments/longctx_tasks.py $A $Q --mix data/mix_pretrain_val.json \
    --tokenizer $TOK --windows 8 --docs 64 --passkey 64 --batch 8 --out results/expanse/longctx_3b.json \
    --save_targets results/expanse/longctx_3b.npz && \
    python experiments/longctx_tasks.py $A $Q --mix data/mix_pretrain_val.json --tokenizer $TOK --windows 16 \
    --docs 48 --passkey 32 --batch 8 --out results/expanse/longctx16_3b.json \
    --save_targets results/expanse/longctx16_3b.npz")
  j3=$(one indep-3b 03:00:00 "" "python experiments/external/indep_build.py --library x \
    --texts $E/indep_texts.jsonl --ckpts $A $Q --out $E/indep_3b.jsonl && \
    python experiments/external/indep_build.py --library x --texts $E/indep_general.jsonl --ckpts $A $Q \
    --out $E/indep_general_3b.jsonl")
  j4=$(post ragpost_qwen_3b_final 08:00:00 "--model llama --init $PWD/$Q/model.pt")
  je=$(live exealm-ragpost_exealm_3b_final)       # still training, or already done (then its model.pt is checked)
  j5=$(one ragscore-3b-final 04:00:00 "afterok:$j4${je:+:$je}" "$(need $PA $PQ); \
    python experiments/library/score.py --library data/library_v2/v2 $PA $PQ --conditions none,pasted,bm25 \
      --limit 4000 --batch 16 --out results/expanse/library_rag_3b_final.jsonl && \
    for t in indep_texts indep_qasper_paper indep_qasper_lib2xp indep_general; do \
      python experiments/external/indep_build.py --library x --texts $E/\$t.jsonl --ckpts $PA $PQ \
        --out $E/\${t}_3b_final.jsonl || exit 1; done")
  j6=$(one trm-3b-final 01:45:00 "afterok:$j4${je:+:$je}" "$(need $PA $PQ); \
    module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval \"\$(conda shell.bash hook)\"; conda activate vllm; \
    export HF_HUB_OFFLINE=1; python experiments/trm/search_loop.py --pool paper --items $E/qasper_test_items.jsonl \
      --rounds 4 --ckpts $PA $PQ --out results/expanse/search_loop_3b_final.json \
      --rows_out $E/search_loop_3b_final.jsonl")
  echo "eval.sb: $j1   long-context tasks: $j2   people's questions: $j3"
  echo "library post-training: ragpost_qwen_3b_final $j4 (ExeaLM's: ${je:-finished})   their scoring: $j5"
  echo "draft and search again on QASPER for both: $j6"
  ;;
*)
  JE=$1
  JQ=${2:?the Qwen3.5-style 3B training job id}
  launch() {  # launch <name> <dependency> <mode>: a few minutes on one GPU, after the training jobs
    run sbatch --parsable -A "$SBATCH_ACCOUNT" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
      --cpus-per-task=1 --mem=8G -t 00:15:00 -d "$2" -J "exealm-$1" -o "logs/expanse/%x-%j.out" \
      --wrap "bash experiments/expanse/after_3b.sh $3"
  }
  l1=$(launch after3b-exealm "afterok:$JE" exealm)
  l2=$(launch after3b-rest "afterok:$JE:$JQ" rest)
  echo "launchers: after $JE, $l1 (ExeaLM's library post-training); after $JE and $JQ, $l2 (the rest)"
  ;;
esac
