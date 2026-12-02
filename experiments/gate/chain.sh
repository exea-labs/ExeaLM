#!/bin/bash
# The chain selector (experiments/gate/chain.py) on Expanse. From the repo root on the login node:
#
#     bash experiments/gate/chain.sh setup    # QASPER's train split as items (network); HotpotQA's and MuSiQue's train
#                                             # items are the gate's (experiments/gate/expanse.sh setup)
#     bash experiments/gate/chain.sh run      # training (at most 6.5 hours), orders for the evaluation sets, then
#                                             # text_rag.py on the 0.5B and the 3B with arms chain_auto (main),
#                                             # chain_top2 and chain_top3; every other arm reused from the runs that
#                                             # set the bars (text_rag_<model>_topk)
# TRAIN=<job id>: the selector is already training; start from the orders.
#
# The labels are the sets' supporting-paragraph annotations, so no reader runs before training. About 10 GPU-hours
# in all, at most: training 6.5, ranking and orders under 1, evaluation about 1 (0.5B) and 2.5 (3B).
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/expanse/lustre/projects/fli100/abhatia7
E=$P/external
G=$E/gate
CE=$P/models/bge-reranker-v2-m3
CHAIN=$P/models/chain_v1
EVAL="paper=$E/qasper_test_items.jsonl hotpotqa=$E/hotpotqa_dev_items.jsonl musique=$E/musique_dev_items.jsonl \
library=$E/general_cands.jsonl"
SETS=qasper_paper,hotpotqa,musique,qasper
VLLM='module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval "$(conda shell.bash hook)"; conda activate vllm; '\
'export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1'
one() {   # one <name> <time> <dependency or ""> <command>: one GPU of the shared partition
  sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
    --cpus-per-task=8 --mem=120G -t "$2" ${3:+-d "$3"} -J "exealm-$1" -o "logs/expanse/%x-%j.out" --wrap "$VLLM; $4"
}

case ${1:?"setup or run"} in
setup)
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ARROW_NUM_THREADS=1   # the login node's limits
  source experiments/expanse/env.sh
  [ -f $G/hotpotqa_train_items.jsonl ] && [ -f $G/musique_train_items.jsonl ] || {
    echo "the gate's train items are missing: bash experiments/gate/expanse.sh setup"; exit 1; }
  [ -f $G/qasper_train_items.jsonl ] || python experiments/gate/chain.py qasper --split train \
    --out $G/qasper_train_items.jsonl
  wc -l $G/hotpotqa_train_items.jsonl $G/musique_train_items.jsonl $G/qasper_train_items.jsonl
  ;;
run)
  for f in $G/hotpotqa_train_items.jsonl $G/musique_train_items.jsonl $G/qasper_train_items.jsonl; do
    [ -f $f ] || { echo "missing $f: bash experiments/gate/chain.sh setup"; exit 1; }
  done
  j1=${TRAIN:-}
  [ -n "$j1" ] || j1=$(one chain-train 08:00:00 "" "python experiments/gate/chain.py train \
      --pools hotpotqa=$G/hotpotqa_train_items.jsonl musique=$G/musique_train_items.jsonl \
      paper=$G/qasper_train_items.jsonl --limit 10000 --reranker $CE --init $CE --max_hours 6.5 \
      --out $CHAIN --log results/expanse/chain_v1_train.json")
  j2=$(one chain-order 01:00:00 "afterok:$j1" "python experiments/gate/chain.py order --pools $EVAL --per_set 400 \
      --reranker $CE --chain $CHAIN --out $G/orders_chain.jsonl")
  for m in "500m hf:ragpost_exealm_500m_v2 01:30:00" "3b runs/ragpost_exealm_3b_v2 04:00:00"; do
    set -- $m
    j=$(one chain-eval-$1 "$3" "afterok:$j2" "python experiments/baseline/text_rag.py run --pools $EVAL --per_set 400 \
      --sets $SETS --reranker $CE --ckpts $2 --arms chain_auto,chain_top2,chain_top3 \
      --orders chain=$G/orders_chain.jsonl \
      --reuse $E/text_rag_$1_topk.jsonl --reuse_json results/expanse/text_rag_$1_topk.json \
      --out results/expanse/chain_v1_$1.json --rows_out $G/chain_v1_$1_rows.jsonl")
    echo "evaluation, $1: $j"
  done
  echo "training: $j1   orders: $j2"
  ;;
*)
  echo "setup or run"; exit 1
  ;;
esac
