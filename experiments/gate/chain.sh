#!/bin/bash
# The chain selector (experiments/gate/chain.py) on Expanse. From the repo root on the login node:
#
#     bash experiments/gate/chain.sh setup    # QASPER's train split as items (network); HotpotQA's and MuSiQue's train
#                                             # items are the gate's (experiments/gate/expanse.sh setup)
#     bash experiments/gate/chain.sh run      # training (at most 6.5 hours), orders for the evaluation sets, then
#                                             # text_rag.py on the 0.5B and the 3B with arms chain_auto (main),
#                                             # chain_top2 and chain_top3; every other arm reused from the runs that
#                                             # set the bars (text_rag_<model>_topk)
#     bash experiments/gate/chain.sh smoke    # every stage below on a few questions (outputs in $G/smoke)
#     bash experiments/gate/chain.sh gate     # the gate over chains (experiments/gate/chain_gate.py): candidate sets
#                                             # and the 0.5B reader's labels on the odd half of the train documents
#                                             # (the selector trained on the even half) and on the evaluation sets,
#                                             # the gate's training and orders, then text_rag.py with arms cgate_auto
#                                             # (main) and chind_auto (the labels' pick: the ceiling of these sets),
#                                             # chain_auto and the bars reused from the selector's evaluation
# TRAIN=<job id>: the selector is already training; start from the orders.
# For gate, SELECTOR=<the selector's training job> and CHAINEVAL=<its evaluation jobs, colon-separated> make the jobs
# wait for them (run prints both); without them the selector and its evaluation rows must exist already.
#
# The selector's labels are the sets' supporting-paragraph annotations, so no reader runs before its training. About
# 10 GPU-hours in all, at most: training 6.5, ranking and orders under 1, evaluation about 1 (0.5B) and 2.5 (3B). The
# gate over chains: about 1.5 for candidates and labels, 0.5 for training and orders, 3.5 for evaluation.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/expanse/lustre/projects/fli100/abhatia7
E=$P/external
G=$E/gate
CE=$P/models/bge-reranker-v2-m3
CHAIN=$P/models/chain_v1
CGATE=$P/models/cgate_v1
TRAIN_POOLS="hotpotqa=$G/hotpotqa_train_items.jsonl musique=$G/musique_train_items.jsonl \
paper=$G/qasper_train_items.jsonl"
READER=hf:ragpost_exealm_500m_v2
EVAL="paper=$E/qasper_test_items.jsonl hotpotqa=$E/hotpotqa_dev_items.jsonl musique=$E/musique_dev_items.jsonl \
library=$E/general_cands.jsonl"
SETS=qasper_paper,hotpotqa,musique,qasper
VLLM='module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval "$(conda shell.bash hook)"; conda activate vllm; '\
'export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1'
one() {   # one <name> <time> <dependency or ""> <command>: one GPU of the shared partition
  sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
    --cpus-per-task=8 --mem=120G -t "$2" ${3:+-d "$3"} -J "exealm-$1" -o "logs/expanse/%x-%j.out" --wrap "$VLLM; $4"
}

case ${1:?"setup, smoke, run or gate"} in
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
  [ -n "$j1" ] || j1=$(one chain-train 08:00:00 "" "python experiments/gate/chain.py train --pools $TRAIN_POOLS \
      --docs even --reranker $CE --init $CE --max_hours 6.5 --out $CHAIN --log results/expanse/chain_v1_train.json")
  j2=$(one chain-order 01:00:00 "afterok:$j1" "python experiments/gate/chain.py order --pools $EVAL --per_set 400 \
      --reranker $CE --chain $CHAIN --out $G/orders_chain.jsonl")
  evals=""
  for m in "500m $READER 01:30:00" "3b runs/ragpost_exealm_3b_v2 04:00:00"; do
    set -- $m
    j=$(one chain-eval-$1 "$3" "afterok:$j2" "python experiments/baseline/text_rag.py run --pools $EVAL --per_set 400 \
      --sets $SETS --reranker $CE --ckpts $2 --arms chain_auto,chain_top2,chain_top3 \
      --orders chain=$G/orders_chain.jsonl \
      --reuse $E/text_rag_$1_topk.jsonl --reuse_json results/expanse/text_rag_$1_topk.json \
      --out results/expanse/chain_v1_$1.json --rows_out $G/chain_v1_$1_rows.jsonl")
    echo "evaluation, $1: $j"
    evals=${evals:+$evals:}$j
  done
  echo "training: $j1   orders: $j2"
  echo "then: SELECTOR=$j1 CHAINEVAL=$evals bash experiments/gate/chain.sh gate"
  ;;
smoke)   # every stage on a few questions, outputs under $G/smoke, about 30 minutes on one GPU
  S=$G/smoke
  mkdir -p $S
  CG="python experiments/gate/chain_gate.py"
  TR="python experiments/baseline/text_rag.py run --pools $EVAL --limit 20 --sets $SETS --reranker $CE --ckpts $READER"
  j=$(one chain-smoke 01:00:00 "" "set -e; python experiments/gate/chain.py train --pools $TRAIN_POOLS --docs even \
      --limit 60 --every 5 --reranker $CE --init $CE --out $S/chain --log $S/chain_train.json; \
    python experiments/gate/chain.py order --pools $EVAL --limit 20 --reranker $CE --chain $S/chain \
      --out $S/orders_chain.jsonl; \
    $TR --arms chain_auto,chain_top2 --orders chain=$S/orders_chain.jsonl --reuse $E/text_rag_500m_topk.jsonl \
      --reuse_json results/expanse/text_rag_500m_topk.json --out $S/chain_500m.json \
      --rows_out $S/chain_500m_rows.jsonl; \
    $CG cands --pools $TRAIN_POOLS --docs odd --limit 30 --reranker $CE --chain $S/chain \
      --out $S/cg_train_cands.jsonl; \
    $CG label --cands $S/cg_train_cands.jsonl --ckpt $READER --out $S/cg_train_labels.jsonl; \
    $CG cands --pools $EVAL --limit 20 --reranker $CE --chain $S/chain --out $S/cg_eval_cands.jsonl; \
    $CG label --cands $S/cg_eval_cands.jsonl --ckpt $READER --out $S/cg_eval_labels.jsonl; \
    $CG train --labels $S/cg_train_labels.jsonl --init $S/chain --every 5 --out $S/cgate --log $S/cgate_train.json; \
    $CG order --rows $S/cg_eval_cands.jsonl --pick gate --gate $S/cgate --out $S/orders_cgate.jsonl; \
    $CG order --rows $S/cg_eval_labels.jsonl --pick labels --out $S/orders_chind.jsonl; \
    $TR --arms cgate_auto,chind_auto --orders chain=$S/orders_chain.jsonl cgate=$S/orders_cgate.jsonl \
      chind=$S/orders_chind.jsonl --compare cgate_auto/chain_auto --reuse $S/chain_500m_rows.jsonl \
      --reuse_json $S/chain_500m.json --out $S/cgate_500m.json --rows_out $S/cgate_500m_rows.jsonl; \
    echo smoke passed")
  echo "smoke: $j"
  ;;
gate)
  if [ -z "${SELECTOR:-}" ]; then
    [ -f $CHAIN/config.json ] || { echo "no selector at $CHAIN: run first, or give SELECTOR=<job id>"; exit 1; }
  fi
  if [ -z "${CHAINEVAL:-}" ]; then
    for m in 500m 3b; do
      [ -f $G/chain_v1_${m}_rows.jsonl ] || { echo "no $G/chain_v1_${m}_rows.jsonl: give CHAINEVAL=<job ids>"; exit 1; }
    done
  fi
  CG="python experiments/gate/chain_gate.py"
  j1=$(one cgate-cands 03:00:00 "${SELECTOR:+afterok:$SELECTOR}" "$CG cands --pools $TRAIN_POOLS --docs odd \
      --limit 5000 --reranker $CE --chain $CHAIN --out $G/cgate_train_cands.jsonl && \
    $CG label --cands $G/cgate_train_cands.jsonl --ckpt $READER --out $G/cgate_train_labels.jsonl && \
    $CG cands --pools $EVAL --per_set 400 --reranker $CE --chain $CHAIN --out $G/cgate_eval_cands.jsonl && \
    $CG label --cands $G/cgate_eval_cands.jsonl --ckpt $READER --out $G/cgate_eval_labels.jsonl")
  j2=$(one cgate-train 03:00:00 "afterok:$j1" "$CG train --labels $G/cgate_train_labels.jsonl --init $CHAIN \
      --out $CGATE --log results/expanse/cgate_v1_train.json && \
    $CG order --rows $G/cgate_eval_cands.jsonl --pick gate --gate $CGATE --out $G/orders_cgate.jsonl && \
    $CG order --rows $G/cgate_eval_labels.jsonl --pick labels --out $G/orders_chind.jsonl")
  for m in "500m $READER 01:30:00" "3b runs/ragpost_exealm_3b_v2 04:00:00"; do
    set -- $m
    j=$(one cgate-eval-$1 "$3" "afterok:$j2${CHAINEVAL:+:$CHAINEVAL}" "python experiments/baseline/text_rag.py run \
      --pools $EVAL --per_set 400 --sets $SETS --reranker $CE --ckpts $2 --arms cgate_auto,chind_auto \
      --orders chain=$G/orders_chain.jsonl cgate=$G/orders_cgate.jsonl chind=$G/orders_chind.jsonl \
      --compare cgate_auto/chain_auto chind_auto/chain_auto cgate_auto/chind_auto \
      --reuse $G/chain_v1_$1_rows.jsonl --reuse_json results/expanse/chain_v1_$1.json \
      --out results/expanse/cgate_v1_$1.json --rows_out $G/cgate_v1_$1_rows.jsonl")
    echo "evaluation, $1: $j"
  done
  echo "candidates and labels: $j1   training and orders: $j2"
  ;;
*)
  echo "setup, smoke, run or gate"; exit 1
  ;;
esac
