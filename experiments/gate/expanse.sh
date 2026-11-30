#!/bin/bash
# The gate (experiments/gate/gate.py) on Expanse. From the repo root on the login node:
#
#     bash experiments/gate/expanse.sh setup    # HotpotQA's and MuSiQue's train splits (curl) and 20,000 questions of each
#     bash experiments/gate/expanse.sh run      # labels (train splits, and the evaluation sets for the hindsight oracle),
#                                               # training, orders, then text_rag.py on the 0.5B and the 3B
#                                               # (TOPK=<job ids, colon-separated>: also wait for the top-k runs;
#                                               # LABEL=<job id>: labels already submitted, start from training)
# The gate also learns to abstain: each candidate list includes the empty paragraph, labelled with the no-evidence
# bits, and a quarter of training questions also get another question's shortlist, labelled by the reader. Its arms
# are scored twice: gate_top<m> always gives its top m, gatea_top<m> gives nothing where it abstains.
#
# Training questions come only from the two train splits; evaluation is on the sets of section 39 (QASPER with the
# paper, HotpotQA and MuSiQue validation samples, QASPER through the library), every other arm reused from the runs
# that set the bars (text_rag_<model>_topk, which hold the re-ranker's top 2 and 3 as well). The hindsight labels come
# from the 0.5B reader; the 3B is scored with the same gate and the same oracle orders.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/expanse/lustre/projects/fli100/abhatia7
E=$P/external
G=$E/gate
CE=$P/models/bge-reranker-v2-m3
GATE=$P/models/gate_v1
EVAL="paper=$E/qasper_test_items.jsonl hotpotqa=$E/hotpotqa_dev_items.jsonl musique=$E/musique_dev_items.jsonl \
library=$E/general_cands.jsonl"
SETS=qasper_paper,hotpotqa,musique,qasper
HP=https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/refs%2Fconvert%2Fparquet/distractor/train/0000.parquet
MQ=https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet
VLLM='module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval "$(conda shell.bash hook)"; conda activate vllm; '\
'export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1'
one() {   # one <name> <time> <dependency or ""> <command>: one GPU of the shared partition
  sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
    --cpus-per-task=8 --mem=120G -t "$2" ${3:+-d "$3"} -J "exealm-$1" -o "logs/expanse/%x-%j.out" --wrap "$VLLM; $4"
}

case ${1:?"setup or run"} in
setup)
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ARROW_NUM_THREADS=1   # the login node's limits
  mkdir -p $G $E/raw
  [ -f $E/raw/hotpotqa_distractor_train0.parquet ] || curl -sSfL --retry 5 -o $E/raw/hotpotqa_distractor_train0.parquet $HP
  [ -f $E/raw/musique_train.parquet ] || curl -sSfL --retry 5 -o $E/raw/musique_train.parquet $MQ
  source experiments/expanse/env.sh
  python experiments/baseline/text_rag.py items --set hotpotqa --n 20000 \
    --parquet $E/raw/hotpotqa_distractor_train0.parquet --out $G/hotpotqa_train_items.jsonl
  python experiments/baseline/text_rag.py items --set musique --n 20000 \
    --parquet $E/raw/musique_train.parquet --out $G/musique_train_items.jsonl
  ;;
run)
  j1=${LABEL:-}                                       # LABEL=<job id>: the labels are already running
  if [ -n "${EVAL_ONLY:-}" ]; then j1=skip; j2=""; fi  # EVAL_ONLY=1: the gate and its orders exist; evaluate only
  [ -n "$j1" ] || j1=$(one gate-label 02:00:00 "" "python experiments/gate/gate.py label --pools hotpotqa=$G/hotpotqa_train_items.jsonl \
      musique=$G/musique_train_items.jsonl --reranker $CE --ckpt hf:ragpost_exealm_500m_v2 \
      --out $G/train_labels.jsonl && \
    python experiments/gate/gate.py label --pools $EVAL --per_set 400 --reranker $CE --ckpt hf:ragpost_exealm_500m_v2 \
      --out $G/eval_labels_500m.jsonl")
  [ -n "${EVAL_ONLY:-}" ] || j2=$(one gate-train 02:30:00 "afterok:$j1" "python experiments/gate/gate.py train --labels $G/train_labels.jsonl \
      --init $CE --negatives 0.25 --pools hotpotqa=$G/hotpotqa_train_items.jsonl musique=$G/musique_train_items.jsonl \
      --ckpt hf:ragpost_exealm_500m_v2 --out $GATE --log results/expanse/gate_v1_train.json && \
    python experiments/gate/gate.py order --pools $EVAL --per_set 400 --gate $GATE --out $G/orders_gate.jsonl && \
    python experiments/gate/gate.py order --oracle $G/eval_labels_500m.jsonl --out $G/orders_hind.jsonl")
  ARMS=gate_top2,gate_top3,gatea_top2,hind_top2        # the main arm, one more, abstaining, the oracle
  for m in "500m hf:ragpost_exealm_500m_v2 01:30:00" "3b runs/ragpost_exealm_3b_v2 04:00:00"; do
    set -- $m
    j=$(one gate-eval-$1 "$3" "${j2:+afterok:$j2}" "python experiments/baseline/text_rag.py run --pools $EVAL --per_set 400 \
      --sets $SETS --reranker $CE --ckpts $2 --arms $ARMS --orders gate=$G/orders_gate.jsonl \
      gatea=$G/orders_gate.jsonl hind=$G/orders_hind.jsonl --abstain_orders gatea \
      --reuse $E/text_rag_$1_topk.jsonl --reuse_json results/expanse/text_rag_$1_topk.json \
      --out results/expanse/gate_v1_$1.json --rows_out $G/gate_v1_$1_rows.jsonl")
    echo "evaluation, $1: $j"
  done
  echo "labels: $j1   training and orders: $j2"
  ;;
*)
  echo "setup or run"; exit 1
  ;;
esac
