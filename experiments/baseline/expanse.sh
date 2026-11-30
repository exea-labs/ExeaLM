#!/bin/bash
# The cheap text-search baseline (experiments/baseline/text_rag.py) on Expanse. From the repo root on the login node:
#
#     bash experiments/baseline/expanse.sh items    # HotpotQA and MuSiQue questions from the parquet files in $E/raw
#     bash experiments/baseline/expanse.sh smoke    # 16 questions a set, both models, one GPU
#     bash experiments/baseline/expanse.sh full     # every question, one job a model
#     bash experiments/baseline/expanse.sh topk     # the re-ranker's top 2 and 3, the other arms reused from full
#
# Downloaded once on the login node (curl): BAAI/bge-reranker-v2-m3 at revision 953dc6f6 into $CE; HotpotQA's
# distractor validation and MuSiQue's validation parquet files (refs/convert/parquet) into $E/raw. The 0.5B is the
# released hf:ragpost_exealm_500m_v2 (exea-labs/exealm-nairr, in the Hugging Face cache); the 3B is the run folder.
# Jobs run in the environment with transformers (vllm), offline. T500/T3B override the full runs' time limits.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/expanse/lustre/projects/fli100/abhatia7
E=$P/external
CE=$P/models/bge-reranker-v2-m3
POOLS="paper=$E/qasper_test_items.jsonl hotpotqa=$E/hotpotqa_dev_items.jsonl musique=$E/musique_dev_items.jsonl \
library=$E/general_cands.jsonl"
VLLM='module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval "$(conda shell.bash hook)"; conda activate vllm; '\
'export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1'
one() {   # one <name> <time> <command>: one GPU of the shared partition
  sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
    --cpus-per-task=8 --mem=120G -t "$2" -J "exealm-$1" -o "logs/expanse/%x-%j.out" --wrap "$VLLM; $3"
}
RUN="python experiments/baseline/text_rag.py run --pools $POOLS --reranker $CE"

case ${1:?"items, smoke, full or topk"} in
items)
  source experiments/expanse/env.sh                     # the exealm environment has pyarrow
  python experiments/baseline/text_rag.py items --set hotpotqa --n 1000 \
    --parquet $E/raw/hotpotqa_distractor_validation.parquet --out $E/hotpotqa_dev_items.jsonl
  python experiments/baseline/text_rag.py items --set musique --n 1000 \
    --parquet $E/raw/musique_validation.parquet --out $E/musique_dev_items.jsonl
  ;;
smoke)
  j=$(one textrag-smoke 00:40:00 "$RUN --per_set 16 --limit 16 --ckpts hf:ragpost_exealm_500m_v2 \
    runs/ragpost_exealm_3b_v2 --out results/expanse/text_rag_smoke.json --rows_out $E/text_rag_smoke.jsonl")
  echo "smoke: $j"
  ;;
full)
  j1=$(one textrag-500m "${T500:-02:00:00}" "$RUN --per_set 400 --ckpts hf:ragpost_exealm_500m_v2 \
    --out results/expanse/text_rag_500m.json --rows_out $E/text_rag_500m.jsonl")
  j2=$(one textrag-3b "${T3B:-04:00:00}" "$RUN --per_set 400 --ckpts runs/ragpost_exealm_3b_v2 \
    --out results/expanse/text_rag_3b.json --rows_out $E/text_rag_3b.jsonl")
  echo "0.5B: $j1   3B: $j2"
  ;;
topk)   # the re-ranker's top 2 and top 3 only, every other arm reused from the full runs' rows
  for m in "500m hf:ragpost_exealm_500m_v2 ${T500:-01:30:00}" "3b runs/ragpost_exealm_3b_v2 ${T3B:-02:30:00}"; do
    set -- $m
    j=$(one textrag-topk-$1 "$3" "$RUN --per_set 400 --ckpts $2 --arms ce_top2,ce_top3 --reuse $E/text_rag_$1.jsonl \
      --reuse_json results/expanse/text_rag_$1.json --out results/expanse/text_rag_$1_topk.json \
      --rows_out $E/text_rag_$1_topk.jsonl")
    echo "$1: $j"
  done
  ;;
*)
  echo "items, smoke, full or topk"; exit 1
  ;;
esac
