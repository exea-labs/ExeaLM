#!/bin/bash
# Open-domain questions through the library: our finished, library-post-trained 3B searching the library against
# Qwen3.5-9B-Base answering from memory, on the same 5,000 questions (odqa_items.py: NQ-open, TriviaQA, PopQA, and
# HotpotQA and MuSiQue asked without their paragraphs). From the repo root on the login node, after
# `python experiments/external/odqa_items.py ...` (its docstring):
#
#     bash experiments/external/odqa.sh
#
# 1. cands   general_search.py: the top 10 keyword-search passages of each library tier (written; human: Wikipedia,
#            arXiv, code and the rest) for each question, split into paragraphs, with the usual exclusions
# 2. chain   the chain selector's order (experiments/gate/chain.py) over the re-ranker's top 10
# 3. ours    text_rag.py, one job a set: arms none, ce_top3 (the main arm, fixed before any score: the re-ranker's top 3
#            paragraphs), ce_top5, and chain_auto
# 4. 9B      big_closed_book.py: Qwen3.5-9B-Base with no evidence, zero-shot and with three worked examples from each
#            set's training split, scored against the 3B's ce_top3
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/expanse/lustre/projects/fli100/abhatia7
E=$P/external
O=$E/odqa
CE=$P/models/bge-reranker-v2-m3
LIB="written=data/library/v1/bm25+data/library_v2/v2/bm25;human=$P/library_v2/bm25_pool_p100000"
EXC="written=data/library_v2/written_bench_hits.json"
CK=runs/ragpost_exealm_3b_final
TAG=${TAG:-}                                   # TAG=_v2 HUMAN=<index> CAND=<n>: a second search, its own outputs
[ -n "${HUMAN:-}" ] && LIB="written=data/library/v1/bm25+data/library_v2/v2/bm25;human=$HUMAN"
SETS="nq triviaqa popqa hotpot_open musique_open"
ENV='module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval "$(conda shell.bash hook)"; conda activate'
EXP='export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false'
one() {   # one <name> <time> <dependency or ""> <env> <command>
  sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
    --cpus-per-task=8 --mem=120G -t "$2" ${3:+-d "$3"} -J "exealm-$1" -o "logs/expanse/%x-%j.out" \
    --wrap "$ENV $4; $EXP; $5"
}
[ -f $O/items.jsonl ] || { echo "no $O/items.jsonl: run odqa_items.py first"; exit 1; }
if [ -n "${CANDS_ONLY:-}" ]; then                # the search alone, to compare its recall first
  j=$(one odqa-cands$TAG 03:00:00 "" exealm "python experiments/external/general_search.py cands \
    --items $O/items.jsonl --library '$LIB' --exclude $EXC --cand ${CAND:-10} --out $O/cands$TAG.jsonl")
  echo "cands$TAG $j"; exit 0
fi
if [ -n "${SKIP_CANDS:-}" ] && [ -f $O/cands$TAG.jsonl ]; then   # SKIP_CANDS=1: the search already ran
  j1=""
else
  j1=$(one odqa-cands 03:00:00 "" exealm "python experiments/external/general_search.py cands \
    --items $O/items.jsonl --library '$LIB' --exclude $EXC --cand ${CAND:-10} --out $O/cands$TAG.jsonl")
fi
j2=$(one odqa-chain$TAG 01:30:00 "${j1:+afterok:$j1}" vllm "python experiments/gate/chain.py order \
  --pools library=$O/cands$TAG.jsonl --reranker $CE --chain $P/models/chain_v1 --out $O/orders_chain$TAG.jsonl")
deps=""
for s in $SETS; do
  j=$(one odqa$TAG-3b-$s 03:00:00 "afterok:$j2" vllm "python experiments/baseline/text_rag.py run \
    --pools library=$O/cands$TAG.jsonl --sets $s --reranker $CE --ckpts $CK --arms none,ce_top3,ce_top5,chain_auto \
    --orders chain=$O/orders_chain$TAG.jsonl --out results/expanse/odqa${TAG}_3b_$s.json \
    --rows_out $O/rows${TAG}_3b_$s.jsonl")
  deps=${deps:+$deps:}$j
done
j4=$(one odqa$TAG-9b 02:00:00 "afterok:$deps" vllm "cat $O/rows${TAG}_3b_*.jsonl > $O/rows${TAG}_3b_all.jsonl && \
  python experiments/baseline/big_closed_book.py --pools library=$O/cands$TAG.jsonl --rows $O/rows${TAG}_3b_all.jsonl \
  --ckpt_name ragpost_exealm_3b_final --arm ce_top3 --shot_items $O/shots.jsonl --model $P/hf/Qwen3.5-9B-Base \
  --out results/expanse/odqa${TAG}_9b.json --rows_out $O/rows${TAG}_9b.jsonl")
echo "cands $j1, chain $j2, ours $deps, 9B $j4"
