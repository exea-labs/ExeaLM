#!/bin/bash
# The derivations tier (experiments/library/deriv_tier.py) written and tested on SciCode, in one GPU job. From the repo
# root on the login node:
#
#     bash experiments/library/deriv_tier.sh
#
# Writer: Qwen3-30B-A3B-Instruct-2507 (Apache-2.0) with vLLM, as for the science tier (sci_tier.sh), at 80% of the GPU
# and 256 replies a batch. The formulas come from the science tier's 3,769 methods ($E/sci_tier/topics.jsonl), written
# without looking at SciCode. Then SciCode's 288 test steps with Qwen3.5-9B-Base: arms deriv, derivd and derivg (the
# main arm, chosen before the run); none and background are section 39's generations, linked in and tested again.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/expanse/lustre/projects/fli100/abhatia7
E=$P/external
S=$E/scicode
D=$E/deriv_tier
WRITER=$P/hf/Qwen3-30B-A3B-Instruct-2507
QWEN=$P/hf/Qwen3.5-9B-Base
CE=$P/models/bge-reranker-v2-m3
TENV=$HOME/scicode_env
GEN=$S/gen/qwen35_9b_deriv
VLLM='module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval "$(conda shell.bash hook)"; conda activate vllm; '\
'export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1'
[ -f $E/sci_tier/topics.jsonl ] || { echo "the science tier's methods are missing: $E/sci_tier/topics.jsonl"; exit 1; }
mkdir -p $D $GEN
for x in none background; do [ -e $GEN/$x ] || ln -s $S/gen/qwen35_9b_base/$x $GEN/$x; done
J="python experiments/library/deriv_tier.py"
sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
  --cpus-per-task=16 --mem=120G -t 05:00:00 -J exealm-deriv-tier -o "logs/expanse/%x-%j.out" --wrap "$VLLM; \
  VLLM_GPU_MEM=0.8 $J formulas --topics $E/sci_tier/topics.jsonl --model $WRITER --per_method 3 --out $D/formulas.jsonl && \
  VLLM_GPU_MEM=0.8 $J write --formulas $D/formulas.jsonl --model $WRITER --out $D/cards.jsonl && \
  $J verify --cards $D/cards.jsonl --python $TENV/bin/python --workers 16 --out $D/verified.jsonl && \
  $J decon --cards $D/verified.jsonl --scicode $S --out $D/tier.jsonl && \
  $J evidence --tier $D/tier.jsonl --problems $S/problems_test.jsonl --drafts $S/gen/qwen35_9b_base/none \
    --reranker $CE --out $D/scicode_test_evidence.jsonl && \
  python experiments/synth/scicode.py gen --problems $S/problems_test.jsonl --evidence $D/scicode_test_evidence.jsonl \
    --arms deriv,derivd,derivg --special $S/special --model $QWEN --out $GEN && \
  python experiments/synth/scicode.py test --problems $S/problems_test.jsonl --gen $GEN --special $S/special \
    --h5 $S/test_data.h5 --python $TENV/bin/python --workers 16 --out results/expanse/scicode_qwen35_9b_deriv.json"
