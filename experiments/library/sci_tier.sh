#!/bin/bash
# The science-and-code tier (experiments/library/sci_tier.py) built and tested on SciCode, in one GPU job. From the
# repo root on the login node, once the writer is downloaded:
#
#     bash experiments/library/sci_tier.sh
#
# Writer: Qwen3-30B-A3B-Instruct-2507 (Apache-2.0), on one H100 with vLLM. The library's other entries were written
# by DeepSeek-V4-Flash, no longer on Expanse. vLLM takes 80% of the GPU and writes 256 entries a batch: at its
# default 90% and 512, the first run (job 56166310) ran out of memory in attention at 334 of the second batch. Entries' code runs in the SciCode test environment ($TENV: numpy 1.26,
# scipy 1.13). Then SciCode's test split with Qwen3.5-9B-Base, as in section 39 (experiments/synth/scicode.py):
# the e5 and ce arms now search this tier (whole entries, top 3 within 9,000 characters); none and background are
# the earlier run's own generations (greedy, so the same), linked in so every arm is tested together. And our 0.5B and
# 3B in bits per byte on the 50 development steps with the tier's parts (text_rag.py, two windows).
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/expanse/lustre/projects/fli100/abhatia7
E=$P/external
S=$E/scicode
T=$E/sci_tier
WRITER=$P/hf/Qwen3-30B-A3B-Instruct-2507
QWEN=$P/hf/Qwen3.5-9B-Base
CE=$P/models/bge-reranker-v2-m3
TENV=$HOME/scicode_env
GEN=$S/gen/qwen35_9b_sci
VLLM='module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval "$(conda shell.bash hook)"; conda activate vllm; '\
'export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1'
[ -f $WRITER/config.json ] || { echo "the writer is not downloaded yet: $WRITER"; exit 1; }
mkdir -p $T $GEN
for x in none background; do [ -e $GEN/$x ] || ln -s $S/gen/qwen35_9b_base/$x $GEN/$x; done
J="python experiments/library/sci_tier.py"
sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
  --cpus-per-task=16 --mem=120G -t 04:00:00 -J exealm-sci-tier -o "logs/expanse/%x-%j.out" --wrap "$VLLM; \
  VLLM_GPU_MEM=0.8 $J topics --model $WRITER --out $T/topics.jsonl && \
  VLLM_GPU_MEM=0.8 $J write --topics $T/topics.jsonl --model $WRITER --batch 256 --out $T/entries.jsonl && \
  $J verify --entries $T/entries.jsonl --python $TENV/bin/python --timeout 30 --workers 16 --out $T/verified.jsonl && \
  $J decon --entries $T/verified.jsonl --scicode $S --out $T/tier.jsonl && \
  $J cands --tier $T/tier.jsonl --items $S/test_items.jsonl --unit entry --out $T/scicode_test_cands.jsonl && \
  $J cands --tier $T/tier.jsonl --items $S/dev_items.jsonl --unit part --out $T/scicode_dev_cands.jsonl && \
  python experiments/synth/scicode.py gen --problems $S/problems_test.jsonl --cands $T/scicode_test_cands.jsonl \
    --arms e5,ce --k 3 --chars 9000 --special $S/special --model $QWEN --reranker $CE --out $GEN && \
  python experiments/synth/scicode.py test --problems $S/problems_test.jsonl --gen $GEN --special $S/special \
    --h5 $S/test_data.h5 --python $TENV/bin/python --workers 16 --out results/expanse/scicode_qwen35_9b_sci.json && \
  python experiments/baseline/text_rag.py run --pools library=$T/scicode_dev_cands.jsonl --reranker $CE \
    --ckpts hf:ragpost_exealm_500m_v2 runs/ragpost_exealm_3b_v2 --out results/expanse/scicode_dev_bits_sci.json \
    --rows_out $T/dev_bits_rows.jsonl"
