#!/bin/bash
# The research-code tier (experiments/library/api_tier.py) tested on SciCode's 288 test steps with Qwen3.5-9B-Base, in
# one GPU job. The tier and each step's evidence are built on the Mac Studio (no GPU, no model writes anything) and
# copied to $T first:
#
#     scp <studio>:exealm_work/data/api_tier/scicode_test_evidence.jsonl $T/      # then, from the login node:
#     bash experiments/library/api_tier.sh
#
# Arms deps, api and draft (api_tier.py's docstring); none and background are section 39's own generations (greedy, so
# the same), linked in so every arm is tested together.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/expanse/lustre/projects/fli100/abhatia7
E=$P/external
S=$E/scicode
T=$E/api_tier
QWEN=$P/hf/Qwen3.5-9B-Base
TENV=$HOME/scicode_env
GEN=$S/gen/qwen35_9b_api
VLLM='module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval "$(conda shell.bash hook)"; conda activate vllm; '\
'export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1'
[ -f $T/scicode_test_evidence.jsonl ] || { echo "copy the evidence from the Studio first: $T"; exit 1; }
mkdir -p $GEN
for x in none background; do [ -e $GEN/$x ] || ln -s $S/gen/qwen35_9b_base/$x $GEN/$x; done
sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
  --cpus-per-task=16 --mem=120G -t 02:00:00 -J exealm-api-tier -o "logs/expanse/%x-%j.out" --wrap "$VLLM; \
  python experiments/synth/scicode.py gen --problems $S/problems_test.jsonl --evidence $T/scicode_test_evidence.jsonl \
    --arms deps,api,draft --special $S/special --model $QWEN --out $GEN && \
  python experiments/synth/scicode.py test --problems $S/problems_test.jsonl --gen $GEN --special $S/special \
    --h5 $S/test_data.h5 --python $TENV/bin/python --workers 16 --out results/expanse/scicode_qwen35_9b_api.json"
