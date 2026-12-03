#!/bin/bash
# Released models on the seven zero-shot benchmarks the 3B pair was scored on (results/expanse/README.md, section 41:
# ARC-Challenge, ARC-Easy, HellaSwag, LAMBADA, PIQA, SciQ, Winogrande; lm-eval 0.4.13, the same process as
# public_bench.py). Two kinds of comparison:
#
#   at the same training data   Pythia-2.8B after 6,000 steps (12.6B tokens; ExeaLM 3B saw 12.0B) and OLMo-2-1B after
#                               21B tokens. Both are checkpoints from the middle of a longer run, whose learning rate
#                               had not been lowered at the end as ours was, so they read lower than a model trained
#                               to that many tokens would. Their data (the Pile; OLMo's mix) also differs from ours.
#   fully trained               Pythia-2.8B (300B tokens), SmolLM3-3B-Base (about 11T) and Qwen2.5-3B (18T): released
#                               models at the same size with 25 to 1,500 times our training data.
#
#     bash experiments/external/pitch_bench.sh fetch    # login node: downloads to $HF (about 24 GB)
#     bash experiments/external/pitch_bench.sh run      # one GPU job: every model above, results/expanse/public_bench_*
set -euo pipefail
cd "$(dirname "$0")/../.."
HF=/expanse/lustre/projects/fli100/abhatia7/hf
TASKS=arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,sciq,winogrande
case ${1:?"fetch or run"} in
fetch)
  set +u
  module load anaconda3/2021.05/q4munrg > /dev/null 2>&1
  eval "$(conda shell.bash hook)" && conda activate vllm
  set -u
  HF_HUB_DISABLE_XET=1 python - "$HF" <<'EOF'
import os, sys
from huggingface_hub import list_repo_files, snapshot_download
hf = sys.argv[1]
for repo, rev, name in [("EleutherAI/pythia-2.8b", "step6000", "pythia-2.8b-step6000"),
                        ("EleutherAI/pythia-2.8b", "main", "pythia-2.8b"),
                        ("HuggingFaceTB/SmolLM3-3B-Base", "main", "SmolLM3-3B-Base"),
                        ("Qwen/Qwen2.5-3B", "main", "Qwen2.5-3B")]:
    out = os.path.join(hf, name)
    if os.path.exists(os.path.join(out, "config.json")):
        print("have", name, flush=True)
        continue
    files = list_repo_files(repo, revision=rev)
    weights = ["*.safetensors"] if any(f.endswith(".safetensors") for f in files) else ["*.bin"]
    snapshot_download(repo, revision=rev, local_dir=out, allow_patterns=["*.json", "*.txt", "*.model"] + weights)
    print("ok", name, flush=True)
print("all done", flush=True)
EOF
  ;;
run)
  M=""
  for m in pythia-2.8b-step6000 OLMo-2-1B-tokens21B pythia-2.8b SmolLM3-3B-Base Qwen2.5-3B; do M="$M $HF/$m"; done
  sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
    --cpus-per-task=8 --mem=120G -t 03:00:00 -J exealm-pitch-bench -o "logs/expanse/%x-%j.out" --wrap "\
    module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval \"\$(conda shell.bash hook)\"; conda activate vllm; \
    source /expanse/lustre/projects/fli100/abhatia7/envs/lmeval_hf/bin/activate; \
    export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1; \
    python experiments/external/public_bench.py $M --tasks $TASKS --out results/expanse/pitch"
  ;;
*)
  echo "fetch or run"; exit 1
  ;;
esac
