#!/bin/bash
# SciCode with and without evidence (experiments/synth/scicode.py) on Expanse. From the repo root on the login node:
#
#     bash experiments/synth/expanse.sh setup    # SciCode's problems, supplied steps and test outputs; the test env;
#                                                # one item per step for the library search
#     bash experiments/synth/expanse.sh run      # three jobs: SciCode's reference code through the test runner (at
#                                                # least 90% of dev steps must pass), then the library's candidates for every
#                                                # step; Qwen3.5-9B-Base
#                                                # writing every step in each arm, then SciCode's tests; our 0.5B and 3B
#                                                # scored in bits per byte on the development split's reference code
#     bash experiments/synth/expanse.sh qwen     # the Qwen3.5-9B job alone, once the candidates exist
#
# Pinned: the SciCode1/SciCode dataset at 4510f6a6 (Hugging Face) and scicode-bench/SciCode at e3158ea0 (GitHub), whose
# README links the test outputs (test_data.h5, Google Drive). Tests run in $TENV: Python 3.11, numpy 1.26, scipy 1.13
# (SciCode's problems import scipy.integrate.simps, gone in 1.14), pyarrow 17 (later ones need numpy 2, and the
# scicode package imports datasets), sympy, h5py, matplotlib and the scicode package,
# installed without its model-API dependencies. The library is the one every search result in results/expanse uses.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/expanse/lustre/projects/fli100/abhatia7
E=$P/external
S=$E/scicode
CE=$P/models/bge-reranker-v2-m3
LIB="written=data/library/v1/bm25+data/library_v2/v2/bm25;human=$P/library_v2/bm25_pool_p100000"
EXC="written=data/library_v2/written_bench_hits.json"
TENV=$HOME/scicode_env
QWEN=$P/hf/Qwen3.5-9B-Base        # the full local copy (the Hugging Face cache holds only its config)
HF=https://huggingface.co/datasets/SciCode1/SciCode/resolve/4510f6a6aa27c43fad7b43da2c59602a86e88480
GH=https://raw.githubusercontent.com/scicode-bench/SciCode/e3158ea011d4235245a547460d3688d7ccbf9900
DRIVE=https://drive.google.com/drive/folders/1W5GZW6_bdiDAiipuFMqdUhvUaHIj6-pR
CONDA='module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval "$(conda shell.bash hook)"'
VLLM="$CONDA; conda activate vllm; export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1"
EXEALM="source experiments/expanse/env.sh; export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1"
one() {   # one <name> <time> <dependency or ""> <cpus> <command>: one GPU of the shared partition
  sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
    --cpus-per-task="$4" --mem=120G -t "$2" ${3:+-d "$3"} -J "exealm-$1" -o "logs/expanse/%x-%j.out" --wrap "$5"
}

case ${1:?"setup, run or qwen"} in
setup)
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1      # the login node's memory limit
  mkdir -p $S/special
  for f in problems_test.jsonl problems_dev.jsonl; do curl -sSfL --retry 5 -o $S/$f $HF/$f; done
  for s in 13.6 62.1 76.3; do curl -sSfL --retry 5 -o $S/special/$s.txt $GH/eval/data/$s.txt; done
  if [ ! -x $TENV/bin/python ]; then
    eval "$CONDA"
    conda create -y -q -p $TENV python=3.11 > /dev/null
    $TENV/bin/pip install -q "numpy==1.26.4" "scipy==1.13.1" "pyarrow==17.0.0" "datasets==2.21.0" sympy h5py matplotlib gdown
    $TENV/bin/pip install -q --no-deps "git+https://github.com/scicode-bench/SciCode@e3158ea011d4235245a547460d3688d7ccbf9900"
  fi
  if [ ! -f $S/test_data.h5 ]; then
    $TENV/bin/gdown --folder "$DRIVE" -O $S/drive
    find $S/drive -name "test_data.h5" -exec mv {} $S/test_data.h5 \;
  fi
  $TENV/bin/python -c "import scicode.parse.parse" 2> /dev/null || $TENV/bin/pip install -q "pyarrow==17.0.0" "datasets==2.21.0"
  ls -la $S $S/special
  $TENV/bin/python -c "import scicode.parse.parse as p, scipy; print('scicode ok, scipy', scipy.__version__)"
  eval "$CONDA"; conda activate exealm
  python experiments/synth/scicode.py items --problems $S/problems_test.jsonl --out $S/test_items.jsonl
  python experiments/synth/scicode.py items --problems $S/problems_dev.jsonl --out $S/dev_items.jsonl
  ;;
run|qwen)
  [ "$1" = run ] && j1=$(one scicode-cands 01:30:00 "" 8 "$TENV/bin/python experiments/synth/scicode.py gold \
      --problems $S/problems_dev.jsonl --out $S/goldcheck && \
    $TENV/bin/python experiments/synth/scicode.py test --problems $S/problems_dev.jsonl --gen $S/goldcheck \
      --special $S/special --h5 $S/test_data.h5 --python $TENV/bin/python --workers 8 --require 0.9 \
      --out results/expanse/scicode_reference_check.json || exit 1; \
    $EXEALM; for sp in test dev; do \
    python experiments/external/general_search.py cands --items $S/\${sp}_items.jsonl --library '$LIB' \
      --exclude $EXC --out $S/\${sp}_cands.jsonl || exit 1; done")
  j2=$(one scicode-qwen9b 04:00:00 "${j1:+afterok:$j1}" 16 "$VLLM; \
    python experiments/synth/scicode.py gen --problems $S/problems_test.jsonl --cands $S/test_cands.jsonl \
      --special $S/special --model $QWEN --reranker $CE --out $S/gen/qwen35_9b_base && \
    python experiments/synth/scicode.py test --problems $S/problems_test.jsonl --gen $S/gen/qwen35_9b_base \
      --special $S/special --h5 $S/test_data.h5 --python $TENV/bin/python --workers 16 \
      --out results/expanse/scicode_qwen35_9b_base.json")
  [ "$1" = run ] && j3=$(one scicode-bits 01:00:00 "afterok:$j1" 8 "$VLLM; \
    python experiments/baseline/text_rag.py run --pools library=$S/dev_cands.jsonl --reranker $CE \
      --ckpts hf:ragpost_exealm_500m_v2 runs/ragpost_exealm_3b_v2 --out results/expanse/scicode_dev_bits.json \
      --rows_out $S/dev_bits_rows.jsonl")
  echo "candidates: ${j1:-done}   Qwen3.5-9B code and tests: $j2   our models' bits on the dev split: ${j3:-done}"
  ;;
*)
  echo "setup, run or qwen"; exit 1
  ;;
esac
