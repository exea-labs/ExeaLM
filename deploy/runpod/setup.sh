#!/bin/bash
# On the RunPod pod: code, Python packages and the library. The model folder is copied in separately.
set -euo pipefail
export PATH=/opt/conda/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:$PATH LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
W=/root
export HF_HOME=$W/hf
mkdir -p $W/models $W/data
cd $W
if [ -d ExeaLM/.git ]; then
  git -C ExeaLM fetch -q origin tool-sft && git -C ExeaLM checkout -q -B tool-sft origin/tool-sft
else
  git clone -q -b tool-sft --single-branch https://github.com/exea-labs/ExeaLM.git ExeaLM
fi
cd ExeaLM
git log --oneline -1
pip install -q "numpy>=1.24" "tqdm>=4.60" "tokenizers>=0.19" "safetensors>=0.4" "huggingface_hub>=0.23"
pip install -q --no-deps -e .
pip install -q "transformers>=4.44,<5" sentencepiece protobuf
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('BAAI/bge-reranker-v2-m3'))"
[ -f $W/data/exealm_library.jsonl.gz ] || python deploy/build_library.py --out $W/data/exealm_library.jsonl.gz
echo SETUP_DONE
