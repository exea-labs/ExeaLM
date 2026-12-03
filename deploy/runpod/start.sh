#!/bin/bash
# On the RunPod pod: start (or restart) the demo on 0.0.0.0:6006, which RunPod's HTTPS proxy serves as
# https://<pod id>-6006.proxy.runpod.net/. DTYPE defaults to bf16 (about 3x faster than fp32 on this GPU).
set -euo pipefail
export PATH=/opt/conda/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:$PATH LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
cd /root/ExeaLM
export HF_HOME=/root/hf PYTHONUNBUFFERED=1
pkill -f "deploy/app.py" 2>/dev/null || true
sleep 1
nohup python deploy/app.py --ckpt "${CKPT:-/root/models/chat1_bf16}" \
  --library /root/data/exealm_library.jsonl.gz --device cuda --dtype "${DTYPE:-bf16}" --max_steps 1 \
  --reranker BAAI/bge-reranker-v2-m3 --topk 2 --host 0.0.0.0 --port 6006 --api_key "$(cat /root/api_key)" "$@" > /root/app.log 2>&1 &
echo "started pid $!"
