#!/bin/bash
# Start the ExeaLM demo. Settings come from the environment (defaults in brackets):
#   EXEALM_CKPT     the model folder [/models/exealm-3b-demo]
#   EXEALM_LIBRARY  the library file [/data/exealm_library.jsonl.gz]; empty for no library
#   EXEALM_DEVICE   cuda, mps or cpu [auto]
#   EXEALM_DTYPE    fp32, bf16 or fp16 [fp32]
#   EXEALM_HOST     [127.0.0.1]; 0.0.0.0 only behind a firewall or inside a container
#   EXEALM_PORT     [8080]
#   EXEALM_API_KEY  required on /v1 (Heliod, other clients); the web page does not need it
# Extra arguments go to deploy/app.py (python deploy/app.py --help).
set -euo pipefail
cd "$(dirname "$0")/.."
LIB=${EXEALM_LIBRARY-/data/exealm_library.jsonl.gz}
exec python deploy/app.py --ckpt "${EXEALM_CKPT:-/models/exealm-3b-demo}" ${LIB:+--library "$LIB"} \
  --device "${EXEALM_DEVICE:-auto}" --dtype "${EXEALM_DTYPE:-fp32}" --host "${EXEALM_HOST:-127.0.0.1}" \
  --port "${EXEALM_PORT:-8080}" "$@"
