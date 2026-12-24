#!/usr/bin/env bash
# Usage: scripts/serve.sh <gpu> <port>
set -euo pipefail
cd "$(dirname "$0")/.."
[ ! -f env.local.sh ] || source env.local.sh
source .venv/bin/activate
set -a; [ ! -f .env ] || source .env; set +a
export HF_HUB_OFFLINE=1
# VLLM_SRC=<clone> runs the patched source tree (C3) without touching the installed package.
if [ -n "${VLLM_SRC:-}" ]; then export PYTHONPATH="$VLLM_SRC${PYTHONPATH:+:$PYTHONPATH}"; fi
export CUDA_VISIBLE_DEVICES=${1:-0}
PORT=${2:-8000}
mkdir -p logs
VLLM_SERVER_DEV_MODE=1 exec vllm serve meta-llama/Meta-Llama-3-8B-Instruct \
  --port "$PORT" \
  --enable-prefix-caching --block-size 16 \
  --gpu-memory-utilization 0.90 --max-model-len 8192 \
  --enable-prompt-tokens-details --enable-per-request-metrics \
  --seed 0 ${VLLM_EXTRA:-} 2>&1 | tee "logs/vllm_gpu${CUDA_VISIBLE_DEVICES}${VLLM_SRC:+_patched}_$(date +%Y%m%d_%H%M%S).log"
