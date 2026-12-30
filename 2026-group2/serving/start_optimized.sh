#!/usr/bin/env bash
set -euo pipefail

# Optimized vLLM launch script for Group 2 (only enables prefix caching vs baseline)
VENV="${VENV:-/home/group2/venvs/vllm}"
MODEL_PATH="${MODEL_PATH:-/srv/spark/models/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/017b9c7af6b5689d5dd426a76e0bc077eb5ca20a}"
SERVED_NAME="${SERVED_NAME:-qwen3.8-27b}"
PORT="${PORT:-8102}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.38}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"

echo "=== Memory status before launch ==="
free -h
if ss -tln | grep -q ":${PORT} "; then
  echo "Error: port ${PORT} is already in use." >&2
  exit 1
fi

export PATH="$VENV/bin:$PATH"
export NO_PROXY="127.0.0.1,localhost,::1"
export no_proxy="$NO_PROXY"

exec "$VENV/bin/vllm" serve "$MODEL_PATH" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --enable-prefix-caching
