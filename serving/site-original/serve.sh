#!/usr/bin/env bash
set -eu
case "${1:-}" in
  off) cache_flag=--no-enable-prefix-caching ;;
  on) cache_flag=--enable-prefix-caching ;;
  *) printf 'Usage: %s on|off\n' "$0" >&2; exit 2 ;;
esac
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_RUST_FRONTEND=1
vllm=/home/group1/CobzaAgent/.venv/bin/vllm
model=/home/group1/CobzaAgent/models/Qwen/Qwen3.8-27B
exec "$vllm" serve "$model" \
  --host 127.0.0.1 --port 8101 --served-model-name Qwen3.8-27B \
  --dtype bfloat16 --kv-cache-memory-bytes 8589934592 --max-model-len 32768 \
  --max-num-seqs 1 --enforce-eager --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 "$cache_flag"