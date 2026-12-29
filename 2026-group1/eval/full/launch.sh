#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")"
export ROOT_AW=${ROOT_AW:-$PWD/../official-20261211}
export APPWORLD_ROOT=${APPWORLD_ROOT:-$ROOT_AW/appworld-official-data}
export LITE=${LITE:-$PWD/../odyssey-1220/pkg/odyssey-lite}
export PYTHONPATH="$PWD/harness:$PWD/../odyssey-1220/env/lib/python3.12/site-packages"
export VLLM_USE_FLASHINFER_SAMPLER=0 MAX_JOBS=2
export PATH="$HOME/CobzaAgent/.venv/bin:/usr/local/cuda/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_RUST_FRONTEND=1
exec "$ROOT_AW/appworld-venv/bin/python" -B benchmark.py "$@"
