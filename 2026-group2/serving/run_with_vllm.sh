#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_FILE="${LOG_FILE:-$ROOT/traces/vllm_appworld_opt.log}"
PORT="${PORT:-8102}"
VLLM_PID=""

cleanup() {
  if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "=== Stopping vLLM (PID=$VLLM_PID) ==="
    kill -TERM "$VLLM_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$VLLM_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

mkdir -p "$ROOT/traces"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.38}" MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}" \
  "$ROOT/serving/start_optimized.sh" > "$LOG_FILE" 2>&1 &
VLLM_PID=$!

echo "Waiting for vLLM (PID=$VLLM_PID) on 127.0.0.1:${PORT}..."
python3 - "$PORT" "$VLLM_PID" << 'EOF'
import os, sys, time, urllib.request
port, pid = int(sys.argv[1]), int(sys.argv[2])
url = f"http://127.0.0.1:{port}/v1/models"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for i in range(180):
    try:
        os.kill(pid, 0)
    except OSError:
        print("vLLM exited unexpectedly!", file=sys.stderr)
        sys.exit(1)
    try:
        with opener.open(url, timeout=2) as r:
            if r.status == 200:
                print(f"vLLM ready after {i*2}s")
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2)
print("vLLM startup timeout", file=sys.stderr)
sys.exit(1)
EOF

echo "=== Peak memory snapshot ==="
free -h
ps -u "$USER" -o pid,rss,cmd | grep -E "vllm|EngineCore" | grep -v grep || true

echo "=== Running AppWorld 5 fixed tasks ==="
APPWORLD_ROOT="$ROOT/appworld_data" NO_PROXY="127.0.0.1,localhost,::1" \
  /home/group2/venvs/appworld/bin/python -u "$ROOT/eval/run_appworld.py" \
  --experiment-name "${EXPERIMENT_NAME:-group2_qwen38_27b_opt}" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen3.8-27b" \
  --max-steps "${MAX_STEPS:-35}"
