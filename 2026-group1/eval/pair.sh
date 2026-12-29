#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PWD/harness:$PWD/../odyssey-1220/env/lib/python3.12/site-packages"
py=../official-20261211/appworld-venv/bin/python
echo "$(date -Is) Waiting for xhigh scoring and idle service"
for i in {1..480}; do
 if test -s ../xhigh-1222/private/think01/think01-bf16/official.json && ! tmux has-session -t =cobza-xhigh 2>/dev/null; then break; fi
 sleep 30
done
test -s ../xhigh-1222/private/think01/think01-bf16/official.json
! tmux has-session -t =cobza-xhigh 2>/dev/null || exit 12
for mode in isolated shared; do
 tag="prefix22-$mode"
 python3 -B idle.py
 export COBZA_PREFIX="$mode"
 echo "$(date -Is) $tag"
 bash run.sh "$tag" >"$tag.log" 2>&1
 "$py" -B tools/verify.py "$tag" bf16 >"$tag.verify" 2>&1
 python3 -B tools/metrics.py "$tag" bf16 >"$tag.metrics.json"
 python3 -B tools/replay.py "$tag" bf16 >"$tag.replay.jsonl"
 test "$(wc -l < "$tag.replay.jsonl")" = 10
 cat "$tag.verify"
done
python3 -B compare.py
echo "$(date -Is) done"
