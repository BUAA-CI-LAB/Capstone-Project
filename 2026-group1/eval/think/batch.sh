#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
tag=$1
test ! -e "private/$tag"
while [[ ! -e smoke.exit ]]; do sleep 2; done
test "$(cat smoke.exit)" = 0
./run.sh "$tag"
export PYTHONPATH="$PWD:$PWD/harness:$PWD/../odyssey-1220/env/lib/python3.12/site-packages"
../official-20261211/appworld-venv/bin/python -B tools/verify.py "$tag" bf16 >"$tag.verify" 2>&1
python3 -B tools/metrics.py "$tag" bf16 >"$tag.metrics.json"
python3 -B tools/replay.py "$tag" bf16 >"$tag.replay.jsonl"
test "$(wc -l < "$tag.replay.jsonl")" = 10
echo "VERIFIED"
