#!/bin/bash
set -eu
tag=$1
while [[ ! -e $tag.exit ]]; do
  for run in private/"$tag"/"$tag"-*; do
    if [[ -f $run/service.log && ! -f $run/official.json ]]; then
      pid=$(grep -oE 'EngineCore pid=[0-9]+' "$run/service.log" |head -1|cut -d= -f2)
      if [[ -n "$pid" && -r /proc/$pid/status ]]; then
        mem=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -v p="$pid" '$1==p","{print $2}')
        if [[ -n "$mem" ]]; then echo "$(date +%s.%N),$pid,$mem" >> "$run/memory.csv";fi
      fi
    fi
  done
  sleep 0.5
done
