#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")"
[[ "$1" =~ ^[a-z][a-z0-9-]{1,36}$ ]]
test ! -e "private/$1"
test ! -e "$1.exit"
bash tools/monitor.sh "$1" &
watcher=$!
trap 'kill "$watcher" 2>/dev/null || true' EXIT
rc=0
bash launch.sh "$@" || rc=$?
echo "$rc" >"$1.exit"
exit "$rc"
