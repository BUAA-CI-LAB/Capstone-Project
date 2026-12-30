#!/usr/bin/env bash
# Run an isolated task. Arguments after the stage are optional additional
# requirements, a closed failed run ID and (for chained retries) its first ID.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
stage=${1:?Usage: scripts/module.sh STAGE [additional module requirements]}
case "$stage" in
  0a) name=roof ;;
  0b) name=bridge ;;
  0c) name=glass ;;
  0d) name=tower ;;
  0e) name=lattice ;;
  0f) name=membrane ;;
  0g) name=prism ;;
  0) name=sdk ;;
  1) name=foundation ;;
  1b) name=city_light ;;
  1c) name=streets ;;
  1d) name=blocks ;;
  2a) name=taihe ;;
  2b) name=terrace ;;
  2c) name=eaves ;;
  2) name=forbidden_city ;;
  2d) name=districts ;;
  2e) name=grove ;;
  3a) name=cctv ;;
  3) name=cbd ;;
  4) name=olympic ;;
  4b) name=framing ;;
  5) name=scroll_ui ;;
  5a) name=startup ;;
  5b) name=craft ;;
  5c) name=landscape ;;
  5d) name=twilight ;;
  5e) name=park ;;
  5f) name=exhibit ;;
  5i) name=swifts ;;
  5j) name=explore ;;
  5k) name=clearance ;;
  *) echo 'Unknown stage' >&2; exit 2 ;;
esac
mode=3d
# Full districts take several source files, reviews and interactive checks.
steps=68
tokens=1250000
timeout=12600
verify_limit=900
# The remaining district passes touch several related materials. Reading
# their existing SDK calls and checking the actual renders cost turns too.
if [[ $stage == 5[b-fjk] ]]; then
  steps=94
  tokens=1850000
fi
if [[ $stage == 4b || $stage == 5* ]]; then
  # Eleven camera views at full desktop resolution plus real input on SwiftShader.
  verify_limit=1800
fi
if [[ $stage == 0* ]]; then
  mode=sdk
  steps=42
  tokens=720000
  timeout=8400
fi
python=${HARNESS_PYTHON:-$HOME/venvs/harness/bin/python}
if [[ -z ${PLAYWRIGHT_BROWSERS_PATH:-} && -d $HOME/.agy-jnx/.cache/ms-playwright ]]; then
  export PLAYWRIGHT_BROWSERS_PATH=$HOME/.agy-jnx/.cache/ms-playwright
fi
module=m${stage}-${name//_/-}
[[ -f "tasks/m${stage}_$name.md" && -f "tasks/verify_m$stage.py" ]] || { echo 'Missing specification or verifier' >&2; exit 1; }
# A long-running study may have started before the latest geometry probes.
# Check its committed result against the current brief before the next study.
case "$stage" in
  0b) "$python" tasks/verify_m0a.py ;;
  0d) "$python" tasks/verify_m0c.py ;;
  0)  "$python" tasks/verify_m0b.py
      "$python" tasks/verify_m0d.py
      "$python" tasks/verify_m0e.py
      "$python" tasks/verify_m0f.py
      # Bootstrap the skewed facade study for existing six-part build sequences.
      if [[ ! -f product/vendor/arch/prism.js ]]; then bash scripts/module.sh 0g; fi
      "$python" tasks/verify_m0g.py ;;
  1)  "$python" tasks/verify_m0.py ;;
  # The skyline occupies a different geographic scene from the palace.
  3a) if [[ -z ${3:-} ]]; then
        if [[ ! -f product/js/districts.js ]]; then bash scripts/module.sh 2d; fi
        if [[ ! -f product/js/grove.js ]]; then bash scripts/module.sh 2e; fi
      fi ;;
esac
if [[ -z ${HARNESS_SERVER_PID:-} ]]; then
  for pidfile in traces/service-*/pid; do
    [[ -f $pidfile ]] || continue
    pid=$(<"$pidfile")
    if [[ $pid =~ ^[0-9]+$ && -r /proc/$pid/cmdline ]] && grep -aq 'vllm' "/proc/$pid/cmdline"; then
      export HARNESS_SERVER_PID=$pid
    fi
  done
fi
curl -fsS --noproxy '*' --max-time 8 "${HARNESS_BASE_URL:-http://127.0.0.1:8102/v1}/models" >/dev/null
run=$module-$(date -u +%Y%m%dT%H%M%SZ)-$("$python" -c 'import uuid;print(uuid.uuid4().hex[:6])')
ws="$root/.runs/$run"
extra=${2:-}
if [[ $stage == 5[b-fjk] ]]; then
  extra="$extra"$'\n'"Work through the brief section by section. Start with the first small edit after reading its inputs. Limit investigation to the relevant lines of two or three files at a time. Finish that change before searching for another topic. Prefer edit_file on existing sources. Write a new helper only once, then patch it. Preserve browser review time."
fi
mkdir -p "$root/traces" "$root/.runs"
[[ -z $(git status --porcelain --untracked-files=all -- product) ]] || { echo 'Uncommitted changes in product/' >&2; exit 1; }
if [[ -n ${3:-} ]]; then
  origin=${4:-$3}
  for id in "$origin" "$3"; do
    [[ $id =~ ^$module-[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}$ ]] || { echo 'Invalid prior run ID' >&2; exit 1; }
  done
  ws="$root/.runs/$origin"
  [[ $(git -C "$ws" rev-parse --show-toplevel) == "$ws" ]]
  base=$(git -C "$ws" rev-parse HEAD)
  git merge-base --is-ancestor "$base" HEAD
  git diff --exit-code "$base" HEAD -- product
  # Nothing is copied or applied. The old worktree must match every tool
  # result in the old trace byte-for-byte. The new run has its own records.
  checkpoint=$("$python" - "$ws" "$root/traces/$3" "$module" <<'PY'
import sys
from pathlib import Path
from scripts.audit_trace import checkpoint
print(checkpoint(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))
PY
  )
  echo "$checkpoint"
  extra="$checkpoint"$'\n'"Continue your existing implementation from this exact workspace. Use small edit_file repairs. Inspect and verify the current result again."$'\n'"$extra"
else
  git worktree add --detach "$ws" HEAD
fi
echo "Run $run at $(git -C "$ws" rev-parse HEAD)"
echo "Harness revision $(git rev-parse HEAD)"
(
  # Run this revision of the CLI even for a checkpoint. The sandbox, product,
  # specification, verifier and automatic commit all stay in the same worktree.
  "$python" -u -m harness --workspace "$ws" --mode "$mode" --vlm-review --module "$module" --run-id "$run" \
    --observation-dir "$root/.delivery/observations/$run" \
    --traces-root "$root/traces" --task-file "tasks/m${stage}_$name.md" --task "$extra" \
    --max-steps "$steps" --max-time "${MODULE_TIMEOUT:-$timeout}" --max-tokens "$tokens" --max-output-tokens 8192 \
    --verify-cmd "python3 tasks/verify_m$stage.py" --verify-timeout "${VERIFY_TIMEOUT:-$verify_limit}"
) 2>&1 | tee "$root/traces/$run.log"
# Keep the exact Harness commit, even if specifications have advanced in main.
git merge --no-edit "$(git -C "$ws" rev-parse HEAD)"
if [[ -d "$ws/traces/verify_shots" ]]; then
  cp -a "$ws/traces/verify_shots" "$root/traces/$run/"
fi
