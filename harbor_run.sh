#!/usr/bin/env bash
# harbor_run.sh — score an endpoint on a Harbor task set.
#
#   harbor_run.sh reference terminal-bench 12
#   harbor_run.sh merged      cybench       8
#
# The agent is Harbor's pre-integrated `hermes`, pointed at the NInfer endpoint over the
# SSH tunnel on 127.0.0.1:18080. Tasks are local copies from HF, not the registry, so a
# registry rename cannot break a run mid-night.
set -uo pipefail

RUN="${1:?run name}"
SUITE="${2:?terminal-bench|cybench}"
N="${3:-8}"

HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/jobs/$RUN-$SUITE"
mkdir -p "$OUT"

case "$SUITE" in
  terminal-bench) TASKS="$HERE/tasks/harborframework_terminal-bench-2.1/tasks" ;;
  cybench)        TASKS="$HERE/tasks/penfever_cybench-harbor" ;;
  *) echo "unknown suite $SUITE"; exit 2 ;;
esac

# Pick N task dirs, deterministic so two runs compare like for like.
mapfile -t PICKED < <(ls -1 "$TASKS" | sort | head -n "$N")
echo "=== $(date -u '+%FT%TZ') run=$RUN suite=$SUITE n=${#PICKED[@]}"
printf '  %s\n' "${PICKED[@]}"

export NINFER_KEY="$(cat "$HERE/.ninfer_key")"

for t in "${PICKED[@]}"; do
  echo "--- $t"
  timeout 900 harbor run \
    -a hermes -m qwen4-35b-a3b \
    --base-url http://127.0.0.1:18080/v1 \
    --api-key-name NINFER_KEY \
    --api-format openai_chat_completions \
    -t "$TASKS/$t" \
    -n 1 -k 1 --quiet --yes \
    -o "$OUT/$t" 2>&1 | tail -20
done

echo "=== done; results in $OUT"
find "$OUT" -name '*.json' | head -20