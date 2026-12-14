#!/usr/bin/env bash
# serve-merged.sh — serve the merged .ninfer on the box's GPU.
# The API key is read from /work/.key and never printed.
set -uo pipefail
NINFER=/workspace/ninfer/ninfer-linux-x64-cuda12.9-sm60-61-70-75-80-86-89-dd39eebaf803/ninfer-serve
ART=${1:-/work/out/qwen4-35b-a3b-hermes-merged.ninfer}
PORT=${2:-8080}
LOG=/workspace/server-merged.log

pkill -f ninfer-serve 2>/dev/null || true
sleep 5

setsid "$NINFER" "$ART" \
  --model-id qwen4-35b-a3b \
  --host 0.0.0.0 --port "$PORT" \
  --max-context 262144 \
  --kv-dtype int8 \
  --max-concurrency 2 \
  --vision --vision-residency overlay \
  --expert-residency host \
  --experts-per-token 16 --expert-token-alpha \
  --api-key "$(cat /work/.key)" \
  > "$LOG" 2>&1 < /dev/null &

echo "launched pid $!; log $LOG"