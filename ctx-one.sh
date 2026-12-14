#!/usr/bin/env bash
# ctx-one.sh <CTX> — serve the merged artifact at one context, report up or fail.
CTX="${1:?context}"
N=/workspace/ninfer/ninfer-linux-x64-cuda12.9-sm60-61-70-75-80-86-89-dd39eebaf803/ninfer-serve
ART=/work/out/qwen4-35b-a3b-hermes-merged.ninfer
KEY=$(sed -n 1p /work/.key)
LOG=/workspace/server-merged.log

for p in $(pgrep -f "ninfer-serve" 2>/dev/null); do kill "$p" 2>/dev/null; done
sleep 5
: > "$LOG"

setsid "$N" "$ART" --model-id qwen4-35b-a3b --host 0.0.0.0 --port 8080 \
  --max-context "$CTX" --kv-dtype int8 --max-concurrency 2 \
  --vision --vision-residency overlay \
  --experts-per-token 16 --expert-token-alpha \
  --api-key "$KEY" >> "$LOG" 2>&1 < /dev/null &

for i in $(seq 1 30); do
  sleep 5
  code=$(curl -s -m 8 -H "Authorization: Bearer $KEY" http://127.0.0.1:8080/v1/models -o /dev/null -w "%{http_code}")
  if [ "$code" = "200" ]; then
    echo "ctx=$CTX conc=2 -> UP ($(nvidia-smi --query-gpu=memory.used --format=csv,noheader))"
    exit 0
  fi
  if grep -q "ERROR" "$LOG" 2>/dev/null; then
    echo "ctx=$CTX conc=2 -> FAIL: $(grep -m1 ERROR "$LOG" | cut -c1-130)"
    exit 0
  fi
done
echo "ctx=$CTX conc=2 -> TIMEOUT"