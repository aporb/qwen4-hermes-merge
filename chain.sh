#!/usr/bin/env bash
# chain.sh — wait for the merge verify to finish, then convert.
set -uo pipefail
L=/work/chain.log
say(){ echo "=== $(date -u '+%FT%TZ') $*" | tee -a "$L"; }

say "chain start; waiting for merge.py to exit"
for i in $(seq 1 240); do
  if [ "$(pgrep -fc 'work/merge.py')" = "0" ]; then say "merge exited"; break; fi
  sleep 15
done

if [ ! -f /work/merged/merge-summary.json ]; then
  say "ABORT: no merge-summary.json — merge did not finish clean"
  tail -20 /work/verify.log | tee -a "$L"
  exit 1
fi
say "merge summary: $(cat /work/merged/merge-summary.json)"

say "launching convert"
bash /work/convert.sh
say "chain end rc=$?"