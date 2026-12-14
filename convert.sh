#!/usr/bin/env bash
# convert: merged BF16 -> NInfer v3 artifact, safetensors route, no llama.cpp.
# Recipe qwen3_8_flash_next: routed experts Q4 gate/up and Q5 down, shared expert, attention and
# Gated DeltaNet Q8, embedding Q8, head Q6. That is the 24 GB-card recipe; the _q8 variant writes
# 59.2 GB and does not fit a 3090.
set -uo pipefail
L=/work/convert.log
say(){ echo "=== $(date -u '+%FT%TZ') $*" | tee -a "$L"; }
export HF_HOME=/workspace/models

say "convert begin"
df -h /workspace | tail -1 | tee -a "$L"
mkdir -p /work/out

say "--- converter present?"
ls /work/ninfer-all/tools/convert/__main__.py >>"$L" 2>&1 || { say "converter MISSING"; exit 1; }

say "--- toolchain"
python3 - <<'PY' 2>&1 | tee -a "$L"
import torch, safetensors, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
PY

say "--- merged model present?"
du -sh /work/merged 2>/dev/null | tee -a "$L"
ls /work/merged/*.safetensors 2>/dev/null | wc -l | tee -a "$L"
cat /work/merged/merge-summary.json 2>/dev/null | tee -a "$L"

say "--- config architectures (the converter normalises Qwen4Moe -> Qwen4Exp internally)"
python3 -c "import json;c=json.load(open('/work/merged/config.json'));print('architectures',c.get('architectures'));print('model_type',c.get('model_type'));print('text_config arch',  (c.get('text_config') or {}).get('architectures'))" 2>&1 | tee -a "$L"

say "--- convert (text,mtp,ngram,vision from safetensors)"
cd /work/ninfer-all || exit 1
time python3 -m tools.convert \
  --model /work/merged \
  --recipe qwen3_8_flash_next \
  --components text,mtp,ngram,vision \
  --source ngram=/work/merged \
  --device cpu --rows-per-chunk 65536 \
  --name qwen4-35b-a3b-hermes-merged \
  --out /work/out/qwen4-35b-a3b-hermes-merged.ninfer 2>&1 | tee -a "$L"
RC=${PIPESTATUS[0]}
say "convert exit $RC"

if [ -f /work/out/qwen4-35b-a3b-hermes-merged.ninfer ]; then
  say "--- artifact written"
  ls -l /work/out/ | tee -a "$L"
  du -sh /work/out/*.ninfer | tee -a "$L"
  say "--- conversion report"
  ls /work/out/*.conversion.json 2>/dev/null | head -1 | xargs -r head -60 | tee -a "$L"
  say "--- inspect artifact"
  python3 -m tools.artifact.inspect --help >>"$L" 2>&1 || true
else
  say "ARTIFACT MISSING — convert failed, see log above"
fi

say "convert end"