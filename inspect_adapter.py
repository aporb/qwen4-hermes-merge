#!/usr/bin/env python3
"""Inspect the adapter's tensor keys and prove the merge mapping before merging."""
import collections
import json
import re
from safetensors import safe_open

with safe_open("/work/adapter/adapter_model.safetensors", framework="pt") as f:
    ks = sorted(f.keys())
print(len(ks), "keys")
for k in ks[:6]:
    print("  ", k)

# PEFT writes either .lora_A.weight (this adapter) or .lora_A.default.weight. Accept both;
# a regex that matches nothing would silently emit an unmerged model.
pat = re.compile(r"^(.+?)\.lora_([AB])(?:\.default)?\.weight$")
bases = set()
unmatched = []
for k in ks:
    m = pat.match(k)
    if m:
        bases.add(m.group(1))
    else:
        unmatched.append(k)
print(len(bases), "distinct base tensors")
print("unmatched:", unmatched[:5])

layers = collections.Counter()
sufs = collections.Counter()
for b in sorted(bases):
    m = re.search(r"layers\.(\d+)\.", b)
    layers[int(m.group(1)) if m else -1] += 1
    sufs[b.split(".")[-2] + "." + b.split(".")[-1]] += 1
print("layers:", dict(sorted(layers.items())))
print("suffixes:", dict(sufs))

# stripped names, which is what must exist in the base
print("\nstripped sample:")
for b in sorted(bases)[:4]:
    print("  ", re.sub(r"^base_model\.model\.", "", b))

# shapes and dtypes
with safe_open("/work/adapter/adapter_model.safetensors", framework="pt") as f:
    for k in ks[:4]:
        t = f.get_tensor(k)
        print("  shape", tuple(t.shape), t.dtype, k)

# total delta params
tot = 0
with safe_open("/work/adapter/adapter_model.safetensors", framework="pt") as f:
    for k in ks:
        tot += f.get_tensor(k).numel()
print("total adapter params:", tot)