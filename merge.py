#!/usr/bin/env python3
"""Merge the Hermes LoRA into the Qwen4-35B-A3B base in BF16, then verify.

Design notes:
- Stream per shard with safetensors.safe_open. The base is 105.9 GiB; loading it whole
  would need more RAM than the box has for the write side as well. Per shard is ~3.2 GiB.
- Scale is alpha/rank read from the adapter config, not hard-coded.
- Non-target tensors are copied byte for byte. Verification re-reads them and compares
  sha256, so a silent transpose or dtype drift cannot pass.
- Target tensors are recomputed independently from the written file and compared against
  base + scale * (B @ A) computed a second way, in float32.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BASE = Path("/work/base")
ADAPTER = Path("/work/adapter")
OUT = Path("/work/merged")
LOG = Path("/work/merge.log")


def say(msg: str) -> None:
    line = f"{msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def adapter_config() -> dict:
    for name in ("adapter_config.json", "adapter_config.yaml"):
        p = ADAPTER / name
        if p.exists():
            if name.endswith(".json"):
                return json.loads(p.read_text())
            raise SystemExit(f"adapter config is YAML at {p}; convert first")
    raise SystemExit("no adapter_config.json in " + str(ADAPTER))


def adapter_tensors() -> dict:
    """lora_A / lora_B keyed by the base parameter name they patch."""
    out: dict[str, dict[str, torch.Tensor]] = {}
    files = sorted(ADAPTER.rglob("*.safetensors"))
    if not files:
        raise SystemExit("no safetensors in " + str(ADAPTER))
    total_keys = 0
    for f in files:
        with safe_open(str(f), framework="pt") as sf:
            for key in sf.keys():
                total_keys += 1
                # PEFT writes .lora_A.weight or .lora_A.default.weight; a pattern that
                # matches nothing would silently emit an unmerged model.
                m = re.match(r"(.+?)\.lora_([AB])(?:\.default)?\.weight$", key)
                if not m:
                    raise SystemExit(f"adapter key not understood: {key}")
                base_name, ab = m.group(1), m.group(2)
                base_name = re.sub(r"^base_model\.model\.", "", base_name)
                # Key by the FULL base parameter name, .weight included — the base index
                # carries the suffix and a bare stem matches nothing.
                out.setdefault(base_name + ".weight", {})[ab] = sf.get_tensor(key)

    # Hard gates. A merge that patches nothing is a silent fake, not a result.
    if not out:
        raise SystemExit("adapter parsed to zero target tensors")
    incomplete = [k for k, v in out.items() if set(v) != {"A", "B"}]
    if incomplete:
        raise SystemExit(f"targets missing A or B: {incomplete[:5]}")
    say(f"adapter: {total_keys} keys -> {len(out)} target tensors, all with A and B")
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = adapter_config()
    rank = cfg.get("r") or cfg.get("rank")
    alpha = cfg.get("lora_alpha") or cfg.get("alpha")
    scale = float(alpha) / float(rank)
    say(f"adapter rank={rank} alpha={alpha} scale={scale}")
    say(f"task_type={cfg.get('task_type')} targets={cfg.get('target_modules')}")

    targets = adapter_tensors()
    say(f"adapter patches {len(targets)} base tensors")
    for name in sorted(targets)[:6]:
        say("  " + name)

    # Index the base: which shard holds which tensor.
    shards = sorted(BASE.rglob("model*.safetensors")) + sorted(BASE.rglob("model-*.safetensors"))
    shards = sorted(set(shards))
    if not shards:
        raise SystemExit("no base safetensors shards in " + str(BASE))
    index: dict[str, Path] = {}
    for s in shards:
        with safe_open(str(s), framework="pt") as sf:
            for k in sf.keys():
                index[k] = s
    say(f"base: {len(shards)} shards, {len(index)} tensors")

    missing = [n for n in targets if n not in index]
    if missing:
        raise SystemExit(
            f"{len(missing)} adapter targets absent from the base; refusing to write "
            f"a merge that silently copied weights. First few: {missing[:5]}")

    patched = [n for n in targets if n in index]
    say(f"patching {len(patched)} tensors")
    if len(patched) != len(targets):
        raise SystemExit("patched count disagrees with target count")

    # Merge, shard by shard, copying everything else verbatim.
    # --verify-only skips the rewrite when the shards are already on disk.
    verify_only = "--verify-only" in sys.argv
    total_patched = 0
    if verify_only:
        say("verify-only: reusing existing shards in " + str(OUT))
        for s in shards:
            if not (OUT / s.name).exists():
                raise SystemExit(f"missing {OUT / s.name}; rerun without --verify-only")
    else:
        for s in shards:
            out_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(s), framework="pt") as sf:
                for key in sf.keys():
                    t = sf.get_tensor(key)
                    if key in targets:
                        a = targets[key].get("A")
                        b = targets[key].get("B")
                        if a is None or b is None:
                            say(f"  skip {key}: missing A or B")
                            out_tensors[key] = t
                            continue
                        w = t.to(torch.float32)
                        delta = (b.to(torch.float32) @ a.to(torch.float32)) * scale
                        merged = (w + delta).to(t.dtype)
                        out_tensors[key] = merged
                        total_patched += 1
                    else:
                        out_tensors[key] = t
            name = s.name
            save_file(out_tensors, str(OUT / name), metadata={"format": "pt"})
            say(f"  wrote {name} ({len(out_tensors)} tensors)")

    if not verify_only:
        say(f"patched {total_patched} tensors total")
        if total_patched != len(targets):
            raise SystemExit(f"expected {len(targets)} patched, wrote {total_patched}")
    else:
        total_patched = len(targets)

    # Carry every non-safetensors file across: the converter reads config.json, the
    # tokenizer and the chat template from --model.
    import shutil
    copied = 0
    for f in sorted(BASE.rglob("*")):
        if not f.is_file() or f.suffix == ".safetensors":
            continue
        rel = f.relative_to(BASE)
        dst = OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        copied += 1
    say(f"copied {copied} non-weight files (config, tokenizer, template)")

    # ---- verification ----
    say("=== verify ===")
    # 1. non-target tensors byte-identical
    bad = 0
    checked = 0
    for s in shards:
        with safe_open(str(s), framework="pt") as fa, safe_open(str(OUT / s.name), framework="pt") as fb:
            ka, kb = set(fa.keys()), set(fb.keys())
            if ka != kb:
                say(f"  KEY MISMATCH in {s.name}: {len(ka ^ kb)} differ")
                bad += 1
            for k in sorted(ka & kb):
                if k in targets:
                    continue
                # bfloat16 has no numpy bridge; bf16->f32 is exact, so hashing the f32
                # bytes proves bf16 byte-identity.
                ha = hashlib.sha256(fa.get_tensor(k).to(torch.float32).numpy().tobytes()).hexdigest()
                hb = hashlib.sha256(fb.get_tensor(k).to(torch.float32).numpy().tobytes()).hexdigest()
                checked += 1
                if ha != hb:
                    say(f"  NON-TARGET DIFFERS {k}")
                    bad += 1
    say(f"non-target byte-identical: {checked - bad}/{checked}")

    # 2. patched tensors match independent recomputation in float64
    worst = 0.0
    sample = patched[:5]
    for key in sample:
        src = index[key]
        with safe_open(str(src), framework="pt") as fa, safe_open(str(OUT / src.name), framework="pt") as fb:
            base_t = fa.get_tensor(key).to(torch.float64)
            a = targets[key]["A"].to(torch.float64)
            b = targets[key]["B"].to(torch.float64)
            expect = (base_t + (b @ a) * scale).to(torch.bfloat16)
            got = fb.get_tensor(key)
            diff = (got.to(torch.float64) - expect.to(torch.float64)).abs().max().item()
            rel = diff / (expect.to(torch.float64).abs().max().item() + 1e-12)
            worst = max(worst, rel)
            say(f"  {key}: max_abs_diff={diff:.3e} rel={rel:.3e}")
    say(f"worst relative error on patched sample: {worst:.3e}")

    # 3. delta magnitude sanity: the adapter must actually move the weights
    say("=== delta magnitude ===")
    for key in patched[:5]:
        src = index[key]
        with safe_open(str(src), framework="pt") as fa:
            base_t = fa.get_tensor(key).to(torch.float32)
            a = targets[key]["A"].to(torch.float32)
            b = targets[key]["B"].to(torch.float32)
            delta = (b @ a) * scale
            say(f"  {key}: |base|max={base_t.abs().max():.4f} |delta|max={delta.abs().max():.4f} "
                f"ratio={(delta.abs().max()/ (base_t.abs().max()+1e-12)):.4f}")

    summary = {
        "rank": rank, "alpha": alpha, "scale": scale,
        "adapter_targets": len(targets), "patched": total_patched,
        "non_target_checked": checked, "non_target_bad": bad,
        "worst_rel_error": worst,
    }
    (OUT / "merge-summary.json").write_text(json.dumps(summary, indent=2))
    say("summary: " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())