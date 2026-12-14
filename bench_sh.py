#!/usr/bin/env python3
"""bench_sh.py — drive the benchmark through a bash/curl one-liner per prompt.

The Python HTTP clients and even Python-invoked curl intermittently 401 against this
NInfer server with a key that plain bash curl accepts every time. This wrapper shells
out to `bash -c` with a single curl invocation, which is the transport that is proven.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

TEMPLATE = """#!/usr/bin/env bash
K=$(cat "$1")
exec curl -sS -m "$2" -X POST "$3" \\
  -H "Authorization: Bearer $K" \\
  -H "Content-Type: application/json" \\
  --data-binary "@$4"
"""


def run(url: str, key_file: str, payload_path: str, timeout: int) -> dict:
    script = Path("/tmp/bench_curl.sh")
    script.write_text(TEMPLATE)
    script.chmod(0o755)
    p = subprocess.run(
        ["bash", str(script), key_file, str(timeout), url, payload_path],
        capture_output=True, text=True, timeout=timeout + 30)
    if p.returncode != 0:
        return {"error": f"rc={p.returncode}: {p.stderr[:200]}"}
    try:
        return json.loads(p.stdout)
    except Exception as e:
        return {"error": f"bad json: {e}: {p.stdout[:160]}"}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--key-file", default="/work/.key")
    ap.add_argument("--prompts", default="/work/prompts.json")
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--only", default=None)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", default=None)
    ap.add_argument("--system", default=None, help="optional system prompt file")
    a = ap.parse_args()

    prompts = json.loads(Path(a.prompts).read_text())
    if a.only:
        want = {x.strip() for x in a.only.split(",")}
        prompts = [p for p in prompts if p["id"] in want]

    out = Path(a.out) if a.out else Path("bench-%s.jsonl" % a.run)
    tmp = Path("/tmp/bench_payload.json")

    rows = []
    for p in prompts:
        msgs = []
        if a.system:
            msgs.append({"role": "system", "content": Path(a.system).read_text()})
        msgs.append({"role": "user", "content": p["prompt"]})
        payload = {"model": a.model, "messages": msgs, "max_tokens": a.max_tokens}
        tmp.write_text(json.dumps(payload))

        t0 = time.time()
        body = run(a.url, a.key_file, str(tmp), 900)
        wall = time.time() - t0

        msg = (body.get("choices") or [{}])[0].get("message") or {}
        timings = body.get("timings") or {}
        row = {
            "run": a.run, "id": p["id"], "kind": p.get("kind"),
            "wall_s": round(wall, 2),
            "content_chars": len(msg.get("content") or ""),
            "reasoning_chars": len(msg.get("reasoning_content") or ""),
            "prompt_tokens": timings.get("prompt_n"),
            "predicted_tokens": timings.get("predicted_n"),
            "tok_per_s": timings.get("predicted_per_second"),
            "draft_n": timings.get("draft_n"),
            "draft_accepted": timings.get("draft_n_accepted"),
            "finish": (body.get("choices") or [{}])[0].get("finish_reason"),
            "error": body.get("error"),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        rows.append(row)
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        tps = row["tok_per_s"]
        print(f"{row['id']:<16} {row['wall_s']:>7.2f}s  {str(row['predicted_tokens']):>6} tok  "
              f"{str(round(tps,1) if tps else 0):>7} tok/s  "
              f"draft {row['draft_accepted']}/{row['draft_n']}  {row['error'] or ''}")

    ok = [r for r in rows if not r["error"]]
    if ok:
        print(f"\n{len(ok)}/{len(rows)} ok; mean "
              f"{sum(r['tok_per_s'] or 0 for r in ok)/len(ok):.1f} tok/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())