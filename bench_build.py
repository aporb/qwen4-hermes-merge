#!/usr/bin/env python3
"""bench_build.py — score an OpenAI-compatible endpoint on the fixed prompt set.

Reads prompts from a JSON file, runs each prompt, records tokens, wall time and
the server's own timings. Writes JSONL. Never prints the API key.

  bench_build.py --url http://127.0.0.1:18080/v1 --key-file .ninfer_key \
      --prompts prompts.json --run reference-iq3s
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def post(url: str, key: str, payload: dict, timeout: int = 900, tries: int = 4):
    """POST via curl. urllib/http.client/requests all get 401 from this server with a
    key that curl accepts, so curl is the transport of record here. The server also
    returns transient 401s for a key that is otherwise valid, so retry on 401."""
    import subprocess, tempfile
    last = None
    for i in range(tries):
        # A payload on stdin via --data-binary @- intermittently 401s from this server;
        # the same bytes in a file do not. File is the transport of record.
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            tf.write(json.dumps(payload))
            path = tf.name
        try:
            p = subprocess.run(
                ["curl", "-sS", "-m", str(timeout), "-X", "POST", url,
                 "-H", "Authorization: ***" + key,
                 "-H", "Content-Type: application/json",
                 "--data-binary", "@" + path],
                capture_output=True)
        finally:
            Path(path).unlink(missing_ok=True)
        if p.returncode != 0:
            last = {"error": f"curl rc={p.returncode}: {p.stderr[:200].decode(errors='replace')}"}
        else:
            try:
                body = json.loads(p.stdout.decode())
            except Exception as e:
                last = {"error": f"bad json: {e}"}
                body = None
            if body is not None:
                if isinstance(body, dict) and body.get("error", {}).get("code") == "invalid_api_key":
                    last = {"error": "transient 401"}
                    time.sleep(2.0 * (i + 1))
                    continue
                return body, time.time()
        time.sleep(2.0 * (i + 1))
    return last or {"error": "unknown"}, time.time()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--key-file", default=".ninfer_key")
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--only", default=None, help="comma-separated prompt ids")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    key = Path(a.key_file).read_text().strip()
    prompts = json.loads(Path(a.prompts).read_text())
    if a.only:
        want = {x.strip() for x in a.only.split(",")}
        prompts = [p for p in prompts if p["id"] in want]

    out = Path(a.out) if a.out else Path("bench-%s.jsonl" % a.run)
    rows = []
    for p in prompts:
        payload = {
            "model": a.model,
            "messages": [{"role": "user", "content": p["prompt"]}],
            "max_tokens": a.max_tokens,
        }
        try:
            t0 = time.time()
            body, _ = post(a.url, key, payload)
            wall = time.time() - t0
        except urllib.error.HTTPError as e:
            body = {"error": f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}"}
            wall = 0.0
        except Exception as e:
            body = {"error": f"{type(e).__name__}: {e}"}
            wall = 0.0

        msg = (body.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        timings = body.get("timings") or {}
        row = {
            "run": a.run, "id": p["id"], "kind": p.get("kind"),
            "wall_s": round(wall, 2),
            "content_chars": len(content),
            "reasoning_chars": len(reasoning),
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
        print(f"{row['id']:<16} {row['wall_s']:>7.2f}s  "
              f"{str(row['predicted_tokens']):>6} tok  "
              f"{str(round(row['tok_per_s'] or 0,1)):>6} tok/s  "
              f"draft {row['draft_accepted']}/{row['draft_n']}  "
              f"{row['error'] or ''}")

    ok = [r for r in rows if not r["error"]]
    if ok:
        tp = sum(r["tok_per_s"] or 0 for r in ok) / len(ok)
        print(f"\n{len(ok)}/{len(rows)} ok; mean {tp:.1f} tok/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())