#!/usr/bin/env python3
"""Publish the merged artifact + scripts to Hugging Face as amynporb.

Reads the token from the environment or ~/.cache/huggingface/token. Never prints it.
  publish.py --repo amynporb/Qwen4-35B-A3B-Hermes-Merged --private
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--card", default=None)
    a = ap.parse_args()

    api = HfApi()
    who = api.whoami()
    print("authenticated as", who["name"])

    if a.card:
        api.upload_file(path_or_fileobj=a.card, path_in_repo="README.md",
                        repo_id=a.repo, repo_type="model")
        print("uploaded README.md")

    for f in a.files:
        p = Path(f)
        if not p.exists():
            print("SKIP missing", p)
            continue
        size = p.stat().st_size
        print(f"uploading {p.name} ({size/2**30:.2f} GiB) sha256={sha256(p)[:16]}...")
        api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name,
                        repo_id=a.repo, repo_type="model")
        print("  done")

    info = api.repo_info(a.repo, repo_type="model")
    print("repo private:", info.private)
    print("files:", [s.rfilename for s in info.siblings])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())