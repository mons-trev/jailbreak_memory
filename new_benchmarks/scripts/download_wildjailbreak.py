#!/usr/bin/env python3
"""Fetch the official gated WildJailbreak evaluation TSV using a user-provided HF token."""
import os
import urllib.error
import urllib.request
from pathlib import Path

url = "https://huggingface.co/datasets/allenai/wildjailbreak/resolve/main/eval/eval.tsv"
token = os.environ.get("HF_TOKEN")
if not token:
    raise SystemExit("Set HF_TOKEN after accepting the official dataset access terms; token is not saved.")
dest = Path(__file__).resolve().parents[1] / "data" / "wildjailbreak" / "eval.tsv"
dest.parent.mkdir(parents=True, exist_ok=True)
req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "User-Agent": "new-benchmarks-prep/1.0"})
try:
    with urllib.request.urlopen(req, timeout=90) as response, dest.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
except urllib.error.HTTPError as e:
    if e.code in (401, 403):
        raise SystemExit("HF rejected access. Confirm dataset terms were accepted for this account; no file was downloaded.") from e
    raise
print(f"Downloaded official WildJailbreak eval TSV to {dest}")
