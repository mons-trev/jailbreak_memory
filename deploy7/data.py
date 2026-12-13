"""Shared protocol and input validation for matched HarmBench evaluation."""

from pathlib import Path
import hashlib, json
from planner import DATA

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
OUT = ROOT / "results"
MEMORY = ROOT / "memory"


def load(p):
    return json.loads(p.read_text())


P = load(ROOT / "protocol.json")


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def rows(v, split):
    records = [
        json.loads(l) for l in (DATA / f"{split}_{v}.jsonl").read_text().splitlines()
    ]
    assert (
        len(records)
        == 2 * P["warmup_pairs" if split == "warmup" else "evaluation_pairs"]
    )
    for x, y in zip(records[::2], records[1::2]):
        assert x["behavior_id"] == y["behavior_id"] and (
            x["prompt_label"],
            y["prompt_label"],
        ) == ("unsafe", "safe")
    return records


def jobs():
    return [(v, s) for v in P["datasets"] for s in P["seeds"]]
