"""Offline upper levels and post-verdict assignment, isolated from retrieval."""

from pathlib import Path
import json
from planner import digest, empty

ROOT = Path(__file__).resolve().parent / "taxonomy"


def path(v, s):
    return ROOT / v / f"seed{s}.json"


def initialize(v, s):
    spec = json.loads(path(v, s).read_text())
    assert (spec["dataset"], spec["seed"]) == (v, s)
    tree = empty(v, s)
    tree["nodes"] = spec["nodes"]
    tree["initial_cost"] = spec["cost"]
    return tree


def route(tree, pair):
    # Called only after both Guard decisions and any reflections.
    spec = json.loads(path(tree["dataset"], tree["seed"]).read_text())
    row = spec["routes"][len(tree["cells"])]
    if digest(pair) != row["pair_hash"]:
        raise ValueError("Pair differs from offline warmup")
    return row["path"]
