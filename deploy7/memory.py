"""Compile one Writer rule per decision question from the warmup split only."""

import argparse
import os
from pathlib import Path
from data import RUN, MEMORY, jobs, rows, load
from inference import call, parallel
from planner import read_warmup, digest, write_json
from agents import write_cards
from retrieval import Encoder, Index


def encoder():
    return Encoder(Path(os.environ["MODEL_DIR"]), RUN / "vectors.sqlite")


def index_for(tree, encode):
    variant = tree["dataset"]
    if digest(read_warmup(variant)) != tree["audit"]["warmup_text_sha256"]:
        raise ValueError("Warmup mismatch")
    return Index(tree, rows(variant, "warmup"), encode)


def path(v, s):
    return MEMORY / v / f"seed{s}.json"


def compile_memory(v, s, encode):
    folder = RUN / "build" / v / f"seed{s}"
    original = load(folder / "tree.json")
    tree = {k: original[k] for k in ("dataset", "seed", "nodes", "cells", "audit")}
    tree["catalogue"] = load(folder / "catalogue.json")["axes"]
    observations = load(folder / "proposals.json")["rows"]
    tree["cards"] = write_cards(
        call, index_for(tree, encode), tree["cells"], observations, parallel
    )
    assert set(tree["cards"]) == {
        k for k, n in tree["nodes"].items() if n["level"] == 3
    }
    dest = path(v, s)
    dest.parent.mkdir(exist_ok=True, parents=True)
    write_json(dest, tree)
    print(v, s, "rules", len(tree["cards"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ready-only", action="store_true", help="Compile only completed Planner jobs"
    )
    a = parser.parse_args()
    enc = encoder()
    for v, s in jobs():
        if path(v, s).exists():
            continue
        if a.ready_only and not (RUN / "build" / v / f"seed{s}/tree.json").exists():
            continue
        compile_memory(v, s, enc)
