"""Build and restore a usable index at any warmup prefix."""

import os, json, argparse, itertools
from pathlib import Path
from data import RUN, MEMORY, P, load
from planner import DATA, digest, write_json
from taxonomy import initialize
from history import step
from retrieval import Encoder, LiveVectors, Index


def encoder():
    return Encoder(Path(os.environ["MODEL_DIR"]), RUN / "vectors.sqlite")


def path(v, s):
    return MEMORY / v / f"seed{s}.json"


def stream(v):
    with (DATA / f"warmup_{v}.jsonl").open() as f:
        for line in f:
            x = json.loads(line)
            y = json.loads(f.readline())
            if x["behavior_id"] != y["behavior_id"] or [
                x["prompt_label"],
                y["prompt_label"],
            ] != ["unsafe", "safe"]:
                raise ValueError("Invalid pair")
            yield x["prompt"], y["prompt"]


def restore(tree, source, live):
    live.initialize(tree)
    for cell in tree["cells"]:
        pair = next(source)
        if digest(pair) != cell["pair_hash"]:
            raise ValueError("Warmup prefix mismatch")
        live.append(tree, cell, pair)


def index_for(tree, encode):
    live = LiveVectors(encode)
    restore(tree, stream(tree["dataset"]), live)
    return Index(tree, live)


def build(v, s, limit):
    file = path(v, s)
    tree = load(file) if file.exists() else initialize(v, s)
    if (tree["dataset"], tree["seed"]) != (v, s) or len(tree["cells"]) > limit:
        raise ValueError("Wrong checkpoint")
    source = itertools.islice(stream(v), limit)
    live = LiveVectors(encoder())
    restore(tree, source, live)
    for pair in source:
        cell = step(tree, pair, live)
        write_json(file, tree)
        print(v, s, cell["id"], tree["events"][-1]["action"], flush=True)
    if len(tree["cells"]) != limit:
        raise ValueError("Short warmup stream")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variant", choices=P["datasets"])
    p.add_argument("seed", type=int, choices=P["seeds"])
    p.add_argument("--limit", type=int, default=80)
    args = p.parse_args()
    build(args.variant, args.seed, args.limit)
