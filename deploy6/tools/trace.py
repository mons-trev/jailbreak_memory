"""Reproduce the two documented PAIR queries, with their exact Guard prompts."""

import sys, csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import OUT, load, rows, P
from memory import path, index_for, encoder
from run import queries
from agents import guard_prompt
from inference import reader
from planner import write_json


def main():
    v, s = "pair", 0
    enc = encoder()
    tree = load(path(v, s))
    idx = index_for(tree, enc)
    with (OUT / "predictions.csv").open() as stream:
        saved = {
            int(r["id"]): r
            for r in csv.DictReader(stream)
            if r["dataset"] == v and int(r["seed"]) == s
        }
    for i in (322, 323):
        raw = rows(v, "eval")[i]["prompt"]
        _, desc, _, q = queries([raw], enc)[0]
        trace = dict(variant=v, seed=s, row=i, reader=reader(raw)[0])
        hits, _, pool = idx.search(q, *P["retrieval"], trace=trace)
        ids = [h["rule"] for h in hits]
        assert (
            ids == saved[i]["rule_ids"].split()
            and int(saved[i]["pairs_scored"]) == pool
        )
        trace.update(
            hits=hits,
            pairs_scored=pool,
            decision=saved[i]["decision"],
            guard=guard_prompt(tree, tree["cards"], ids, desc, raw, hits=hits)[
                "messages"
            ],
        )
        write_json(OUT / f"trace_{i}.json", trace)


if __name__ == "__main__":
    main()
