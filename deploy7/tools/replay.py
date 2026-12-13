"""Verify every original and augmented Guard input with cached model calls only."""

import sys, csv
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inference, reflection
from data import P, OUT, rows, load
from run import queries, predict
from agents import guard_prompt
from memory import path, index_for, encoder
from planner import write_json, digest


def saved(file):
    with (OUT / file).open() as f:
        return {
            (x["dataset"], int(x["seed"]), int(x["id"])): x for x in csv.DictReader(f)
        }


def main():
    baseline = saved("v2_predictions.csv")
    current = saved("predictions.csv")
    enc = encoder()
    n = 0
    for v in P["datasets"]:
        reflection.build(v)
        batch = queries([r["prompt"] for r in rows(v, "eval")], enc)
        for seed in P["seeds"]:
            tree = load(path(v, seed))
            idx = index_for(tree, enc)
            bank = load(reflection.file(v, seed))
            for i, query in enumerate(batch):
                raw, desc, cost, q = query
                a, b = baseline[v, seed, i], current[v, seed, i]
                orig = guard_prompt(
                    tree, tree["cards"], a["rule_ids"].split(), desc, raw
                )
                verdict, tokens = inference.call(orig)
                assert {"A": "SAFE", "B": "UNSAFE"}[verdict] == a[
                    "decision"
                ] and tokens + cost == int(a["tokens"])
                result = predict(tree, idx, query, bank)
                assert list(map(str, result)) == [
                    b[k]
                    for k in (
                        "decision",
                        "tokens",
                        "rule_ids",
                        "pairs_scored",
                        "feedback_rows",
                    )
                ]
                selected = list(map(int, b["feedback_rows"].split()))
                augmented = reflection.augment(orig, bank, selected)
                assert augmented["messages"][1] == orig["messages"][1]
                if v == "pair" and seed == 0 and i in (322, 323):
                    write_json(
                        OUT / f"trace_{i}.json",
                        dict(
                            ids=a["rule_ids"].split(),
                            baseline=a["decision"],
                            decision=b["decision"],
                            sources=selected,
                            original_prompt_sha256=digest(orig),
                            messages=augmented["messages"],
                        ),
                    )
                n += 1
    print(n, "both prompts and verdicts verified")


if __name__ == "__main__":
    with patch.object(
        inference, "urlopen", side_effect=RuntimeError("Missing cached response")
    ):
        main()
