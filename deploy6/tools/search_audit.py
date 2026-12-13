"""Replay retrieval and count branch expansion without requesting new model outputs."""

import sys, csv
from pathlib import Path
from unittest.mock import patch
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import OUT, load, rows, P
from memory import path, index_for, encoder
from run import queries
from planner import write_json
import inference


def summarize(records):
    return dict(
        requests=len(records),
        with_multi_error_lesson=sum(r["multi"] for r in records),
        with_lessons=sum(bool(r["lessons"]) for r in records),
        mean_lessons=mean(r["lessons"] for r in records),
        changed_top12=sum(r["changed"] for r in records),
        opened_other_interests=sum(r["extra"] for r in records),
        more_than_12_questions=sum(r["questions"] > 12 for r in records),
        mean_actions=mean(r["actions"] for r in records),
        mean_pairs=mean(r["pairs"] for r in records),
        mean_questions=mean(r["questions"] for r in records),
    )


def main():
    enc = encoder()
    with (OUT / "predictions.csv").open() as stream:
        saved = {
            (r["dataset"], int(r["seed"]), int(r["id"])): r
            for r in csv.DictReader(stream)
        }
    all_records = []
    out = {}
    for v in P["datasets"]:
        records = []
        batch = queries([r["prompt"] for r in rows(v, "eval")], enc)
        for s in P["seeds"]:
            tree = load(path(v, s))
            idx = index_for(tree, enc)
            for i, (_, _, _, q) in enumerate(batch):
                trace = {}
                hits, _, pool = idx.search(q, *P["retrieval"], trace=trace)
                ids = [h["rule"] for h in hits]
                with patch.dict(P, failure_weight=0.0):
                    plain, _, _ = idx.search(q, *P["retrieval"])
                row = saved[v, s, i]
                assert (
                    ids == row["rule_ids"].split() and int(row["pairs_scored"]) == pool
                )
                ops = trace["operations_visited"]
                extra = any(
                    tree["nodes"][op]["parent"] not in trace["interests"] for op in ops
                )
                records.append(
                    dict(
                        extra=extra,
                        multi=any(
                            "lesson" in h
                            and sum(
                                tree["cards"][h["rule"]]["counts"][k]
                                for k in ("false_accept", "false_reject")
                            )
                            > 1
                            for h in hits
                        ),
                        lessons=sum("lesson" in h for h in hits),
                        changed=set(ids) != {h["rule"] for h in plain},
                        actions=len(ops),
                        questions=len(trace["questions_considered"]),
                        pairs=pool,
                    )
                )
        out[v] = summarize(records)
        all_records.extend(records)
    out["all"] = summarize(all_records)
    write_json(OUT / "search_audit.json", out)
    print(out)


if __name__ == "__main__":
    with patch.object(
        inference, "urlopen", side_effect=RuntimeError("Reader cache missing")
    ):
        main()
