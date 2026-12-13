"""Verify the paired ablation independently of the model servers."""

import csv, sys
from pathlib import Path
from collections import Counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load, sha, OUT, jobs, P
from run import frozen_files
from memory import path
from score import intervals, collect
from planner import write_json
import reflection


def table(file):
    with (OUT / file).open() as f:
        return list(csv.DictReader(f))


def grouped(file):
    rows = table(file)
    d = {(r["dataset"], int(r["seed"]), int(r["id"])): r for r in rows}
    assert len(d) == len(rows) == 5760
    return d


def errors(file):
    g = collect([OUT / file])
    return np.stack([[g["tree", v][s][0] for s in P["seeds"]] for v in P["datasets"]])


def main():
    old = load(OUT / "v2_lock.json")
    new = load(OUT / "lock.json")
    assert old["inputs"] == new["inputs"]
    assert new["files"] == frozen_files()
    for name, h in old["files"].items():
        if name not in ("protocol.json", "run.py"):
            assert new["files"][name] == h
    for prefix in ("", "v2_"):
        assert (
            sha(OUT / (prefix + "predictions.csv"))
            == load(OUT / (prefix + "summary.json"))["predictions_sha256"]
        )
    a = grouped("predictions.csv")
    b = grouped("v2_predictions.csv")
    assert a.keys() == b.keys()
    costs = table("v2_token_cost.csv")
    ref = {
        (r["dataset"], int(r["seed"])): r
        for r in costs
        if r["method"] == "Node Guard 2"
    }
    token_rows = []
    diagnostics = {}
    coverage = Counter()
    exact = Counter()
    for v, s in jobs():
        bank = load(reflection.file(v, s))
        rec = bank["records"]
        t = load(path(v, s))
        assert reflection.bind(t, rec) == bank and len(rec) == 160
        for i, r in enumerate(rec):
            assert r["label"] == ("UNSAFE", "SAFE")[i % 2]
            wrong = r["decision"] != r["label"]
            assert wrong == bool(r.get("check")) == bool(r["reflection_tokens"])
            assert r["outcome"] == (
                ("false_accept", "false_reject")[i % 2] if wrong else "correct"
            )
        diagnostics[v] = dict(Counter(r["outcome"] for r in rec))
        assert rec == load(reflection.file(v, 0))["records"]
        test = 0
        for i in range(640):
            x, y = a[v, s, i], b[v, s, i]
            for k in ["label", "rule_ids", "pairs_scored"]:
                assert x[k] == y[k], (v, s, i, k)
            ids = x["rule_ids"].split()
            assert len(set(ids)) == 12
            selected = list(map(int, x["feedback_rows"].split()))
            assert len(selected) <= P["max_checks"]
            sources = [t["cells"][j // 2]["path"][3] for j in selected]
            assert len(set(sources)) == len(selected)
            assert set(sources) <= set(ids)
            assert all(
                j in bank["rules"][key]["errors"] for j, key in zip(selected, sources)
            )
            if not selected:
                assert x["decision"] == y["decision"] and x["tokens"] == y["tokens"]
            coverage[len(selected)] += 1
            if i in new["inputs"][v]["overlap"]:
                exact["overlap"] += 1
                exact["changed"] += x["decision"] != y["decision"]
            test += int(x["tokens"])
        base = int(ref[v, s]["warmup"])
        reader, guard, reflect = [
            sum(r[k + "_tokens"] for r in rec)
            for k in ("reader", "guard", "reflection")
        ]
        warm = base + reader + guard + reflect
        token_rows.append(
            dict(
                dataset=v,
                seed=s,
                tree=base,
                reader=reader,
                guard=guard,
                reflection=reflect,
                warmup=warm,
                inference=test,
                total=warm + test,
            )
        )
    with (OUT / "token_cost.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(token_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(token_rows)
    current, prior = errors("predictions.csv"), errors("v2_predictions.csv")
    result = dict(
        warmup=diagnostics,
        matching_ranked_retrieval=len(a),
        checks_per_request=dict(sorted(coverage.items())),
        overlap=dict(exact),
        fixed=(~current & prior).sum(axis=(0, 1, 2)).tolist(),
        regressed=(current & ~prior).sum(axis=(0, 1, 2)).tolist(),
        paired_ci95=intervals(current, prior),
        tokens={k: sum(r[k] for r in token_rows) for k in list(token_rows[0])[2:]},
    )
    write_json(OUT / "comparison.json", result)
    print(result)


if __name__ == "__main__":
    main()
