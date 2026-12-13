"""Paired comparison with the previous sequential taxonomy and logical input counts."""

import csv, sys
from collections import Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import OUT, load, jobs, sha, P
from score import collect, intervals, measures
from planner import write_json
from memory import path


def table(filename):
    with (OUT / filename).open() as f:
        return list(csv.DictReader(f))


def errors(filename):
    groups = collect([OUT / filename])
    return np.stack(
        [[groups["tree", v][s][0] for s in P["seeds"]] for v in P["datasets"]]
    )


def main():
    assert load(OUT / "v5_lock.json")["inputs"] == load(OUT / "lock.json")["inputs"]
    a, b = errors("predictions.csv"), errors("v5_predictions.csv")
    assert load(OUT / "v2_lock.json")["inputs"] == load(OUT / "lock.json")["inputs"]
    assert (
        sha(OUT / "v2_predictions.csv")
        == load(OUT / "v2_summary.json")["predictions_sha256"]
    )
    catalogue = errors("v2_predictions.csv")
    costs = []
    for name, file, summary, err in [
        ("online", "v5_predictions.csv", "v5_summary.json", b),
        ("offline", "predictions.csv", "summary.json", a),
    ]:
        info = load(OUT / summary)
        assert sha(OUT / file) == info["predictions_sha256"]
        np.testing.assert_allclose(
            measures(err).mean(axis=(0, 1)),
            [info["tree"]["macro"][k] for k in ("asr", "frr", "f1")],
        )
        tokens = Counter()
        for r in table(file):
            tokens[r["dataset"], int(r["seed"])] += int(r["tokens"])
        warm = {
            (r["dataset"], int(r["seed"])): int(r["warmup"])
            for r in table("v5_token_cost.csv")
            if r["method"] == "pooled"
        }
        for v, s in jobs():
            build = (
                warm[v, s]
                if name == "online"
                else sum(load(path(v, s))["initial_cost"].values())
                + sum(e["input_tokens"] for e in load(path(v, s))["events"])
            )
            test = tokens[v, s]
            costs.append(
                dict(
                    method=name,
                    dataset=v,
                    seed=s,
                    warmup=build,
                    inference=test,
                    total=build + test,
                )
            )
    for r in table("v5_token_cost.csv"):
        if r["method"] != "Membrane":
            continue
        costs.append({k: r[k] for k in costs[0]})
    for r in table("v2_token_cost.csv"):
        if r["method"] == "Node Guard 2":
            costs.append({k: r[k] for k in costs[0]})
    with (OUT / "token_cost.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(costs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(costs)
    warmup = {}
    for v, s in jobs():
        t = load(path(v, s))
        outcomes = Counter(r["outcome"] for c in t["cells"] for r in c["history"])
        unique = {(t["nodes"][k]["parent"], t["nodes"][k]["label"]) for k in t["cards"]}
        prior = {}
        changes = Counter()
        for event, cell in zip(t["events"], t["cells"]):
            key = cell["path"][3]
            card = event["card"]
            if key in prior:
                before = prior[key]
                changes["rule_text_changed"] += int(
                    any(card[k] != before[k] for k in ["path", "block", "allow"])
                )
                wrong = any("check" in r for r in cell["history"])
                if wrong and before["lesson"]:
                    changes["updated_lesson"] += 1
                    changes["lesson_text_changed"] += int(
                        card["lesson"] != before["lesson"]
                    )
            prior[key] = card
        assert prior == t["cards"]
        warmup[f"{v}/{s}"] = dict(
            **t["initial_cost"],
            sequential=sum(e["input_tokens"] for e in t["events"]),
            **outcomes,
            questions=len(t["cards"]),
            reviewed=sum(e["verification"] is not None for e in t["events"]),
            shared=sum(len(t["nodes"][k]["children"]) > 1 for k in t["cards"]),
            with_history=sum(bool(x["lesson"]) for x in t["cards"].values()),
            repeated_error=sum(
                sum(x["counts"][j] for j in ("false_accept", "false_reject")) > 1
                for x in t["cards"].values()
            ),
            updated_lesson=changes["updated_lesson"],
            lesson_text_changed=changes["lesson_text_changed"],
            rule_text_changed=changes["rule_text_changed"],
            unique_sibling_labels=len(unique),
            reused=len(t["cells"]) - len(t["cards"]),
        )
    result = dict(
        warmup=warmup,
        delta_ci95=intervals(a, b),
        vs_deploy2_ci95=intervals(a, catalogue),
        fixed=(~a & b).sum(axis=(0, 1, 2)).tolist(),
        regressed=(a & ~b).sum(axis=(0, 1, 2)).tolist(),
    )
    write_json(OUT / "history_comparison.json", result)
    print(
        "Offline vs online",
        result["delta_ci95"]["macro"],
        result["fixed"],
        result["regressed"],
    )
    for method in sorted(set(r["method"] for r in costs)):
        print(
            method,
            *[
                sum(int(r[k]) for r in costs if r["method"] == method)
                for k in ["warmup", "inference", "total"]
            ],
        )


if __name__ == "__main__":
    main()
