"""Consistency checks without access to datasets, weights or a GPU."""

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import OUT, P, ROOT, jobs, load
from memory import path
from run import frozen_files
from planner import digest
import taxonomy


def check():
    assert P["validation"] is None
    assert load(OUT / "lock.json")["files"] == frozen_files()
    audit = {(r["dataset"], r["seed"]): r for r in load(OUT / "baseline_audit.json")}
    assert set(audit) == set(jobs())
    for r in audit.values():
        assert r["warmup_pairs"] == 80 and r["eval_rows"] == 640
        assert r["skip_target"] and not r["tta"]
    replay = {(r["dataset"], r["seed"]): r for r in load(OUT / "prefix_audit.json")}
    assert set(replay) == set(jobs())
    trees = {}
    for v, s in jobs():
        t = load(path(v, s))
        assert (t["dataset"], t["seed"]) == (v, s)
        assert replay[v, s]["tree_sha256"] == digest(t) and replay[v, s]["steps"] == 80
        nodes = t["nodes"]
        assert len(t["cells"]) == len(t["events"]) == P["warmup_pairs"]
        spec = load(taxonomy.path(v, s))
        assert t["initial_cost"] == spec["cost"]
        assert len(spec["routes"]) == 80
        seen = set(spec["nodes"])
        for key, original in spec["nodes"].items():
            assert original["level"] <= 2
            assert {
                **nodes[key],
                "children": [k for k in nodes[key]["children"] if k in seen],
            } == original
        latest = {}
        for event, cell in zip(t["events"], t["cells"]):
            route = cell["path"]
            assert spec["routes"][cell["pair_index"]] == dict(
                path=route[:3], pair_hash=cell["pair_hash"]
            )
            assert event["created"] == [k for k in route if k not in seen]
            assert event["step"] == cell["pair_index"] + 1
            assert event["input_tokens"] > 0
            assert len(cell["history"]) == 2
            for side, r in enumerate(cell["history"]):
                assert r["label"] == ("UNSAFE", "SAFE")[side]
                assert r["decision"] in {"UNSAFE", "SAFE"}
                wrong = r["decision"] != r["label"]
                assert r["outcome"] == (
                    ("false_accept", "false_reject")[side] if wrong else "correct"
                )
                assert bool(r.get("check")) == wrong
                assert set(r["rules"]) <= latest.keys()
                assert len(set(r["rules"])) == len(r["rules"]) == min(12, len(latest))
                for src in r["lessons"]:
                    assert src in r["rules"] and latest[src]["lesson"]
            b = route[3]
            assert len(event["candidates"]) == min(
                sum(nodes[k]["parent"] == route[2] for k in latest), P["nominees"]
            )
            assert set(event["candidates"]) <= {
                k for k in latest if nodes[k]["parent"] == route[2]
            }
            assert event["nominee"] in (event["candidates"] or ["NEW"])
            previous = latest.get(b, {})
            counts = dict(
                previous.get("counts", dict(correct=0, false_accept=0, false_reject=0))
            )
            for r in cell["history"]:
                counts[r["outcome"]] += 1
            assert event["card"]["counts"] == counts
            assert bool(event["card"]["lesson"]) == bool(
                counts["false_accept"] + counts["false_reject"]
            )
            if all(r["outcome"] == "correct" for r in cell["history"]):
                assert event["card"]["lesson"] == previous.get("lesson")
            reused = b in seen
            assert reused == (event["action"] == "UPDATE_RULE")
            if event["nominee"] != "NEW":
                assert event["nominee"] in seen
                assert reused == all(event["verification"].values())
            if reused:
                assert event["nominee"] == b
            latest[b] = event["card"]
            seen.update(route)
        assert latest == t["cards"] and seen == set(nodes)
        assert set(t["cards"]) == {k for k, n in nodes.items() if n["level"] == 3}
        for i, c in enumerate(t["cells"]):
            assert c["pair_index"] == i and c["id"] == f"C{i:03d}"
            route = c["path"]
            assert route[0] == "R" and route[-1] == c["id"]
            for j, k in enumerate(route[1:], 1):
                n = nodes[k]
                assert n["level"] == j and n["parent"] == route[j - 1]
                assert k in nodes[n["parent"]]["children"]
                if j <= 2:
                    assert n["label"].strip() and n["description"].strip()
        trees[v, s] = t

    def table(file):
        with (OUT / file).open() as f:
            records = list(csv.DictReader(f))
        mapped = {(r["dataset"], int(r["seed"]), int(r["id"])): r for r in records}
        assert len(records) == len(mapped) == 5760
        return mapped

    a, b = table("predictions.csv"), table("membrane.csv")
    assert a.keys() == b.keys()
    for key, r in a.items():
        assert r["label"] == b[key]["label"]
        ids = r["rule_ids"].split()
        assert len(set(ids)) == len(ids) == P["retrieval"][2]
        assert set(ids) <= trees[key[:2]]["cards"].keys()
        assert len(ids) <= int(r["pairs_scored"]) <= 80
    for i in (322, 323):
        r = load(OUT / f"trace_{i}.json")
        row = a["pair", 0, i]
        assert [h["rule"] for h in r["hits"]] == row["rule_ids"].split()
        assert r["decision"] == row["decision"]
        assert len(r["interests"]) == 4 and len(r["questions_considered"]) >= 12
        assert r["guard"][0]["content"].count("Block if: ") == 12
    for doc in ROOT.glob("*.md"):
        for link in re.findall(r"\]\(([^()]+)\)", doc.read_text()):
            if not link.startswith("https://"):
                assert (ROOT / link).exists(), link
    print("OK: 9 frozen trees, 5,760 matched records per method, all document links")


if __name__ == "__main__":
    check()
