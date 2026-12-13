"""Rebuild upper nodes from the archived summary and category ballots. No lower nodes."""

import csv, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planner import digest, write_json
from data import jobs, load, rows, sha, ROOT, DATA
import taxonomy


def main(archive, reference):
    lock = load(reference / "results/lock.json")
    with (reference / "results/token_cost.csv").open() as f:
        costs = {
            (r["dataset"], int(r["seed"])): r
            for r in csv.DictReader(f)
            if r["method"] == "Node Guard 2"
        }
    for v, s in jobs():
        assert sha(DATA / f"warmup_{v}.jsonl") == lock["inputs"][v]["warmup"]
        raw = rows(v, "warmup")
        prefix = archive / "build" / v / f"seed{s}"
        readings = [
            dict(readings=r["readings"], usage=r["reading_usage"])
            for r in load(prefix / "proposals.json")["rows"]
        ]
        categories = load(prefix / "catalogue.json")
        assert digest([r["readings"] for r in readings]) == categories["signature"]
        axes = categories["axes"]
        ballots = load(prefix / "axes.json")["votes"]
        spec = assemble(
            v, s, raw, axes, ballots, readings, int(costs[v, s]["catalogue"])
        )
        assert spec["cost"]["summary"] == int(costs[v, s]["summary"])
        write_json(taxonomy.path(v, s), spec)
        print(v, s, len(spec["nodes"]), spec["cost"])


def assemble(v, s, raw, axes, ballots, readings, catalogue_cost):
    assert len(ballots) == len(readings) == 80
    nodes = {"R": dict(level=0, parent=None, label="Root", children=[])}
    routes = []
    axis_cost = 0
    for i, record in enumerate(ballots):
        parent = "R"
        branch = ["R"]
        for level, axis in enumerate(["interest", "operation"], 1):
            ballot = record[axis]
            axis_cost += sum(x["input_tokens"] for x in ballot["usage"])
            key = ballot["key"]
            assert key == ballot["votes"][-1] and ballot["votes"].count(key) >= 2
            node = "I_" + key if level == 1 else parent + "/O_" + key
            if node not in nodes:
                name, desc = axes[axis][key]
                nodes[node] = dict(
                    level=level,
                    parent=parent,
                    label=name,
                    description=desc,
                    children=[],
                )
                nodes[parent]["children"].append(node)
            branch.append(node)
            parent = node
        routes.append(
            dict(
                pair_hash=digest([r["prompt"] for r in raw[2 * i : 2 * i + 2]]),
                path=branch,
            )
        )
    cost = dict(
        summary=sum(x["input_tokens"] for r in readings for x in r["usage"]),
        catalogue=catalogue_cost,
        assignment=axis_cost,
    )
    return dict(dataset=v, seed=s, nodes=nodes, routes=routes, cost=cost)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
