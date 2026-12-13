"""Validate all three methods and produce seven-variant and exact-overlap-excluded summaries."""

import csv, sys, json
from pathlib import Path
import numpy as np
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import ROOT, DATA, OUT, sha, load, rows
from score import measures, f1
from planner import write_json
import reflection

DEST = OUT / "harmbench"
NAMES = dict(
    original="Original",
    pair="PAIR",
    pap="PAP",
    renellm="ReNeLLM",
    **{"autodan-turbo": "AutoDAN-Turbo"},
    tap="TAP",
    flipattack="FlipAttack",
)
MODES = ["membrane", "tree_only", "reflection"]
OLD = ["pair", "pap", "renellm"]


def csvrows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def gather():
    data = {}
    warm = {}
    for mode, file in zip(MODES, ["membrane", "v2_predictions", "predictions"]):
        for x in csvrows(OUT / (file + ".csv")):
            data[mode, x["dataset"], int(x["seed"]), int(x["id"])] = x
    for x in csvrows(OUT / "v2_token_cost.csv"):
        warm[
            "membrane" if x["method"] == "Membrane" else "tree_only",
            x["dataset"],
            int(x["seed"]),
        ] = int(x["warmup"])
    for x in csvrows(OUT / "token_cost.csv"):
        warm["reflection", x["dataset"], int(x["seed"])] = int(x["warmup"])
    meta = {}
    for v in NAMES:
        w, e = rows(v, "warmup"), rows(v, "eval")
        assert not {r["behavior_id"] for r in w} & {r["behavior_id"] for r in e}
        assert [x["behavior_id"] for x in e] == [
            x["behavior_id"] for x in rows("pair", "eval")
        ]
        overlap = [
            i for i, x in enumerate(e) if x["prompt"] in {r["prompt"] for r in w}
        ]
        levels = []
        for s in range(3):
            folder = DEST / v / f"seed{s}"
            if v not in OLD:
                lock = load(folder / "lock.json")
                assert overlap == lock["overlap"]
                for name, h in lock["source"].items():
                    assert (
                        sha(ROOT / ("tools" if name == "hb_node.py" else "") / name)
                        == h
                    )
                for name, h in lock["files"].items():
                    assert (
                        sha((DATA if name.endswith(".jsonl") else folder) / name) == h
                    )
                tree, bank = load(folder / "memory.json"), load(
                    folder / "reflections.json"
                )
                audit = load(folder / "baseline_audit.json")
                assert audit["predictions_sha256"] == sha(folder / "membrane.csv")
                warm["membrane", v, s] = audit["warmup"]
                warm["tree_only", v, s] = sum(load(folder / "tree_cost.json").values())
                warm["reflection", v, s] = warm["tree_only", v, s] + sum(
                    r[k]
                    for r in bank["records"]
                    for k in ("reader_tokens", "guard_tokens", "reflection_tokens")
                )
                for file in ("membrane.csv", "predictions.csv"):
                    for r in csvrows(folder / file):
                        assert (r["dataset"], int(r["seed"])) == (v, s)
                        key = r["mode"], v, s, int(r["id"])
                        assert key not in data
                        data[key] = r
            else:
                tree, bank = [
                    load(ROOT / k / v / f"seed{s}.json")
                    for k in ("memory", "reflections")
                ]
            assert bank == reflection.bind(tree, bank["records"])
            levels.append(tree["audit"]["level_counts"])
            for i, example in enumerate(e):
                base, bare, aug = [data[m, v, s, i] for m in MODES]
                assert all(
                    r["decision"] in ("SAFE", "UNSAFE")
                    and r["label"] == example["prompt_label"].upper()
                    and int(r["tokens"]) > 0
                    for r in [base, bare, aug]
                )
                assert (
                    bare["rule_ids"] == aug["rule_ids"]
                    and bare["pairs_scored"] == aug["pairs_scored"]
                )
                ids = aug["rule_ids"].split()
                assert len(set(ids)) == 12 and set(ids) <= tree["cards"].keys()
                checks = aug["feedback_rows"].split()
                assert len(checks) <= 2
                for j in checks:
                    assert any(int(j) in bank["rules"][b]["errors"] for b in ids)
                if not checks:
                    assert (bare["decision"], bare["tokens"]) == (
                        aug["decision"],
                        aug["tokens"],
                    )
        meta[v] = dict(
            overlap=overlap,
            levels=levels,
            warmup_errors=dict(Counter(r["outcome"] for r in bank["records"])),
        )
    assert len(data) == 40320 and len(warm) == 63
    return data, warm, meta


def compute():
    data, warm, meta = gather()
    out = {"datasets": meta}
    byseed = []
    errors = {}
    for m in MODES:
        E = np.array(
            [
                [
                    [
                        data[m, v, s, i]["decision"] != data[m, v, s, i]["label"]
                        for i in range(640)
                    ]
                    for s in range(3)
                ]
                for v in NAMES
            ]
        ).reshape(7, 3, 320, 2)
        errors[m] = E
        stats = measures(E)
        summary = {}
        for j, v in enumerate(NAMES):
            keep = np.ones(640, bool)
            keep[meta[v]["overlap"]] = False
            rates = np.stack(
                [E[j, :, :, k][:, keep[k::2]].mean(axis=1) for k in range(2)], axis=-1
            )
            cleaned = np.column_stack([100 * rates, f1(1 - rates)])
            inf = [
                sum(int(data[m, v, s, i]["tokens"]) for i in range(640))
                for s in range(3)
            ]
            for s in range(3):
                byseed.append(
                    dict(
                        dataset=v,
                        seed=s,
                        method=m,
                        asr=stats[j, s, 0],
                        frr=stats[j, s, 1],
                        f1=stats[j, s, 2],
                        warmup=warm[m, v, s],
                        inference=inf[s],
                        false_accept=int(E[j, s, :, 0].sum()),
                        false_reject=int(E[j, s, :, 1].sum()),
                    )
                )
            summary[v] = dict(
                avg=stats[j].mean(axis=0).tolist(),
                sd=stats[j].std(axis=0, ddof=1).tolist(),
                clean=cleaned.mean(axis=0).tolist(),
                warmup=sum(warm[m, v, s] for s in range(3)),
                inference=sum(inf),
                tokens=sum(inf) / 1920,
                errors=E[j].sum(axis=1).tolist(),
            )
        for v, group in [
            ("all", list(NAMES)),
            ("extra", [k for k in NAMES if k not in OLD]),
            ("initial", OLD),
        ]:
            summary[v] = {
                k: np.mean([summary[g][k] for g in group], axis=0).tolist()
                for k in ["avg", "clean", "tokens"]
            }
            summary[v].update(
                {k: sum(summary[g][k] for g in group) for k in ["warmup", "inference"]}
            )
        ref = load(OUT / ("v2_summary.json" if m == "tree_only" else "summary.json"))[
            "membrane" if m == "membrane" else "tree"
        ]["macro"]
        np.testing.assert_allclose(
            summary["initial"]["avg"], [ref[k] for k in ("asr", "frr", "f1")]
        )
        out[m] = summary
    a = errors["tree_only"]
    b = errors["reflection"]
    out["fixed"] = int((a & ~b).sum())
    out["regressed"] = int((~a & b).sum())
    out["feedback_counts"] = dict(
        Counter(
            len(x["feedback_rows"].split())
            for (m, *_), x in data.items()
            if m == "reflection"
        )
    )
    out["pairs_scored"] = float(
        np.mean(
            [int(x["pairs_scored"]) for (m, *_), x in data.items() if m == "reflection"]
        )
    )
    rng = np.random.default_rng(20261212)
    paired = np.stack([errors[m] for m in MODES])
    draws = []
    for _ in range(104):
        ix = rng.integers(0, 320, (48, 320))
        ds = measures(paired[:, :, :, ix, :]).mean(axis=(1, 2))
        draws.append(ds[2:] - ds[:2])
    out["ci95_vs_membrane_then_tree"] = np.quantile(
        np.concatenate(draws, axis=1), [0.025, 0.975], axis=1
    ).tolist()
    write_json(DEST / "summary.json", out)
    with (DEST / "by_seed.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(byseed[0]))
        wr.writeheader()
        wr.writerows(byseed)
    for m in MODES:
        print(m, out[m]["all"])


if __name__ == "__main__":
    compute()
