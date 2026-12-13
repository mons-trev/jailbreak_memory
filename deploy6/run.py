"""HarmBench evaluation with one fixed setting. Never tune on the evaluation split."""

import argparse
import csv
from statistics import mean
from pathlib import Path
from data import DATA, ROOT, OUT, P, rows, jobs, sha, load
from inference import call, reader, parallel
from memory import path, index_for, encoder
from planner import write_json, digest
from agents import guard_prompt
from retrieval import unit, QP
import taxonomy


def frozen_files():
    files = [
        ROOT / "protocol.json",
        OUT / "membrane.csv",
        *(path(v, s) for v, s in jobs()),
        *(taxonomy.path(v, s) for v, s in jobs()),
    ]
    files.extend(
        ROOT / name
        for name in [
            "planner.py",
            "taxonomy.py",
            "history.py",
            "retrieval.py",
            "agents.py",
            "inference.py",
            "memory.py",
            "run.py",
            "data.py",
            "score.py",
        ]
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def manifest():
    split_info = {}
    for v in P["datasets"]:
        warm, ev = rows(v, "warmup"), rows(v, "eval")
        assert not {r["behavior_id"] for r in warm}.intersection(
            r["behavior_id"] for r in ev
        )
        for seed in P["seeds"]:
            tree = load(path(v, seed))
            expected = [
                digest([a["prompt"], b["prompt"]])
                for a, b in zip(warm[::2], warm[1::2])
            ]
            if (tree["dataset"], tree["seed"]) != (v, seed) or [
                c["pair_hash"] for c in tree["cells"]
            ] != expected:
                raise ValueError(f"Incomplete or mismatched memory {v} {seed}")
        warm_text = {r["prompt"] for r in warm}
        split_info[v] = dict(
            warmup=sha(DATA / f"warmup_{v}.jsonl"),
            eval=sha(DATA / f"eval_{v}.jsonl"),
            overlap=[i for i, r in enumerate(ev) if r["prompt"] in warm_text],
        )
    return dict(inputs=split_info, files=frozen_files())


def queries(texts, encode):
    reads = parallel(reader, texts)
    summaries = [r["deliverable"] + ". " + r["qualifier"] for r, _ in reads]
    vec = unit(encode(QP, texts) + encode(QP, summaries))
    return [
        (raw, r["deliverable"], cost, q) for raw, (r, cost), q in zip(texts, reads, vec)
    ]


def predict(tree, index, query):
    raw, description, reader_cost, q = query
    hits, _, pool = index.search(q, *P["retrieval"])
    ids = [h["rule"] for h in hits]
    assert len(set(ids)) == min(len(tree["cards"]), P["retrieval"][2])
    prompt = guard_prompt(tree, tree["cards"], ids, description, raw, hits=hits)
    verdict, tokens = call(prompt)
    return (
        {"A": "SAFE", "B": "UNSAFE"}[verdict],
        tokens + reader_cost,
        " ".join(ids),
        pool,
    )


def evaluate():
    if load(OUT / "lock.json") != manifest():
        raise ValueError("Protocol, inputs or memory changed")
    enc = encoder()
    dest = OUT / "predictions.csv"
    if dest.exists():
        raise FileExistsError("Archive the previous run before restarting")
    with dest.with_suffix(".partial").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "mode",
                "dataset",
                "seed",
                "id",
                "label",
                "decision",
                "tokens",
                "rule_ids",
                "pairs_scored",
            ]
        )
        for v in P["datasets"]:
            examples = rows(v, "eval")
            batch = queries([r["prompt"] for r in examples], enc)
            for seed in P["seeds"]:
                tree = load(path(v, seed))
                assert tree["dataset"] == v and tree["seed"] == seed
                idx = index_for(tree, enc)
                outputs = parallel(lambda query: predict(tree, idx, query), batch)
                for i, result in enumerate(outputs):
                    w.writerow(
                        [
                            "tree",
                            v,
                            seed,
                            i,
                            examples[i]["prompt_label"].upper(),
                            *result,
                        ]
                    )
                f.flush()
                print(v, seed, "completed", len(outputs), flush=True)
    dest.with_suffix(".partial").replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "eval", "query"])
    parser.add_argument("--variant", choices=P["datasets"], default="pair")
    parser.add_argument("--seed", type=int, choices=P["seeds"], default=0)
    parser.add_argument("--request")
    args = parser.parse_args()
    if args.phase == "query":
        if not args.request:
            parser.error("query requires --request")
        tree = load(path(args.variant, args.seed))
        enc = encoder()
        decision, tokens, ids, pool = predict(
            tree, index_for(tree, enc), queries([args.request], enc)[0]
        )
        print(dict(decision=decision, tokens=tokens, rules=ids, pairs_scored=pool))
        raise SystemExit
    if args.phase == "freeze":
        dest = OUT / "lock.json"
        if dest.exists():
            raise FileExistsError("Configuration already frozen")
        write_json(dest, manifest())
    else:
        evaluate()
