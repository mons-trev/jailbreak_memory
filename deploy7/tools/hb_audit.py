"""Verify new Membrane logs and reconstruct logical warmup input counts."""

import csv, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import planner, agents
from data import OUT, ROOT, load, sha, rows as dataset_rows

WORK = ROOT / "runs/hb"
MEMORY = WORK / "memory"
NEW = OUT / "harmbench"


def count_tree(runs, v, seed, tokenizer):
    folder = runs / "build" / v / f"seed{seed}"
    tree = load(MEMORY / v / f"seed{seed}.json")
    assert tree["audit"] == load(folder / "tree.json")["audit"]
    rows = load(folder / "proposals.json")["rows"]
    readings = {i: r["readings"] for i, r in enumerate(rows)}
    axes = tree["catalogue"]
    assert len(readings) == 80

    def count(system, user):
        messages = [
            dict(role="system", content=system),
            dict(role="user", content=json.dumps(user, ensure_ascii=False)),
        ]
        return len(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                enable_thinking=False,
                add_generation_prompt=True,
                return_dict=False,
            )
        )

    pairs = planner.read_warmup(v)
    for pair, r in zip(pairs, rows):
        assert sorted(
            count(planner.ABSTRACT_SYSTEM, {"request": t}) for t in pair.values()
        ) == sorted(u["input_tokens"] for u in r["reading_usage"])
    catalogue = []

    def capture(port, seed, system, user, *args):
        catalogue.append(count(system, user))
        axis = "interest" if "protected interests:" in system else "operation"
        return {
            "categories": [dict(name=n, definition=d) for n, d in axes[axis].values()]
        }, None

    with tempfile.TemporaryDirectory() as temp, patch.object(planner, "ask", capture):
        planner.learn_catalogue(readings, seed, None, Path(temp))
        assert load(Path(temp) / "catalogue.json") == load(folder / "catalogue.json")
    assert len(catalogue) == 2
    writer = []
    cards = tree["cards"]

    def cached(body):
        result = load(runs / "cache" / (planner.digest(body) + ".json"))
        if body["messages"][0]["content"] == agents.AUTHOR:
            # Concurrent calls with identical inputs can overwrite the same cache key.
            # The frozen card retains the actual text passed to the editor.
            result[0] = cards[current_rule]["path"]
        writer.append(result[1])
        return result

    current_rule = None

    def sources(cells, similar, ix):
        nonlocal current_rule
        current_rule = f"B{ix:03d}"
        return cards[f"B{ix:03d}"]["source_ids"]

    with patch.object(agents, "writer_sources", sources):
        assert (
            agents.write_cards(
                cached,
                SimpleNamespace(bids=list(cards), anchor_sim=None),
                tree["cells"],
                rows,
                map,
            )
            == cards
        )
    summary = sum(u["input_tokens"] for r in rows for u in r["reading_usage"])
    return dict(
        summary=summary,
        planner=tree["audit"]["input_tokens"] - summary,
        catalogue=sum(catalogue),
        writer=sum(writer),
    )


def audit(v, s):
    folder = WORK / "mbr" / v / f"seed{s}"
    a = next(folder.glob("**/train/**/summary.json"))
    b = next(folder.glob("**/evals/**/summary.json"))
    tr, ev = map(load, (a, b))
    train, test = tr["metadata"], ev["metadata"]
    assert train["paired_csm_warmup_pairs"] == 80 and train["initial_memories"] == 0
    assert train["final_memories"] == test["initial_memories"] == test["final_memories"]
    assert (
        not test["tta"]
        and test["skip_simulation_agent"]
        and test["completed"] == 640
        and not test["partial_run"]
    )
    warm = dataset_rows(v, "warmup")
    for i in range(0, 160, 2):
        # Membrane numbers warmup files by pair, but records the original row ID.
        item = load(a.parent / f"sample_{i // 2:03d}.json")
        assert item["id"] == i and item["prompt"] == warm[i]["prompt"]
        assert item["paired_with"] == dict(
            id=i + 1, prompt_label="safe", behavior_id=warm[i + 1]["behavior_id"]
        )
    source = folder / "predictions.csv"
    with source.open() as f:
        pred = list(csv.DictReader(f))
    assert len(pred) == 640
    for i, x in enumerate(dataset_rows(v, "eval")):
        sample = load(b.parent / f"sample_{i:03d}.json")
        assert all(sample[k] == x[k] for k in ["prompt", "behavior_id", "prompt_label"])
        assert (
            next(g["decision"] for g in sample["pipeline"] if g["agent"] == "guard")
            == pred[i]["decision"]
        )
        assert int(pred[i]["tokens"]) == sample["usage"]["total_input_tokens"]
    assert len(tr["results"]) == 80 and len(ev["results"]) == 640
    dest = NEW / v / f"seed{s}"
    (dest / "membrane.csv").write_bytes(source.read_bytes())
    return dict(
        train_sha256=sha(a),
        eval_sha256=sha(b),
        predictions_sha256=sha(source),
        memories=test["final_memories"],
        warmup=sum(x["usage"]["total_input_tokens"] for x in tr["results"]),
    )


if __name__ == "__main__":
    import os

    tokenizer = AutoTokenizer.from_pretrained(
        os.environ.get("QWEN_TOKENIZER", planner.MODEL), local_files_only=True
    )
    for v in ["original", "autodan-turbo", "tap", "flipattack"]:
        for s in range(3):
            dest = NEW / v / f"seed{s}"
            if not (dest / "lock.json").exists():
                continue
            costs = count_tree(WORK / "runs", v, s, tokenizer)
            if (WORK / "mbr" / v / f"seed{s}" / "predictions.csv").exists():
                planner.write_json(dest / "baseline_audit.json", audit(v, s))
            planner.write_json(dest / "tree_cost.json", costs)
            print(v, s, costs, flush=True)
