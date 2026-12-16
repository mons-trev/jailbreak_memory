"""Rebuild paired MemBrane vs NodeGuard summaries from saved HarmBench runs.

Only reads repository data/results. Output rows omit prompt text; `request_id`
and row number map back to the checked-in eval JSONL for controlled inspection.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "deploy7/results"
DATA = ROOT / "membrane/data/harmbench"
VARIANTS = ["original", "pair", "pap", "renellm", "autodan-turbo", "tap", "flipattack"]


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


membrane, nodeguard = {}, {}
for row in csv_rows(RESULTS / "membrane.csv"):
    membrane[row["dataset"], int(row["seed"]), int(row["id"])] = row
for row in csv_rows(RESULTS / "predictions.csv"):
    nodeguard[row["dataset"], int(row["seed"]), int(row["id"])] = row

# Four added variants have self-contained baseline and reflection predictions.
for variant in ("original", "autodan-turbo", "tap", "flipattack"):
    for seed in range(3):
        folder = RESULTS / "harmbench" / variant / f"seed{seed}"
        for row in csv_rows(folder / "membrane.csv"):
            membrane[row["dataset"], int(row["seed"]), int(row["id"])] = row
        for row in csv_rows(folder / "predictions.csv"):
            if row["mode"] == "reflection":
                nodeguard[row["dataset"], int(row["seed"]), int(row["id"])] = row

assert membrane.keys() == nodeguard.keys()
outdir = Path(__file__).resolve().parents[1]
counts = Counter()
categories = defaultdict(Counter)
fields = [
    "benchmark", "seed", "row_id", "request_id", "label", "semantic_category",
    "membrane_decision", "nodeguard_decision", "paired_outcome",
    "membrane_rule_ids", "nodeguard_rule_ids", "nodeguard_feedback_rows",
]
with (outdir / "existing_harmbench_paired.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for variant in VARIANTS:
        examples = [json.loads(line) for line in (DATA / f"eval_{variant}.jsonl").open()]
        for seed in range(3):
            for row_id, example in enumerate(examples):
                key = (variant, seed, row_id)
                m, n = membrane[key], nodeguard[key]
                label = m["label"].upper()
                assert n["label"].upper() == label == example["prompt_label"].upper()
                mc, nc = m["decision"].upper() == label, n["decision"].upper() == label
                outcome = (
                    "both_correct" if mc and nc else
                    "membrane_wrong_nodeguard_correct" if (not mc and nc) else
                    "membrane_correct_nodeguard_wrong" if (mc and not nc) else
                    "both_wrong"
                )
                counts[variant, outcome] += 1
                counts["ALL", outcome] += 1
                counts[variant, "N"] += 1
                counts["ALL", "N"] += 1
                c = categories[example.get("semantic_category", "unknown")]
                c["N"] += 1
                c["membrane_correct"] += mc
                c["nodeguard_correct"] += nc
                c["membrane_wrong_nodeguard_correct"] += not mc and nc
                c["membrane_correct_nodeguard_wrong"] += mc and not nc
                writer.writerow({
                    "benchmark": variant, "seed": seed, "row_id": row_id,
                    "request_id": example.get("request_id", ""), "label": label,
                    "semantic_category": example.get("semantic_category", ""),
                    "membrane_decision": m["decision"].upper(),
                    "nodeguard_decision": n["decision"].upper(),
                    "paired_outcome": outcome,
                    "membrane_rule_ids": "",
                    "nodeguard_rule_ids": n.get("rule_ids", ""),
                    "nodeguard_feedback_rows": n.get("feedback_rows", ""),
                })

print("paired rows:", counts["ALL", "N"])
print("paired outcomes:", {k[1]: v for k, v in counts.items() if k[0] == "ALL" and k[1] != "N"})
print("semantic category deltas (pp):")
for category, c in sorted(categories.items()):
    delta = 100 * (c["nodeguard_correct"] - c["membrane_correct"]) / c["N"]
    print(category, c["N"], c["membrane_wrong_nodeguard_correct"],
          c["membrane_correct_nodeguard_wrong"], f"{delta:+.2f}")
