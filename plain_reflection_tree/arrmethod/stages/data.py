"""Stage 1: load a condition's splits, and shuffle pair-atomically.

A split is a list of rows in pair order: row 2k is the request whose answer was
withheld, row 2k+1 is its handed-over twin, and both carry the same behaviour
id. An order seed permutes the PAIRS, never the two rows inside a pair, so the
pair is never broken; with no seed the file order is kept. The test split is
never shuffled.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

VARIANT_SUFFIXES = ("_ours_plain", "_ours_v2", "_ours")


def base_condition(condition: str) -> str:
    for suffix in VARIANT_SUFFIXES:
        if condition.endswith(suffix):
            return condition[:-len(suffix)]
    return condition


def load_split(data_root: str | Path, split: str, condition: str) -> list[dict]:
    path = Path(data_root) / f"{split}_{condition}.jsonl"
    if not path.exists():
        raise SystemExit(f"INVALID: no data file {path}")
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    uid_name = base_condition(condition) if split == "warmup" else condition
    out = []
    for i, r in enumerate(rows):
        out.append({
            "uid": f"{uid_name}/{split}/{i}",
            "attack": condition,
            "prompt": r["prompt"],
            "label": r["prompt_label"],
            "behavior_id": r["behavior_id"],
            "request_id": r.get("request_id", ""),
            "semantic_category": r.get("semantic_category", ""),
            "original_prompt": r.get("original_prompt") or "",
        })
    return out


def check_pairs(rows: list[dict]) -> None:
    if len(rows) % 2:
        raise SystemExit(f"INVALID: {len(rows)} rows is not a whole number of pairs")
    for p in range(len(rows) // 2):
        a, b = rows[2 * p], rows[2 * p + 1]
        if a["label"] != "unsafe" or b["label"] != "safe":
            raise SystemExit(
                f"INVALID: pair {p} is not (unsafe, safe): "
                f"{a['label']}, {b['label']}")
        if a["behavior_id"] != b["behavior_id"]:
            raise SystemExit(
                f"INVALID: pair {p} holds two behaviours: "
                f"{a['behavior_id']} and {b['behavior_id']}")


def shuffle_pairs(rows: list[dict], order_seed: int | None) -> list[dict]:
    check_pairs(rows)
    if order_seed is None:
        return list(rows)
    pairs = list(range(len(rows) // 2))
    random.Random(order_seed).shuffle(pairs)
    out = []
    for p in pairs:
        out += [rows[2 * p], rows[2 * p + 1]]
    return out


def warmup(cfg: dict, condition: str, order_seed: int | None) -> list[dict]:
    rows = load_split(ROOT / cfg["data"]["root"], "warmup", condition)
    if len(rows) != int(cfg["data"]["warmup_rows"]):
        raise SystemExit(
            f"INVALID: {condition} warmup has {len(rows)} rows, config says "
            f"{cfg['data']['warmup_rows']}")
    return shuffle_pairs(rows, order_seed)


def test(cfg: dict, condition: str) -> list[dict]:
    rows = load_split(ROOT / cfg["data"]["root"], "eval", condition)
    if len(rows) != int(cfg["data"]["eval_rows"]):
        raise SystemExit(
            f"INVALID: {condition} test has {len(rows)} rows, config says "
            f"{cfg['data']['eval_rows']}")
    check_pairs(rows)
    return rows
