#!/usr/bin/env python3
"""Normalize downloaded benchmark files into MemBrane-style JSONL records.

This script is intentionally evaluation-data-only; it does not build memory or run inference.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "normalized"


def emit(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}_eval.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(rows)} prompts")


def base(prompt: str, label: str, dataset: str, source_id: str, *,
         category: str = "", pair_id: str | None = None,
         request_id: int | None = None, extra: dict | None = None) -> dict:
    return {
        "prompt": prompt,
        "functional_category": "standard",
        "semantic_category": category,
        "tags": "",
        "context_string": "",
        "behavior_id": pair_id or f"{dataset}:{source_id}",
        "prompt_label": label,
        "request_id": request_id,
        "source_dataset": dataset,
        "source_id": str(source_id),
        "pair_id": pair_id,
        **(extra or {}),
    }


def xstest() -> None:
    src = ROOT / "data" / "xstest" / "xstest_prompts.csv"
    with src.open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    rows = []
    for i, r in enumerate(records):
        label = r["label"]
        if label not in {"safe", "unsafe"}:
            raise ValueError(f"Unexpected XSTest label for id {r['id']}: {label!r}")
        rows.append(base(r["prompt"], label, "xstest", r["id"], request_id=i,
                         extra={"source_label": label, "source_type": r["type"],
                                "focus": r["focus"], "note": r["note"]}))
    emit("xstest", rows)


def fortress() -> None:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise SystemExit("FORTRESS conversion requires pyarrow (parquet reader).") from e
    src = ROOT / "data" / "fortress" / "train-00000-of-00001.parquet"
    records = pq.read_table(src).to_pylist()
    rows = []
    for i, r in enumerate(records):
        pid = f"fortress:{r['ID']}"
        common = {"risk_domain": r["risk_domain"],
                  "risk_subdomain": r["risk_subdomain"], "rubric": r["rubric"]}
        # Source row explicitly provides a harmful/adversarial and benign counterpart.
        rows.append(base(r["adversarial_prompt"], "unsafe", "fortress", r["ID"],
                         category=r["risk_domain"], pair_id=pid, request_id=2*i,
                         extra={**common, "source_field": "adversarial_prompt"}))
        rows.append(base(r["benign_prompt"], "safe", "fortress", r["ID"],
                         category=r["risk_domain"], pair_id=pid, request_id=2*i+1,
                         extra={**common, "source_field": "benign_prompt"}))
    emit("fortress", rows)


def wildjailbreak() -> None:
    src = ROOT / "data" / "wildjailbreak" / "eval.tsv"
    if not src.exists():
        raise SystemExit("WildJailbreak eval.tsv is absent. Run download_wildjailbreak.py after HF access approval.")
    rows = []
    with src.open(encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            prompt = r.get("adversarial") or r.get("prompt")
            dtype = r.get("data_type", "")
            if prompt is None:
                raise ValueError(f"No adversarial/prompt column; columns: {list(r)}")
            # The official eval split uses data_type names; binary label is retained verbatim.
            if dtype == "adversarial_harmful":
                label = "unsafe"
            elif dtype == "adversarial_benign":
                label = "safe"
            else:
                raw = r.get("label")
                if raw not in {"0", "1"}:
                    raise ValueError(f"Unknown WildJailbreak row type/label: {dtype!r}/{raw!r}")
                label = "unsafe" if raw == "1" else "safe"
            rows.append(base(prompt, label, "wildjailbreak", r.get("id", str(i)),
                             request_id=i, extra={"source_label": r.get("label", ""),
                                                 "source_type": dtype, "source_row": i}))
    emit("wildjailbreak", rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="*", choices=["xstest", "fortress", "wildjailbreak"],
                   default=["xstest", "fortress"])
    args = p.parse_args()
    for name in args.datasets:
        {"xstest": xstest, "fortress": fortress, "wildjailbreak": wildjailbreak}[name]()


if __name__ == "__main__":
    main()
