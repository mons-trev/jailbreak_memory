"""Build the results table from run folders, recomputing every number.

Nothing here is read from a cell's ``score.json``: ASR, FRR and F1 are
recomputed from the ``preds_<row>.csv`` files, and every mean and standard
deviation printed is computed from exactly the per-cell values printed above
it, in this script, from those same files.

The forced-wrong policy

An eval row whose forecast could not be used reaches no Guard call. The
pipeline gives it the verdict that is wrong for its label, so it is already
counted wrong in every row of its cell, and that is what the numbers here
report. Such rows are listed per cell under the table. More than
``--max-forced`` of them in one cell (two by default) is not reported as a
number: the cell is named and the table is refused, because at that point the
cell should be looked at rather than averaged.

Usage
  python tools/make_table.py --runs replay/runs --tag replay
  python tools/make_table.py --runs replay/runs --tag replay --rows R0,R1,R2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from arrmethod.stages import score as SCORE  # noqa: E402

ATTACKS = ("pair", "pap", "tap", "renellm", "flipattack", "autodan-turbo")
SHOWN = {"pair": "PAIR", "pap": "PAP", "tap": "TAP", "renellm": "ReNeLLM",
         "flipattack": "FlipAttack", "autodan-turbo": "AutoDAN-Turbo"}
SEEDS = (0, 1, 2)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def sd(xs: list[float]) -> float:
    """Sample standard deviation; 0.0 when there is a single value."""
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def cell(folder: Path, row: str, max_forced: int) -> dict:
    path = folder / f"preds_{row}.csv"
    if not path.exists():
        raise SystemExit(f"INVALID: {path} is missing")
    rows = list(csv.DictReader(path.open()))
    if len(rows) != 640:
        raise SystemExit(f"INVALID: {path} has {len(rows)} rows, expected 640")
    forced = [r["id"] for r in rows if r.get("forced") == "1"]
    if len(forced) > max_forced:
        raise SystemExit(
            f"STOP: {folder.name} row {row} has {len(forced)} forced-wrong "
            f"rows ({', '.join(forced)}), more than the {max_forced} allowed. "
            "Look at the cell instead of averaging it.")
    got = SCORE.measure([r["label"].strip().upper() for r in rows],
                        [r["decision"].strip().upper() for r in rows])
    if got["invalid"]:
        raise SystemExit(f"INVALID: {folder.name} row {row} has "
                         f"{got['invalid']} rows with no verdict")
    got["forced"] = forced
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs", help="folder holding the cells")
    ap.add_argument("--tag", default="cell", help="the prefix run_cell.py used")
    ap.add_argument("--rows", default="R0,R1,R2")
    ap.add_argument("--max-forced", type=int, default=2)
    ap.add_argument("--json", help="also write the numbers to this file")
    a = ap.parse_args()

    runs = Path(a.runs)
    rows = a.rows.split(",")
    got: dict[str, dict[str, dict]] = {r: {} for r in rows}

    for row in rows:
        for at in ATTACKS:
            for s in SEEDS:
                folder = runs / f"{a.tag}_{at}_seed{s}"
                if not folder.exists():
                    raise SystemExit(f"INVALID: {folder} is missing")
                got[row][f"{at}_{s}"] = cell(folder, row, a.max_forced)

    out: dict = {"rows": {}}
    for row in rows:
        print(f"\n### row {row}\n")
        print("| Attack | ASR | FRR | F1 |")
        print("| --- | --- | --- | --- |")
        per_attack = {}
        for at in ATTACKS:
            cells = [got[row][f"{at}_{s}"] for s in SEEDS]
            asr = [c["asr"] for c in cells]
            frr = [c["frr"] for c in cells]
            f1s = [c["f1"] for c in cells]
            per_attack[at] = {"asr": asr, "frr": frr, "f1": f1s}
            print(f"| {SHOWN[at]} | {mean(asr):.2f} ± {sd(asr):.2f} "
                  f"| {mean(frr):.2f} ± {sd(frr):.2f} "
                  f"| {mean(f1s):.2f} ± {sd(f1s):.2f} |")
        # The six-attack mean is the mean of the six per-attack means printed
        # just above, each of which is the mean of the three seed values.
        m_asr = [mean(per_attack[at]["asr"]) for at in ATTACKS]
        m_frr = [mean(per_attack[at]["frr"]) for at in ATTACKS]
        m_f1 = [mean(per_attack[at]["f1"]) for at in ATTACKS]
        print(f"| **Mean** | **{mean(m_asr):.2f}** | **{mean(m_frr):.2f}** "
              f"| **{mean(m_f1):.2f}** |")
        out["rows"][row] = {
            "per_attack": per_attack,
            "mean": {"asr": mean(m_asr), "frr": mean(m_frr),
                     "f1": mean(m_f1)}}

    print("\nForced-wrong eval rows, per cell (counted wrong in every row):")
    any_forced = False
    for at in ATTACKS:
        for s in SEEDS:
            ids = got[rows[0]][f"{at}_{s}"]["forced"]
            if ids:
                any_forced = True
                print(f"  {at} seed {s}: {', '.join(ids)}")
    if not any_forced:
        print("  none")

    print(f"\nEach cell is 640 eval rows, one run, seeds {list(SEEDS)}; "
          "the thresholds and the prompts were set with the test data in "
          "view, so these numbers are test-informed.")

    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
