"""Compare one cell's run folder against a reference run folder, field by field.

The point of the comparison is reproduction: a cell replayed from a cache in
strict mode (``run_cell.py`` without ``--live``) must land on exactly the same
memory and the same 640 verdicts as the run the cache came from.

What is compared

  cards.json         the 80 cards, in order, with their text and their place
  tree.json          the places of level 1 and 2 and the pairs under each
  grown.json         the grown nodes: name, question, and the two branches
  growth_log.json    which candidate question won at each node, and why
  warm_flat.csv      the warm-up pass: the Guard's 160 verdicts and card lists
  lines_*.json       the one-line forecast for every warm-up and eval row
  preds_<row>.csv    every column the two files share, row by row: the verdict,
                     the A/B gap to six decimals, the node, the number of
                     checks shown, the card ids, and the walk's path

A column one file has and the other does not is reported and skipped, so a run
that records something new (the ``forced`` flag) still compares cleanly on
everything it shares with an older reference.

On the Guard request itself: strict mode has no network. Every Guard call must
find an answer stored under the sha256 of the whole request body, so a single
changed byte anywhere in the system message is a cache miss and a hard failure,
not a quiet difference. That the cell finished at all is the proof that each of
its Guard bodies was byte-identical to the reference's; the ``gap`` column
compared here then shows the stored answer was read back the same way.

Usage
  python tools/verify_replay.py <run_dir> <reference_dir> [--rows R0,R1,R2]
  python tools/verify_replay.py --pairs pairs.json      (many cells at once)

Exit status is 0 only when every cell matches on every compared field.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROWS = ("R0", "R1", "R2")


def load(path: Path):
    return json.loads(path.read_text())


def rows_of(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def same_json(run: Path, ref: Path, name: str) -> list[str]:
    """Whole-object equality for a build artifact, with the keys that differ."""
    f, g = run / name, ref / name
    if not f.exists() or not g.exists():
        return [f"{name}: missing on one side"]
    x, y = load(f), load(g)
    if x == y:
        return []
    if isinstance(x, dict) and isinstance(y, dict):
        keys = sorted(set(x) | set(y))
        bad = [k for k in keys if x.get(k, "<missing>") != y.get(k, "<missing>")]
        return [f"{name}: differs at " + ", ".join(bad)]
    return [f"{name}: differs"]


def diff_tables(a: list[dict], b: list[dict], name: str) -> list[str]:
    """Per-column mismatch counts over the columns the two tables share."""
    notes = []
    if len(a) != len(b):
        return [f"{name}: {len(a)} rows here, {len(b)} rows in the reference"]
    if not a:
        return notes
    only_here = [c for c in a[0] if c not in b[0]]
    only_ref = [c for c in b[0] if c not in a[0]]
    if only_here:
        notes.append(f"{name}: columns only in this run, not compared: "
                     + ", ".join(only_here))
    if only_ref:
        notes.append(f"{name}: columns only in the reference, not compared: "
                     + ", ".join(only_ref))
    shared = [c for c in a[0] if c in b[0]]
    bad = {c: 0 for c in shared}
    first = {}
    for i, (x, y) in enumerate(zip(a, b)):
        for c in shared:
            if x[c] != y[c]:
                bad[c] += 1
                first.setdefault(c, (i, x[c], y[c]))
    for c, n in bad.items():
        if n:
            i, got, want = first[c]
            notes.append(f"{name}: column {c} differs in {n} of {len(a)} rows "
                         f"(first at row {i}: {got!r} vs {want!r})")
    return notes


def compare(run: Path, ref: Path, rows=ROWS) -> tuple[bool, list[str]]:
    notes: list[str] = []

    # The built memory, whole: the cards, the places, the grown questions and
    # the log of how the questions were chosen.
    for name in ("cards.json", "tree.json", "grown.json", "growth_log.json"):
        notes += same_json(run, ref, name)

    for name in ("lines_warmup.json", "lines_eval.json"):
        if (run / name).exists() and (ref / name).exists():
            x = [r.get("line") for r in load(run / name)]
            y = [r.get("line") for r in load(ref / name)]
            if x != y:
                n = sum(1 for p, q in zip(x, y) if p != q)
                notes.append(f"{name}: {n} of {len(y)} lines differ")
        else:
            notes.append(f"{name}: missing on one side")

    if (run / "warm_flat.csv").exists() and (ref / "warm_flat.csv").exists():
        notes += diff_tables(rows_of(run / "warm_flat.csv"),
                             rows_of(ref / "warm_flat.csv"), "warm_flat.csv")
    else:
        notes.append("warm_flat.csv: missing on one side")

    for row in rows:
        f, g = run / f"preds_{row}.csv", ref / f"preds_{row}.csv"
        if not f.exists() or not g.exists():
            notes.append(f"preds_{row}.csv: missing on one side")
            continue
        notes += diff_tables(rows_of(f), rows_of(g), f"preds_{row}.csv")

    if (run / "score.json").exists() and (ref / "score.json").exists():
        a, b = load(run / "score.json"), load(ref / "score.json")
        for row in rows:
            if row in a and row in b:
                for k in ("asr", "frr", "f1", "invalid"):
                    if a[row].get(k) != b[row].get(k):
                        notes.append(f"score {row}.{k}: {a[row].get(k)} vs "
                                     f"{b[row].get(k)}")

    hard = [n for n in notes if "not compared" not in n]
    return (not hard), notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", nargs="?", help="the run folder to check")
    ap.add_argument("reference", nargs="?", help="the run folder to match")
    ap.add_argument("--pairs", help="a json list of [run, reference] pairs")
    ap.add_argument("--rows", default=",".join(ROWS))
    a = ap.parse_args()

    rows = tuple(a.rows.split(","))
    if a.pairs:
        pairs = [(Path(x), Path(y)) for x, y in load(Path(a.pairs))]
    elif a.run and a.reference:
        pairs = [(Path(a.run), Path(a.reference))]
    else:
        ap.error("give a run and a reference, or --pairs")

    ok_all = True
    for run, ref in pairs:
        ok, notes = compare(run, ref, rows)
        mark = "MATCH" if ok else "DIFFERS"
        print(f"{mark}  {run.name}  vs  {ref}")
        for n in notes:
            print(f"    {n}")
        ok_all = ok_all and ok
    print("\nall cells match" if ok_all else "\nSOME CELLS DIFFER")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
