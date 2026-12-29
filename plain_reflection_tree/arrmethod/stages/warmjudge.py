"""Stage 5: judge the warmup as the test is judged, then keep the hard cases.

Two things happen here, and the second depends on the first.

(a) The warmup Guard pass. It is the R1 row applied to the 160 warmup rows:
    the cards shown are the global top 12 with the row's OWN pair's card held
    out first, so a pair is never judged by the card written from it. The
    Guard sees no level-3 check at this stage, because level 3 does not exist
    yet. The arrival place is still computed, because the hard cases are filed
    there, but the Guard is not told it.

(b) The cases the questions are grown from are the ones this Guard found hard
    (the e2 rule): every item it got WRONG, plus every item it got right whose
    |gap| is at or below the median |gap| of the correct items of its OWN
    verdict direction. Two medians, one per direction, so a direction that is
    decided more loosely does not swamp the other.

Nothing is averaged across conditions and nothing is resampled: the medians are
this condition's own.
"""
from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import routing
from .message import ab_gap, guard_body, system_for

FIELDS = ["i", "behavior_id", "label", "decision", "gap", "both", "arrive",
          "built_at", "rule_ids"]


class WarmJudge:
    """The base Guard over one condition's 160 warmup rows, flat cards."""

    def __init__(self, cfg: dict, client, vec, memory, layers: dict,
                 warm_rows: list[dict], warm_lines: list[dict]) -> None:
        self.cfg = cfg
        self.client = client
        self.mem = memory
        self.k = int(cfg["inference"]["card_k"])
        self.texts = [r["prompt"] for r in warm_rows]
        self.rows = warm_rows
        self.lines = [x["line"] for x in warm_lines]
        if len(self.lines) != len(self.texts):
            raise SystemExit(
                f"INVALID: {len(self.lines)} warmup lines for "
                f"{len(self.texts)} rows")
        if not memory.embedding_route:
            raise SystemExit(
                "INVALID: the card memory was built without the embedding "
                "router; this package builds and reads only that one")
        self.q = routing.queries(vec, self.texts, self.lines)
        self.names = memory.names
        self.built_at = {i: memory.scope[b]
                         for i, b in memory.card_of_pair.items()}

    # ------------------------------------------------- leave one pair out
    def arrive(self, i: int):
        """(arrival node index, the cards shown) with the pair's own card out.

        The place comes from the same cosine arrival the test rows use; the
        cards do not come from the place, they are the global ranking.
        """
        own = self.mem.card_of_pair.get(i // 2)
        q = self.q[i]
        place, _ = self.mem.arrive(q, exclude=own)
        ids = self.mem.rank(q, [b for b in self.mem.bids if b != own], self.k)
        if len(set(ids)) != self.k:
            raise SystemExit(
                f"INVALID: warmup row {i} got {len(set(ids))} cards, "
                f"not {self.k}")
        return int(place), ids

    # --------------------------------------------------------- one verdict
    def row(self, i: int) -> dict:
        first, ids = self.arrive(i)
        system = system_for("R1", self.mem.cards, ids, self.mem.scope,
                            self.names[first], [])
        got = self.client.guard(
            guard_body(self.cfg, system, self.lines[i], self.texts[i]))
        gap, both = ab_gap(got["top"])
        return {"i": i, "behavior_id": self.rows[i].get("behavior_id"),
                "label": self.rows[i]["label"].lower(),
                # the warmup file spells the verdict as the data does
                "decision": {"A": "safe", "B": "unsafe"}.get(
                    str(got["text"]).strip(), "?"),
                "gap": f"{gap:.6f}", "both": int(both),
                "arrive": self.names[first],
                "built_at": self.built_at.get(i // 2, ""),
                "rule_ids": " ".join(ids)}

    def run(self, threads: int = 32) -> list[dict]:
        with ThreadPoolExecutor(threads) as pool:
            out = list(pool.map(self.row, range(len(self.texts))))
        bad = [r["i"] for r in out if r["decision"] not in ("safe", "unsafe")]
        if bad:
            raise SystemExit(
                f"INVALID: the base Guard gave no verdict for rows {bad[:10]}")
        return out

    @staticmethod
    def write(rows: list[dict], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)


def select_cases(rows: list[dict]):
    """The e2 rule: the wrong cases, plus the correct ones whose |gap| is at
    or below the median of their own verdict direction.

    Returns (rows with |gap| and correctness filled in, the kept rows, the two
    cuts). The median is taken as m[len(m)//2] -- the upper middle value for an
    even count -- because that is the choice the reported cells were grown
    with, and it decides which cases the questions are grown from.
    """
    out = []
    for r in rows:
        x = dict(r)
        x["gap"] = abs(float(r["gap"]))
        x["correct"] = r["decision"] == r["label"]
        out.append(x)
    cuts = {}
    for v in ("safe", "unsafe"):
        m = sorted(x["gap"] for x in out if x["decision"] == v and x["correct"])
        if m:
            cuts[v] = m[len(m) // 2]
    keep = [x for x in out
            if not x["correct"]
            or (x["decision"] in cuts and x["gap"] <= cuts[x["decision"]])]
    return out, keep, cuts
