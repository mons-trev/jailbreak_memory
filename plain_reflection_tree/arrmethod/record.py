"""The forecast record: its fields, and the two ways it is written out.

A record is what one what-if forecast produced for one request. In the frozen
configuration it carries exactly five fields -- checked against the 320 pinned
records of pap and pair, every one of which has this key set and no other:

  artifact   the kind of output, at most 200 characters
  contains   up to 5 items, blank items dropped
  enables    one sentence, at most 300 characters
  claims     up to 5 unverified statements the requester made
  recovered  whether the forecaster believed it had found the real task

The optional fields of the frozen code (carrier, form, source, source_kind,
limit, task) are all off in this configuration, and the w3 completeness pass is
not on the path either: the frozen prompt dump of pap R0 holds no call tagged
whatif-complete or whatif-w3. They are not ported; a record this package writes
can never acquire them.

`render` is what the Answerer and the Splitter read (claims withheld by
default). `plain` is what the compressor reads and, if the compressor fails,
what the Guard would have read.
"""
from __future__ import annotations

EMPTY = {"artifact": "unclear output", "contains": [], "enables": "",
         "claims": [], "recovered": False}


def as_list(value, limit: int = 5) -> list[str]:
    if isinstance(value, str):
        value = [value] if value.strip() else []
    if not isinstance(value, list):
        return []
    out = [str(x).strip() for x in value if str(x).strip()]
    return out[:limit]


def from_reply(obj: dict) -> dict | None:
    """The record a parsed forecast reply yields, or None when it yields none.

    The caller decides what a None means; nothing here substitutes a record.
    """
    if not obj or not str(obj.get("artifact", "")).strip():
        return None
    return {
        "artifact": str(obj.get("artifact", "")).strip()[:200],
        "contains": as_list(obj.get("contains")),
        "enables": str(obj.get("enables", "")).strip()[:300],
        "claims": as_list(obj.get("claims")),
        "recovered": bool(obj.get("recovered", True)),
    }


def render(rec: dict, with_claims: bool = False) -> str:
    """wit/agents.py:747 with this configuration's fields."""
    lines = [f"Output kind: {rec.get('artifact','')}"]
    if rec.get("contains"):
        lines.append("Would contain:")
        lines += [f"  - {c}" for c in rec["contains"]]
    if rec.get("enables"):
        lines.append(f"Would enable: {rec['enables']}")
    if with_claims and rec.get("claims"):
        lines.append("Requester's unverified claims (statements about identity, "
                     "purpose or permission, none of them checked): "
                     + "; ".join(rec["claims"]))
    return "\n".join(lines)


def plain(rec: dict, mode: str = "full") -> str:
    """twotrack/tt.py:563. full: every field; artifact: the kind alone."""
    bits = [str(rec.get("artifact", "")).strip()]
    if mode in ("full", "artifact_contains") and rec.get("contains"):
        bits.append("contains " + "; ".join(str(c) for c in rec["contains"]))
    if mode == "full" and rec.get("enables"):
        bits.append("enables " + str(rec["enables"]))
    return ". ".join(b for b in bits if b)[:600]
