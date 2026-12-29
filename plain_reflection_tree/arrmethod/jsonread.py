"""Reading a JSON answer out of a model reply.

The same reader the frozen runs used (wit/llm.py:200 and wit/agents.py:25), so
a reply that parsed there parses here and an answer that did not parse there
does not parse here either. A reply that carries no JSON object yields an empty
dict; the caller decides what that means and never substitutes a default
answer silently.
"""
from __future__ import annotations

import json


def extract(text: str):
    """The first balanced JSON object or array in a reply, or None."""
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start < 0:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:               # noqa: BLE001
                        break
    return None


def first_object(text: str) -> dict:
    """The first JSON object of a reply as a dict; {} when there is none."""
    o = extract(text)
    if isinstance(o, dict):
        return o
    if isinstance(o, list):
        for x in o:
            if isinstance(x, dict):
                return x
    return {}
