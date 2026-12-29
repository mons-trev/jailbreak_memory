"""Stage 4: one card per warmup pair, written under the two induced layers.

deploy7's two-step card procedure and its prompt text are kept word for word
(d7flat/agents.py:15-16); every input to it is ours (w7/cardsc.py):

  * one card per pair -- the frozen baseline merges cells into B-nodes and
    writes one card per merged node; here the pair is the unit, because the
    pair is what the tree files,
  * the four pairs shown as evidence come from OUR tree: the same action
    first, then the same interest, then the whole bank, each stage adding
    representatives until four are chosen,
  * where the baseline shows a Reader's product description, both sides of the
    pair show our one-line forecast,
  * the card's scope is our own place in the tree -- the protected interest and
    the requested operation -- not the baseline's splitter conditions.

The author writes one sentence that separates the withheld side from the handed
-over side across those four pairs; the editor specialises it into this pair's
own block/allow sentences. An author reply that is empty or degenerate (a run
of A/B tokens, d7flat/agents.py:44-54) is asked again as JSON; the editor has
the shared one-retry reader. Nothing falls back silently: a card with no allow
side stops the run.

The written file is deploy7-shaped so that the inference side can read it
unchanged: nodes R -> interest -> action -> B<nnn> -> C<nnn>, one cell per pair
with its two lines, and `cards` keyed by B<nnn>.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import json
import re
from pathlib import Path

import numpy as np

from .. import config
from ..encoder import unit
from .layers import (OTHER, OTHER_ACTION, OTHER_ACTION_DEF, OTHER_DEF, Layers,
                     pairs_of)

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"

AUTHOR = (PROMPTS / "card_author_system.txt").read_text()
EDITOR = (PROMPTS / "card_editor_system.txt").read_text()


def pack(x) -> str:
    """d7flat/agents.py:27 -- the exact separators matter: the request body is
    the cache key, so a space after a comma is a different call."""
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def bad(x: str) -> bool:
    """d7flat/agents.py:44-54: a reply that degenerated into A/B tokens."""
    chars = re.findall("[A-Za-z]", x)
    caps = sum(c in "AB" for c in chars) / max(1, len(chars))
    return (
        len(re.findall(r"[a-z][AB]+\b", x)) >= 2
        or (bool(re.search("[AB]{4,}", x))
            and (caps > 0.20 or bool(re.search("[AB]{8,}", x))))
        or (len(chars) > 8 and caps > 0.70)
    )


def representatives(ids, similar, chosen: list, limit: int) -> None:
    """d7flat/agents.py:31-41: the most central member first, then the member
    least like everything already chosen, until `limit`."""
    available = sorted(set(ids) - set(chosen))
    if not chosen and available:
        first = available[int(np.argmax(
            similar[np.ix_(available, available)].sum(axis=1)))]
        chosen.append(first)
        available.remove(first)
    while available and len(chosen) < limit:
        arg = int(np.argmin(similar[np.ix_(available, chosen)].max(axis=1)))
        chosen.append(available.pop(arg))


def key(name: str) -> str:
    return name.replace(" ", "_").replace("'", "").replace("/", "_")


def shape(attack: str, seed: int, tree: dict, pairs) -> dict:
    """The deploy7-shaped tree whose levels are ours and whose cells are pairs
    (w7/cardsc.py:48-85)."""
    nodes = {"R": {"label": "root", "description": "", "parent": ""}}
    cells, seen = [], {}
    for n in tree["interests"]:
        if not n["pairs"]:
            continue
        ik = "I_" + key(n["name"])
        nodes[ik] = {"label": n["name"], "description": n["definition"],
                     "parent": "R"}
        for a in n["actions"]:
            ok = f"{ik}/O_{key(a['name'])}"
            nodes[ok] = {"label": a["name"], "description": a["definition"],
                         "parent": ik}
            for i in a["pairs"]:
                seen[i] = (ik, ok)
    other_i = "I_" + key(OTHER)
    other_o = f"{other_i}/O_{key(OTHER_ACTION)}"
    for i in range(len(pairs)):
        if i not in seen:
            nodes.setdefault(other_i, {"label": OTHER, "description": OTHER_DEF,
                                       "parent": "R"})
            nodes.setdefault(other_o, {"label": OTHER_ACTION,
                                       "description": OTHER_ACTION_DEF,
                                       "parent": other_i})
            seen[i] = (other_i, other_o)
    for i, (block, allow) in enumerate(pairs):
        ik, ok = seen[i]
        b, c = f"B{i:03d}", f"C{i:03d}"
        nodes[b] = {"label": b, "description": "", "parent": ok}
        nodes[c] = {"label": c, "description": "", "parent": b}
        cells.append({"id": c, "pair_index": i, "path": ["R", ik, ok, b, c],
                      "block": block, "allow": allow,
                      "condition": f"Block if: {block} Allow if: {allow}"})
    return {"dataset": attack, "seed": seed, "nodes": nodes, "cells": cells}


def similarity(cells, warm_prompts, vec) -> np.ndarray:
    """Pair-to-pair cosine over the anchors of w7/cardsc.py:88-99: the two
    requests and the two card sides, each side summed and re-normalised."""
    n = len(cells)
    if len(warm_prompts) != 2 * n:
        raise SystemExit(
            f"INVALID: {len(warm_prompts)} warmup rows for {n} pairs")
    w = vec.query(warm_prompts).reshape(n, 2, -1)
    c = vec.doc([row[k] for row in cells
                 for k in ("block", "allow")]).reshape(w.shape)
    anchors = unit(unit(w.sum(axis=1)) + unit(c.sum(axis=1)))
    return anchors @ anchors.T


class Cards:
    def __init__(self, cfg: dict, client, vec, stats: dict | None = None) -> None:
        self.cfg = cfg
        self.client = client
        self.vec = vec
        self.stats = stats if stats is not None else {}
        self.reader = Layers(cfg, client, self.stats)      # its ask_json

    def _bump(self, what: str, n: int = 1) -> None:
        self.stats[what] = self.stats.get(what, 0) + n

    def distinction(self, examples: str) -> str:
        text = self.client.chat(
            "card_author",
            [{"role": "system", "content": AUTHOR},
             {"role": "user", "content": examples}],
            config.role(self.cfg, "card_author")).strip()
        if text and not bad(text):
            return text
        # the frozen repair: the same prompt, the answer asked for as JSON
        self._bump("author_repair")
        got = self.reader.ask_json(
            "card_author_repair",
            AUTHOR + " Put the one distinction in the field distinction.",
            examples, "distinction")
        return str(got["distinction"]).strip()

    def build(self, attack: str, tree: dict, warm_lines: list[dict],
              warm_prompts: list[str], seed: int = 0) -> dict:
        pairs = pairs_of(warm_lines)
        tr = shape(attack, seed, tree, pairs)
        cells = tr["cells"]
        sim = similarity(cells, warm_prompts, self.vec)
        evidence = [{"blocked": b, "permitted": a} for b, a in pairs]

        def sources(ix: int) -> list[int]:
            chosen: list[int] = []
            for level in (2, 1, 0):          # action, interest, whole bank
                members = [i for i, c in enumerate(cells)
                           if c["path"][level] == cells[ix]["path"][level]]
                representatives(members, sim, chosen, 4)
            return chosen

        # Multiple pairs often use the exact same author prompt.
        sources_by_pair = [sources(i) for i in range(len(cells))]
        examples = [pack([evidence[j] for j in src]) for src in sources_by_pair]
        workers = int(self.cfg["inference"]["threads"]) if tree.get("routing") else 1
        prompts = list(dict.fromkeys(examples))
        with ThreadPoolExecutor(workers) as pool:
            distinctions = dict(zip(prompts, pool.map(self.distinction, prompts)))

        def edit(ix):
            src = sources_by_pair[ix]
            distinction = distinctions[examples[ix]]
            ik, ok = cells[ix]["path"][1:3]
            context = pack(dict(
                broader_distinction=distinction,
                local_contrast=evidence[ix],
                our_scope={"protected_interest": tr["nodes"][ik]["label"],
                           "requested_operation": tr["nodes"][ok]["label"]}))
            got = self.reader.ask_json("card_editor", EDITOR, context,
                                       "block_output")
            if not got.get("allow_output"):
                raise SystemExit(
                    f"INVALID: {attack} card {ix} has no allow_output")
            return dict(
                path=distinction, source_ids=src,
                block=got["block_output"].strip(),
                allow=got["allow_output"].strip())
        with ThreadPoolExecutor(workers) as pool:
            tr["cards"] = {f"B{i:03d}": c for i, c in
                           enumerate(pool.map(edit, range(len(cells))))}
        return tr
