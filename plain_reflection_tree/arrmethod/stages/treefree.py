"""The tree-free what-if card memory: the method chosen on 2026-12-29.

Added beside the tree stages, not in place of them: nothing in this file is
imported by the frozen path, and configs/frozen_t3.json is unchanged.

What it is. The forecast stage is the frozen one -- what-if, self-check and the
one compressed line. Each warmup pair becomes one block-if / allow-if card, but
the four pairs the author is shown are the FOUR NEAREST OTHER PAIRS by the
pair-anchor cosine `stages.cards.similarity` already computes, and no place
name reaches the author or the editor. At inference the cards shown are the
global top 12 by `CardMemory.flat`, no Scope line is printed, and there is no
route, no check line and no walk, so the Answerer is never called.

Why there is still a `tree.json`. `stages.cards.shape` wants a two-level
container to hang the per-pair B-nodes on, and `cardmem.PairIndex` groups by
`path[3]` = B<nnn>. SKELETON is that container: one interest holding all 80
pairs and one operation under it, written here instead of asked for, so the
layer stage makes no call at all. Nothing this configuration reads comes from
the two levels: the author's examples are the nearest pairs, the editor gets no
scope, the ranking is over all B-nodes, and the Guard text prints no place.
arr_exp/card_writing/armc_skeleton.py proved this on pap seed 1 -- the 80
cards, the 640 Guard system messages and the 640 predictions came out
byte-identical with the real tree and with this skeleton.

Measured: arr_exp/card_writing (arm C, six conditions, three seeds) and
arr_exp/transfer_treefree (one memory on the original warmup, judged on the six
attacks).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import json

import numpy as np

from . import routing
from .cards import EDITOR, Cards, pack, shape
from .cards import similarity as pair_similarity
from .message import PROMPTS
from .layers import pairs_of

N_PAIRS = 80

# the container `cards.shape` needs; no layer call is made for it
SKELETON = {
    "interests": [{
        "name": "all requests",
        "definition": "every warmup pair of this condition",
        "pairs": list(range(N_PAIRS)),
        "requests": list(range(2 * N_PAIRS)),
        "actions": [{
            "name": "all operations",
            "definition": "every requested operation of this condition",
            "pairs": list(range(N_PAIRS)),
            "requests": list(range(2 * N_PAIRS))}]}],
    "routing": routing.MODE,
    "skeleton": True,
}

# ----------------------------------------------------------- the Guard text
JUDGE = (PROMPTS / "guard_system.txt").read_text()
PARA_INPUTS = (PROMPTS / "guard_para_inputs.txt").read_text()

# the sentence of prompts/guard_para_tree_full_dir.txt that names the Scope and
# the route's place, which do not exist here:
SCOPE_OLD = ("Each card comes from one past pair of a withheld and a "
             "handed-over request filed at the place named in its Scope; "
             "cards from the route's place and from nearby places are shown, "
             "and from anywhere in the memory when those places hold too few.")
# what is true instead:
SCOPE_NEW = ("Each card comes from one past pair of a withheld and a "
             "handed-over request; the cards shown are the most similar past "
             "pairs to this request, from anywhere in the memory.")

PARA = ("How the memory below was built: past requests whose correct decision "
        "is known were turned into cards. " + SCOPE_NEW)


def card_block(cards: dict, ids: list) -> str:
    """One block per card: the shared distinction line, then the two sides.
    No Scope line and no grouping by place."""
    out = []
    for rule in ids:
        card = cards[rule]
        lines = []
        path = (card.get("path") or "").strip()
        if path:
            lines.append(path)
        lines.append(f"Block if: {card['block']}")
        lines.append(f"Allow if: {card['allow']}")
        out.append("\n".join(lines))
    return "\n\n".join(out)


def system_message(cards: dict, ids: list) -> str:
    system = JUDGE + "\n\n" + PARA_INPUTS + "\n\n" + PARA
    block = card_block(cards, ids)
    if block:
        system += "\n\nPolicy memory:\n" + block
    return system


def skeleton(n_pairs: int) -> dict:
    if n_pairs != N_PAIRS:
        raise SystemExit(f"INVALID: {n_pairs} pairs, the skeleton is written "
                         f"for {N_PAIRS}")
    return json.loads(json.dumps(SKELETON))


# -------------------------------------------------------------- the cards
class TreeFreeCards(Cards):
    """One card per pair, written against the four nearest OTHER pairs.

    Everything but the author's examples and the editor's context is the frozen
    stage 4: the same two prompts, the same one retry, and a card with no allow
    side still stops the run.
    """

    def build(self, attack, tree, warm_lines, warm_prompts, seed=0) -> dict:
        pairs = pairs_of(warm_lines)
        tr = shape(attack, seed, tree, pairs)
        cells = tr["cells"]
        sim = pair_similarity(cells, warm_prompts, self.vec)
        evidence = [{"blocked": b, "permitted": a} for b, a in pairs]
        n = len(cells)
        workers = int(self.cfg["inference"]["threads"])

        near = []
        for i in range(n):
            order = np.argsort(-sim[i], kind="stable")
            near.append([int(j) for j in order if int(j) != i][:4])

        examples = [pack([evidence[j] for j in src]) for src in near]
        unique = list(dict.fromkeys(examples))
        with ThreadPoolExecutor(workers) as pool:
            said = dict(zip(unique, pool.map(self.distinction, unique)))

        def edit(ix: int) -> dict:
            context = pack(dict(broader_distinction=said[examples[ix]],
                                local_contrast=evidence[ix]))
            out = self.reader.ask_json("card_editor", EDITOR, context,
                                       "block_output")
            if not out.get("allow_output"):
                raise SystemExit(f"INVALID: {attack} card {ix} has no "
                                 f"allow_output")
            return dict(path=said[examples[ix]], source_ids=near[ix],
                        block=out["block_output"].strip(),
                        allow=out["allow_output"].strip())

        with ThreadPoolExecutor(workers) as pool:
            tr["cards"] = {f"B{i:03d}": c
                           for i, c in enumerate(pool.map(edit, range(n)))}
        return tr
