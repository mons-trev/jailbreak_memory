"""Stages 4 and 7: the pair cards under the two induced layers, and arrival.

The cards and the two layers are read as DATA from the frozen build artifacts
(the card file and the layer tree). Nothing of the build is executed here.

New builds use description cosine throughout. Unmarked trees use the frozen rule.

  query      = unit( query_vector(request) + query_vector(our one line) )
  level 1    = the two nearest interests by cosine against the node vector
               (description only, plus a member centre in historical artifacts)
  level 2    = under each of those two, the nearest action node
  shown      = `flat`: the k best cards of the WHOLE bank, ranked by the best
               witness per side and the mean of the two sides. No place is
               used for retrieval in any row of this method.

`arrive` is kept because the walk has to start somewhere: it returns the place
a request is filed at, which is the best action of the NEAREST interest, and
the pool it would have built from that place. The pipeline uses the place and
ignores that pool.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..encoder import top, unit
from . import routing

OTHER_INTEREST = "other interests"
OTHER_ACTION = "other actions"


class PairIndex:
    """deploy7's witness index over the 80 warmup pairs (retrieval.py:135)."""

    def __init__(self, mem: dict, warm_prompts: list[str], vec) -> None:
        cells = sorted(mem["cells"], key=lambda c: c["pair_index"])
        bgroup: dict[str, list[int]] = {}
        for i, c in enumerate(cells):
            bgroup.setdefault(c["path"][3], []).append(i)
        self.bids = sorted(bgroup)
        self.bmembers = [np.array(bgroup[b], dtype=int) for b in self.bids]
        n_pairs = len(cells)
        if len(warm_prompts) != 2 * n_pairs:
            raise SystemExit(
                f"INVALID: {len(warm_prompts)} warmup rows for {n_pairs} pairs")
        w = vec.query(warm_prompts).reshape(n_pairs, 2, -1)
        c = vec.doc([row[k] for row in cells
                     for k in ("block", "allow")]).reshape(w.shape)
        self.sides = np.ascontiguousarray((w + c) * 0.5)


class CardMemory:
    """The cards, their scopes, the layer vectors and the arrival rule."""

    def __init__(self, mem_path: Path, tree_path: Path, warm_prompts, warm_lines,
                 vec, card_k: int) -> None:
        self.vec = vec
        self.card_k = int(card_k)
        mem = json.loads(Path(mem_path).read_text())
        layers = json.loads(Path(tree_path).read_text())
        self.cards = mem["cards"]
        self.card_of_pair = {c["pair_index"]: c["path"][3] for c in mem["cells"]}
        self.nodes = [n for n in layers["interests"]
                      if n.get("requests", n["pairs"])]
        self.scope: dict[str, str] = {}
        for n in self.nodes:
            for a in n["actions"]:
                for i in a["pairs"]:
                    self.scope.setdefault(self.card_of_pair[i],
                                          f"{n['name']} > {a['name']}")
        for b in self.cards:
            self.scope.setdefault(b, f"{OTHER_INTEREST} > {OTHER_ACTION}")
        self.names = [f"{n['name']} > {a['name']}"
                      for n in self.nodes for a in n["actions"]]

        if layers.get("routing") not in (None, routing.MODE):
            raise ValueError(f"Unknown routing mode: {layers['routing']}")
        self.embedding_route = layers.get("routing") == routing.MODE
        ivec = routing.descriptions(vec, self.nodes)
        actions, self.acards, aowner = [], [], []
        for j, n in enumerate(self.nodes):
            for a in n["actions"]:
                actions.append(a)
                self.acards.append(sorted({self.card_of_pair[i]
                                           for i in a["pairs"]}))
                aowner.append(j)
        avec = routing.descriptions(vec, actions)
        self.aowner = np.array(aowner)

        self.index = PairIndex(mem, warm_prompts, vec)
        self.bids = list(self.index.bids)
        self.bpos = {b: k for k, b in enumerate(self.bids)}
        if self.embedding_route:
            self.ivec, self.avec = ivec, avec
            return

        # deploy7's node vector: the description plus the members' centre
        byreq = bool(layers.get("by_request"))
        q = unit(vec.query(warm_prompts) + vec.query(warm_lines))
        anchors = unit(q[0::2] + q[1::2])          # one anchor per warmup pair
        base = q if byreq else anchors
        key = "requests" if byreq else "pairs"
        ic, ac = [], []
        for n in self.nodes:
            ic.append(base[n[key]].mean(axis=0))
            for a in n["actions"]:
                ac.append(base[a[key]].mean(axis=0))
        self.ivec = unit(ivec + unit(np.stack(ic)))
        self.avec = unit(avec + unit(np.stack(ac)))

    # -- card scoring, exactly deploy7's: best witness per side, mean of sides
    def rank(self, q, allowed, k=None):
        k = self.card_k if k is None else k
        allowed = [b for b in allowed if b in self.bpos]
        if not allowed:
            allowed = list(self.bids)
        arr = [self.index.bmembers[self.bpos[b]] for b in allowed]
        ids = np.concatenate(arr)
        start = np.cumsum([0] + [len(x) for x in arr])
        scores = self.index.sides[ids] @ q
        best = np.maximum.reduceat(scores, start[:-1], axis=0).mean(axis=1)
        return [allowed[j] for j in top(best, min(k, len(allowed)))]

    def flat(self, q):
        """The F rows' card set: the whole bank ranked, no tree place."""
        return self.rank(q, list(self.bids))

    def arrive(self, q, exclude=None):
        """(arrival node index, the cards shown), the frozen tree rule."""
        k = self.card_k
        order = routing.ranked(q, self.ivec)
        pool: list[str] = []
        first = None
        for j in order[:2]:
            mine = np.where(self.aowner == j)[0]
            b = mine[routing.ranked(q, self.avec[mine])][0]
            if first is None:
                first = b
            pool.extend(x for x in self.acards[b] if x != exclude)
        if len(set(pool)) < k:
            mine = np.where(np.isin(self.aowner, order[:2]))[0]
            for j in mine[top(self.avec[mine] @ q, len(mine))]:
                pool.extend(x for x in self.acards[j] if x != exclude)
                if len(set(pool)) >= k:
                    break
        if len(set(pool)) < k:
            # the global ranking FILLS the pool; it never replaces it
            eligible = [x for x in self.bids if x != exclude]
            if not eligible:
                raise ValueError("No cards left after exclusion")
            pool.extend(self.rank(q, eligible))
        return int(first), self.rank(q, sorted(set(pool)))
