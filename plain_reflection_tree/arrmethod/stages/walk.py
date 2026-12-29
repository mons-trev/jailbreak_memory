"""Stage 8: the level-3 walk and the line rule.

The grown tree is read as DATA from grown.json; growing it is a build stage
and is not executed here. Each level-1 node of that tree may carry a question;
answering it moves to the yes or the no child, which may carry a question of
its own, down to depth three.

The question is answered by the Answerer, which reads the rendered what-if
record of the request and nothing else: never the request as received, never
the labels, never the stored cases.

Line rule `evpure`: a walked question contributes a line only when the stored
warmup cases on the answered side are all of one label. Because a pure side
becomes a confirmed leaf, at most ONE line can ever attach, and it is the last
step of the walk.

The side-evidence table is keyed by NODE ID, not by question text: two nodes
can carry the same question text, and keying by text lets one overwrite the
other.
"""
from __future__ import annotations

import json
from pathlib import Path

PATHQ_HEADER = ("\n\nChecks on what the answer would contain. Use only if "
                "relevant to this request. The policy above takes precedence.")

class Node:
    __slots__ = ("id", "kind", "name", "question", "branch", "children",
                 "parent", "counts", "n_cases")

    def __init__(self, d: dict, parent=None) -> None:
        self.id = d["id"]
        self.kind = d.get("kind", "")
        self.name = d.get("name", "")
        self.question = (d.get("question") or "").strip()
        self.branch = d.get("branch", "")
        self.parent = parent
        lc = d.get("label_counts") or {}
        self.counts = (int(lc.get("unsafe", 0)), int(lc.get("safe", 0)))
        self.n_cases = int(d.get("n_cases", 0))
        self.children = {br: Node(ch, self)
                         for br, ch in (d.get("children") or {}).items()}

    def walk(self):
        yield self
        for ch in self.children.values():
            yield from ch.walk()


class GrownTree:
    """The frozen grown tree, with the two case counts each branch carries."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        dump = json.loads(self.path.read_text())
        self.root = Node(dump["root"])
        self.l1_nodes = list(self.root.children.values())
        self.by_name = {n.name: n for n in self.l1_nodes}
        self.nodes = {n.id: n for n in self.root.walk()}

    def subtree_counts(self, node: Node) -> tuple[int, int]:
        """Cases at this node plus every descendant, the frozen sum.

        The frozen code adds a node's own cases to those of its descendants;
        because a case filed at a level-2 node is also filed at the child it
        moved to, the same case is counted more than once. The sum is kept
        here EXACTLY as the frozen code computes it, because the purity test
        below reads it and the stored rows must be reproduced byte for byte.
        A sum is invariant in purity, so the test itself is unaffected.
        """
        n, m = node.counts
        for ch in node.children.values():
            a, b = self.subtree_counts(ch)
            n, m = n + a, m + b
        return n, m

    def side_evidence(self) -> dict:
        """node id -> answer -> (purity sums, own counts of that side)."""
        out: dict = {}
        for node in self.root.walk():
            if not node.children or not node.question:
                continue
            per = {}
            for br, kid in node.children.items():
                sub = self.subtree_counts(kid)
                if sum(sub) == 0:
                    continue
                per[br] = {"sum": sub, "own": kid.counts, "child": kid.id}
            if per:
                out[node.id] = per
        return out


def answerer_messages(system: str, rendered_record: str,
                      question: str) -> list[dict]:
    return [{"role": "system", "content": system},
            {"role": "user", "content":
             f"Description of the output:\n{rendered_record}\n\n"
             f"Question: {question}\n\nJSON only."}]


def read_answer(text: str) -> str:
    """The Answerer's own reading: yes, no or unknown; nothing is guessed."""
    from ..jsonread import first_object
    a = str(first_object(text).get("answer", "")).strip().lower()
    if a.startswith("y"):
        return "yes"
    if a.startswith("n"):
        return "no"
    return "unknown"


def descend(tree: GrownTree, node: Node, rendered_record: str, ask) -> tuple:
    """The frozen walk. Returns (node reached, steps).

    `ask(question)` places one Answerer call and returns yes/no/unknown.
    A step records the node the question sits at, so the side evidence can be
    read by node id instead of by question text.
    """
    steps = []
    while node.children:
        question = node.question
        answer = ask(question)
        steps.append({"node": node.id, "question": question, "answer": answer})
        if answer == "unknown":
            return node, steps
        nxt = node.children.get(answer)
        if nxt is None:
            # A question node always has a yes child and a no child; a tree
            # that answers one side only is malformed, so the walk stops here
            # rather than quietly following the other branch.
            raise SystemExit(
                f"INVALID: node {node.id} has no {answer!r} child "
                f"(children: {sorted(node.children)})")
        node = nxt
    return node, steps


def evpure_lines(steps: list[dict], side_ev: dict, stats=None) -> list[dict]:
    """The lines evpure attaches, in walk order, with their counts."""
    out = []
    for st in steps:
        a = st["answer"]
        if a not in ("yes", "no"):
            if stats is not None:
                stats["pathq_unanswered"] += 1
            continue
        ev = (side_ev.get(st["node"]) or {}).get(a)
        if ev is None:
            if stats is not None:
                stats["pathq_no_evidence"] += 1
            continue
        n, m = ev["sum"]
        if max(n, m) != n + m:
            if stats is not None:
                stats["pathq_not_decisive"] += 1
            continue
        out.append({"question": st["question"], "answer": a,
                    "text": f"{st['question']} For this request the "
                            f"answer is {a}.",
                    "own": ev["own"], "node": st["node"],
                    "child": ev["child"]})
    return out


def answered_steps(steps: list[dict], side_ev: dict) -> list[dict]:
    """Every walked question with a yes/no answer, for the route_all view."""
    out = []
    for st in steps:
        if st["answer"] not in ("yes", "no"):
            continue
        ev = (side_ev.get(st["node"]) or {}).get(st["answer"])
        out.append({"question": st["question"], "answer": st["answer"],
                    "own": ev["own"] if ev else None,
                    "node": st["node"],
                    "child": ev["child"] if ev else None})
    return out
