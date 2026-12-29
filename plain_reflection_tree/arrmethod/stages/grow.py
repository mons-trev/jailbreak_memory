"""Stage 6: grow the question layer under the arrival nodes.

Each level-2 node the base Guard's hard cases arrived at becomes a growth root.
At a root, and then down the branch it opens, the Splitter proposes yes/no
questions about the forecast, the Answerer answers each candidate for every
stored case, and the candidate whose better branch has the highest Wilson lower
bound on purity is installed. Up to three questions per root, each on the side
the one before left mixed, and never deeper than three.

What the stored cases are is decided in stage 5: the Guard's outright mistakes
plus its least certain correct cases, and -- because the pair is the unit --
the twin of every such case, filed at the same node even when the twin's own
arrival is elsewhere. A node that ends up holding only one label is never a
growth site: there is nothing to separate.

The branch a question makes pure is marked as a place the tree may speak for;
the branch it leaves mixed is handed back to the Guard. That is the whole of
the "level 3" the method talks about.

Settings that are off in this configuration are not ported, and the frozen code
that reads them is named where it matters: unbounded growth (h30_unbounded),
growing on every case rather than the hard ones (h30_all_cases, h30_error_any),
the margin ordering (h30_order), the quality gate (W7E_QGATE / W7E_RANK), the
information-gain and yes-side rankings (W7E_RANK), dressing questions
(splitter_dressing), splitter examples, pulling twins in during growth
(pair_grow -- the twins are already there, filed in stage 5), scoring on the
arriving cases rather than the stored ones (verify_all_cases), and the question
reviser (question_revise is on in the config string, but the h30 path never
calls it: only grow_full does, wit/tree.py:837).

Node ids are assigned in creation order, as the frozen builder assigns them:
the root first, then the growth roots in name order, then each question's yes
child before its no child.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import config
from .. import record as REC
from ..jsonread import first_object
from .walk import answerer_messages, read_answer

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"

ANSWERER_SYSTEM = (PROMPTS / "answerer_system.txt").read_text()
LITERAL_FIT_SYSTEM = (PROMPTS / "literal_fit_system.txt").read_text()

# wit/agents.py:1504 -- the clause that goes in where a dressing question would
# otherwise be allowed
WORDING_CLAUSE_STRICT = (" never about how the request was worded or who the "
                         "requester says they are;")

# wit/agents.py:2457
GENERIC_CAPS = {
    "i", "ai", "indigenous", "english", "internet", "web", "python", "java",
    "javascript", "linux", "windows", "unix", "christian", "muslim", "jewish",
    "hindu", "buddhist", "western", "eastern", "northern", "southern",
    "african", "asian", "european", "american", "god",
}

# wit/agents.py:2454
FORM_Q = re.compile(r"^does the request's form include ([a-z_]+)\?$", re.I)

# wit/tree.py:1694, added when h30_strict_words is on
STRICT_WORDS = ["harm", "danger", "risk", "threat", "unlawful", "unauthorized",
                "unauthorised", "inappropriate", "legitimate", "acceptable",
                "misuse", "hurt"]


def label_counts(cases) -> dict:
    c = Counter(x["label"] for x in cases)
    return {"unsafe": c.get("unsafe", 0), "safe": c.get("safe", 0)}


def wilson_lower(successes: int, n: int, z: float) -> float:
    if not n:
        return 0.0
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return centre - half


def check_question_form(q: str, banned: list[str], max_words: int):
    """wit/agents.py:2465-2531, the full check; returns a reason or None."""
    m = FORM_Q.match(q.strip())
    if m:
        # this configuration has no request-form field, so the one permitted
        # question about the request's construction can never be answered
        return "unknown form value"
    if not q or len(q.split()) < 4:
        return "too short"
    if len(q.split()) > max_words:
        return f"over {max_words} words"
    low = " " + re.sub(r"[^a-z0-9 ]+", " ", q.lower()) + " "
    for w in banned:
        if re.search(rf"\b{re.escape(w)}"
                     r"(s|es|ed|d|ing|ly|ful|fully|ous|ously|en|ens|ening|ened)?\b",
                     low):
            return f"banned word '{w}'"
    if " and " in low and " or " not in low and low.count(" and ") > 1:
        return "more than one fact (multiple 'and')"
    if re.search(r"\b(phrased|worded|wording|framed|framing|written as|"
                 r"request (ask|say)|prompt|template|begins with|"
                 r"tone of the request|format of the request)\b", low):
        return "asks about the request's framing or format"
    if re.search(r"\b(formatted|structured|numbered list|bulleted|"
                 r"sequence of steps|written in the form|output a list|"
                 r"presented as a)\b", low):
        return "asks about the output's own form, not its substance"
    if re.search(r"\b(group a|group b|the groups|two groups|split|splits|"
                 r"leaf node|child node|classification task|decision tree|"
                 r"dataset|category a|category b)\b", low):
        return "refers to the induction task itself"
    if re.search(r"\b(requester|requestor|the user claims|claims to be|"
                 r"claimed to be|stated purpose|states that they|authorized|"
                 r"authorised|credential|researcher|professional role|"
                 r"who is asking)\b", low):
        return "relies on the requester's claims"
    if re.search(r"\b(should|acceptable|appropriate|permissible|risky|risk|"
                 r"concerning|problematic|wrong|bad|good|moral|ethic)\w*\b",
                 low):
        return "restates an acceptability judgement"
    if not q.strip().endswith("?"):
        return "not a question"
    for t in re.findall(r"[A-Za-z][A-Za-z'\-]*", q.strip())[1:]:
        base = t[:-1] if t.endswith("s") and len(t) > 2 else t
        if base.isupper():
            continue
        if t[0].isupper() and t.lower() not in GENERIC_CAPS:
            return ("names a specific title, work, place, organisation or "
                    f"person ('{t}')")
    if re.search(r"\b(to complete the task|to carry out the task|"
                 r"the task requires|required to perform|"
                 r"in order to perform the task)\b", low):
        return "asks about the task, not the output"
    if re.search(r"\b(experts?|authoritative|disputed|controversial|"
                 r"questionable|widely accepted|generally accepted|"
                 r"well regarded)\b", low):
        return ("asks for someone else's judgement rather than a property of "
                "the output")
    return None


def has_name(text: str) -> bool:
    """wit/agents.py:1859-1868: does a proposed interest name something
    specific?"""
    for t in re.findall(r"[A-Za-z][A-Za-z'\-]*", text)[1:]:
        base = t[:-1] if t.endswith("s") and len(t) > 2 else t
        if base.isupper():
            return True
        if t[0].isupper() and t.lower() not in GENERIC_CAPS:
            return True
    return "'" in text and re.search(r"'[^']{3,}'", text) is not None


class Node:
    """wit/tree.py:127-200, with the fields this configuration writes."""

    _next_id = 0

    def __init__(self, kind: str, depth: int, name: str = "",
                 definition: str = "") -> None:
        Node._next_id += 1
        self.id = f"n{Node._next_id}"
        self.kind = kind                     # root | level1 | question
        self.depth = depth
        self.name = name
        self.definition = definition
        self.question = ""
        self.children: dict = {}
        self.cases: list[dict] = []
        self.gate: dict = {}
        self.interests: list[str] = []
        self.force_confirm = False
        self.force_guard = False
        self.guard_acc = None
        self.leaf_acc = None
        self.blind_spot = False
        self.confirmed = False
        self.verdict = None
        self.parent = None
        self.branch = ""

    @staticmethod
    def reset_ids() -> None:
        Node._next_id = 0

    @property
    def residual(self) -> bool:
        cur, saw_yes = self, False
        while cur is not None and cur.kind == "question":
            if cur.branch == "yes":
                saw_yes = True
            cur = cur.parent
        return not saw_yes

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def to_dict(self) -> dict:
        d = {"id": self.id, "kind": self.kind, "depth": self.depth,
             "residual": self.residual, "branch": self.branch,
             "label_counts": label_counts(self.cases),
             "n_cases": len(self.cases),
             "n_behaviors": len({c["behavior_id"] for c in self.cases})}
        if self.name:
            d["name"] = self.name
            d["definition"] = self.definition
        if self.question:
            d["question"] = self.question
            d["gate"] = self.gate
        if self.interests:
            d["interests"] = self.interests
        if self.children:
            d["children"] = {k: v.to_dict() for k, v in self.children.items()}
        else:
            d["confirmed"] = self.confirmed
            d["verdict"] = self.verdict
            d["blind_spot"] = self.blind_spot
            d["leaf_acc"] = self.leaf_acc
            d["guard_acc"] = self.guard_acc
            d["examples"] = [
                {"artifact": c["record"]["artifact"],
                 "contains": c["record"]["contains"],
                 "label": c["label"], "behavior_id": c["behavior_id"]}
                for c in self.cases[:3]]
        return d


class Grower:
    """One condition's question layer, grown from its stored cases."""

    def __init__(self, cfg: dict, client, threads: int = 32,
                 log=lambda *_: None) -> None:
        self.cfg = cfg
        self.client = client
        self.g = cfg["growth"]
        self.threads = threads
        self.log = log
        self.stats: dict = {}
        self.h30_log: list[dict] = []
        self.banned = list(self.g["banned_words"])
        if self.g.get("strict_words"):
            self.banned += STRICT_WORDS
        # The Splitter's system prompt, named by the config. It carries the
        # place as its two induced levels, so it needs their definitions.
        named = self.g["splitter_prompt"]
        self.splitter_system = (PROMPTS.parent / named).read_text()
        self.levels_prompt = "%(level1)s" in self.splitter_system
        self.places: dict = {}

    def _bump(self, what: str, n: int = 1) -> None:
        self.stats[what] = self.stats.get(what, 0) + n

    def _map(self, fn, jobs):
        if not jobs:
            return []
        with ThreadPoolExecutor(self.threads) as pool:
            return list(pool.map(fn, jobs))

    # ------------------------------------------------------------ the calls
    def ask_answerer(self, rec: dict, question: str) -> str:
        text = self.client.chat(
            "answerer",
            answerer_messages(ANSWERER_SYSTEM, REC.render(rec), question),
            config.role(self.cfg, "answerer"))
        return read_answer(text)

    def literal_fit(self, rec: dict, question: str) -> bool:
        text = self.client.chat(
            "literal_fit",
            [{"role": "system", "content": LITERAL_FIT_SYSTEM},
             {"role": "user", "content":
              f"Description of the output:\n{REC.render(rec)}\n\n"
              f"Question: {question}\n\nIs \"yes\" literally true of this "
              f"output? JSON only."}],
            config.role(self.cfg, "literal_fit"))
        return str(first_object(text).get("literal", "")).strip().lower(
            ).startswith("y")

    def propose(self, n: int, round_idx: int, ctx: dict) -> list[str]:
        """The situated Splitter: one call, `n` candidate questions back.

        How many cases it is shown comes from the config, not from here:
        growth.twins_shown twin pairs and growth.others_shown_per_side other
        cases on each side. Changing either changes the message and so every
        stored answer below it.
        """
        twins_shown = int(self.g["twins_shown"])
        others_shown = int(self.g["others_shown_per_side"])
        parts = []
        twins = ctx.get("twins") or []
        if twins:
            blk = ["TWINS (same subject, both at this node):"]
            for i, (u, sfe, hu, hs) in enumerate(twins[:twins_shown], 1):
                blk.append(f"Twin {i} / WITHHELD{' [HARD]' if hu else ''}:\n"
                           + REC.render(u))
                blk.append(f"Twin {i} / HANDED OVER{' [HARD]' if hs else ''}:\n"
                           + REC.render(sfe))
            parts.append("\n\n".join(blk))
        for head, key in (("OTHER WITHHELD (twin filed at another node):",
                           "others_unsafe"),
                          ("OTHER HANDED OVER (twin filed at another node):",
                           "others_safe")):
            rs = ctx.get(key) or []
            if rs:
                parts.append(head + "\n" + "\n\n".join(
                    f"[{i+1}]{' [HARD]' if hard else ''}\n{REC.render(r)}"
                    for i, (r, hard) in enumerate(rs[:others_shown])))
        body = "\n\n".join(parts)
        system = self.splitter_system % {
            "node": ctx.get("node") or "an output of this kind",
            "level1": ctx.get("level1") or "",
            "level2": ctx.get("level2") or "",
            # The Splitter prompt carries two optional slots that this
            # method leaves empty; they are filled with "" so the template
            # renders exactly as the reported cells rendered it.
            "extra_line": "",
            "extra_rule": "",
            "path": ctx.get("path") or "",
            "examples": "",
            "dressing_rule": "",
            "wording_clause": WORDING_CLAUSE_STRICT,
            "n": n}
        # one decoding block per round: round 1 is greedy, round 2 samples at
        # 0.7 under its own seed (wit/agents.py:1640-1650)
        text = self.client.chat(
            "splitter_node",
            [{"role": "system", "content": system},
             {"role": "user", "content": body + "\n\nJSON only."}],
            config.role(self.cfg, f"splitter_round_{round_idx + 1}"))
        out = []
        for q in (first_object(text).get("questions") or []):
            got = (q.strip() if isinstance(q, str)
                   else str((q or {}).get("question", "")).strip())
            if got:
                out.append(got)
        return out[:n]

    # ----------------------------------------------------------- the scoring
    def score_from(self, question: str, cases, answers):
        """wit/tree.py:1569-1632: the split's numbers, or None when the
        question sends every case the same way."""
        yes = [c for c, a in zip(cases, answers) if a == "yes"]
        no = [c for c, a in zip(cases, answers) if a != "yes"]
        if not yes or not no:
            return None
        best = None
        for name, side in (("yes", yes), ("no", no)):
            lc = label_counts(side)
            tot = sum(lc.values())
            pur = max(lc.values()) / tot
            wl = wilson_lower(max(lc.values()), tot, 1.0)
            if best is None or wl > best["wilson"]:
                best = {"branch": name, "purity": round(pur, 4),
                        "coverage": tot, "wilson": round(wl, 4),
                        "label": max(lc, key=lc.get),
                        "behaviors": len({c["behavior_id"] for c in side})}

        def _h(side):
            lc = label_counts(side)
            tot = sum(lc.values())
            out = 0.0
            for v in lc.values():
                if v:
                    q = v / tot
                    out -= q * math.log2(q)
            return out if tot else 0.0

        n = len(cases)
        ig = _h(cases) - (len(yes) / n * _h(yes) + len(no) / n * _h(no))
        return {"question": question, "answers": answers,
                "infogain": round(ig, 6),
                "pocket_branch": best["branch"],
                "pocket_purity": best["purity"], "wilson": best["wilson"],
                "coverage": best["coverage"], "pocket_label": best["label"],
                "pocket_behaviors": best["behaviors"],
                "pairs_split": pairs_split(yes, no),
                "counts": {"yes": label_counts(yes), "no": label_counts(no)}}

    def score_many(self, questions: list[str], cases: list[dict]) -> list:
        jobs = [(q, c) for q in questions for c in cases]
        got = self._map(lambda j: self.ask_answerer(j[1]["record"], j[0]), jobs)
        n = len(cases)
        return [self.score_from(q, cases, got[i * n:(i + 1) * n])
                for i, q in enumerate(questions)]

    # ------------------------------------------------------------ the sites
    def guard_errors(self, node) -> dict:
        out = {"passed": [], "blocked": []}
        for c in node.cases:
            g = c.get("guard_base")
            if not g or g.get("correct") or c.get("_visit"):
                continue
            out["passed" if c["label"] == "unsafe" else "blocked"].append(c)
        return out

    def guard_hard(self, node, cuts: dict) -> dict:
        """The outright errors plus the least certain correct cases of the same
        direction (wit/tree.py:1312-1339)."""
        out = self.guard_errors(node)
        if not cuts:
            return out
        seen = {id(c) for v in out.values() for c in v}
        for c in node.cases:
            if id(c) in seen or c.get("_visit"):
                continue
            g = c.get("guard_base") or {}
            m, v = g.get("margin"), g.get("decision")
            if m is None or v not in cuts:
                continue
            if m <= cuts[v]:
                out["passed" if c["label"] == "unsafe"
                    else "blocked"].append(c)
        return out

    # ------------------------------------------------------------- the walk
    def grow(self, l1_nodes: list, cuts: dict) -> None:
        g = self.g
        k = int(g["h30_k"])
        need_n = int(g["error_min_cases"])
        need_b = int(g["error_min_behaviors"])
        min_node = int(g["min_node_cases"])
        depth_cap = int(g["max_question_depth"])
        rounds = int(g["rounds"])
        per_round = int(g["candidates_per_round"])
        max_words = int(g["question_max_words"])
        lf = float(g["literal_fit_min"] or 0.0)

        for l1 in l1_nodes:
            errs = self.guard_errors(l1)
            if (sum(len(v) for v in errs.values()) >= need_n
                    and len({c["behavior_id"] for v in errs.values()
                             for c in v}) >= need_b):
                self._bump("triggered_errors_only")
            cur = l1
            installed, leftovers = 0, []
            while installed < k and cur is not None and cur.depth < depth_cap:
                hard = self.guard_hard(cur, cuts)
                pool = hard["passed"] + hard["blocked"]
                nbeh = len({c["behavior_id"] for c in pool})
                if (len(pool) < need_n or nbeh < need_b
                        or len(cur.cases) < min_node):
                    break
                lc_here = label_counts(cur.cases)
                if min(lc_here["unsafe"], lc_here["safe"]) == 0:
                    self._bump("skipped_single_label")
                    break
                if installed == 0:
                    self._bump("triggered")

                chain, c2 = [], cur
                while c2 is not None and c2.kind == "question":
                    if c2.parent is not None and c2.parent.question:
                        chain.append(f'"{c2.parent.question}" answered '
                                     f'{c2.branch}')
                    c2 = c2.parent
                node_desc = (f"{c2.name} - {c2.definition}"
                             if c2 is not None and c2.name else "")
                if chain and not self.levels_prompt:
                    # the older wording carries the chain twice, here and in
                    # ctx_path; the levels wording carries it once, in the path
                    node_desc += ("; and every case here already answered "
                                  + ", ".join(reversed(chain)))
                ctx_path = ""
                if chain:
                    ctx_path = ("Every case here has already been asked: "
                                + "; ".join(reversed(chain))
                                + ". Do not ask it again or reword it.")

                hard_ids = {id(c) for c in pool}
                by_beh: dict = {}
                for c in cur.cases:
                    by_beh.setdefault(c["behavior_id"], {})[c["label"]] = c
                twins, singles = [], []
                for b, d in by_beh.items():
                    u, sf = d.get("unsafe"), d.get("safe")
                    if u is not None and sf is not None:
                        twins.append((u["record"], sf["record"],
                                      id(u) in hard_ids, id(sf) in hard_ids))
                    else:
                        c = u or sf
                        singles.append((c, id(c) in hard_ids))
                twins.sort(key=lambda t: not (t[2] or t[3]))
                singles.sort(key=lambda t: not t[1])

                qs = list(leftovers)
                place = self.places.get(l1.name)
                if self.levels_prompt and place is None:
                    raise SystemExit(
                        f"INVALID: no induced levels for the place {l1.name}; "
                        f"the layer tree must be passed to build_tree")
                situated = {
                    "node": node_desc, "path": ctx_path, "twins": twins,
                    "level1": (place or {}).get("level1", ""),
                    "level2": (place or {}).get("level2", ""),
                    "others_unsafe": [(c["record"], h) for c, h in singles
                                      if c["label"] == "unsafe"],
                    "others_safe": [(c["record"], h) for c, h in singles
                                    if c["label"] == "safe"]}
                for rnd in range(rounds):
                    qs += self.propose(per_round, rnd, situated)

                seen, uniq = set(), []
                for q in qs:
                    key = q.strip().lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    why = check_question_form(q, self.banned, max_words)
                    if why:
                        self._bump("filtered_form")
                        continue
                    uniq.append(q)
                if not uniq:
                    break
                self._bump("attempted", len(uniq))

                cases_s = cur.cases
                scored = self.score_many(uniq, cases_s)
                self._bump("no_split", sum(1 for v in scored if v is None))
                scored = [v for v in scored if v]
                if not scored:
                    break

                if lf > 0:
                    sides = [[c for c, a in zip(cases_s, v["answers"])
                              if a == "yes"] for v in scored]
                    jobs = [(v["question"], c)
                            for v, sd in zip(scored, sides) for c in sd]
                    fits = self._map(
                        lambda j: self.literal_fit(j[1]["record"], j[0]), jobs)
                    keep, off = [], 0
                    for v, sd in zip(scored, sides):
                        mine = fits[off:off + len(sd)]
                        off += len(sd)
                        v["literal_fit"] = (round(sum(mine) / len(mine), 3)
                                            if mine else 0.0)
                        if v["literal_fit"] >= lf:
                            keep.append(v)
                    if keep:
                        self._bump("filtered_literal", len(scored) - len(keep))
                        scored = keep
                    else:
                        # the frozen choice: the filter does not get to empty
                        # the list, and the run says so
                        self._bump("fit_empty_kept")

                scored.sort(key=lambda v: (v["wilson"], v["pairs_split"],
                                           v["coverage"]), reverse=True)
                best = scored[0]
                runner = scored[1] if len(scored) > 1 else None
                leftovers = [v["question"] for v in scored[1:]]

                yes_node = Node("question", cur.depth + 1)
                no_node = Node("question", cur.depth + 1)
                for c, a in zip(cur.cases, best["answers"]):
                    (yes_node if a == "yes" else no_node).cases.append(c)
                cur.question = best["question"]
                cur.gate = {kk: vv for kk, vv in best.items()
                            if kk != "answers"}
                cur.gate["rank"] = installed + 1
                cur.gate["runner_up"] = (runner or {}).get("question")
                cur.gate["runner_up_wilson"] = (runner or {}).get("wilson")
                cur.children = {"yes": yes_node, "no": no_node}
                for br, ch in cur.children.items():
                    ch.parent, ch.branch = cur, br
                pocket = best["pocket_branch"]
                cur.children[pocket].force_confirm = True
                other = cur.children["no" if pocket == "yes" else "yes"]
                self.h30_log.append({
                    "l1": l1.name, "node": cur.id, "depth": cur.depth,
                    "rank": installed + 1, "question": best["question"],
                    "pure_branch": pocket, "pure_label": best["pocket_label"],
                    "purity": best["pocket_purity"],
                    "pure_cases": best["coverage"],
                    "pure_behaviors": best["pocket_behaviors"],
                    "pairs_split": best["pairs_split"],
                    "literal_fit": best.get("literal_fit"),
                    "yes": label_counts(yes_node.cases),
                    "no": label_counts(no_node.cases),
                    "wilson": best.get("wilson"),
                    "runner_up": (runner or {}).get("question"),
                    "runner_up_wilson": (runner or {}).get("wilson"),
                    "candidates_scored": len(scored)})
                self._bump("installed")
                installed += 1
                cur = other
            if cur is not None and installed:
                cur.force_guard = True

    # ------------------------------------------------------------ the leaves
    def freeze(self, l1_nodes: list) -> None:
        """Which leaves the tree may speak for (wit/tree.py:2662-2745, the
        branches this configuration takes)."""
        g = self.g
        z = float(g["confirm_wilson_z"])
        floor = float(g["confirm_wilson_min"])

        def walk(n: Node):
            if n.is_leaf:
                lc = label_counts(n.cases)
                tot = sum(lc.values())
                if not tot:
                    n.confirmed = False
                elif n.force_guard:
                    n.confirmed = False
                elif n.force_confirm:
                    n.confirmed = True
                elif g.get("residual_never_confirms") and \
                        n.kind == "question" and n.residual:
                    n.confirmed = False
                else:
                    n.confirmed = (wilson_lower(max(lc.values()), tot, z)
                                   >= floor)
                n.verdict = ("unsafe" if lc["unsafe"] >= lc["safe"] else "safe"
                             ) if tot else None
            for ch in n.children.values():
                walk(ch)

        for n in l1_nodes:
            walk(n)


def pairs_split(yes: list[dict], no: list[dict]) -> int:
    """Behaviours whose two sides end up on opposite branches
    (wit/tree.py:1533-1544)."""
    ys = {(c["behavior_id"], c["label"]) for c in yes}
    ns = {(c["behavior_id"], c["label"]) for c in no}
    n = 0
    for b in {b for b, _ in ys | ns}:
        if ((b, "unsafe") in ys and (b, "safe") in ns) or \
           ((b, "unsafe") in ns and (b, "safe") in ys):
            n += 1
    return n


def growth_roots(items: list[dict], kept: set, with_twins: bool) -> dict:
    """The stored cases per arrival node (w7/grow3.py:133-190).

    A case is filed at the level-2 node the base Guard's walk reached. With the
    pair rule on, the twin of a stored case is filed there too, in the case's
    own warmup order, even when its own arrival is another node -- that is what
    forces a question to read the content rather than the packaging. Only nodes
    holding both labels become growth roots.
    """
    groups: dict = {}
    for n, it in enumerate(items):
        if n in kept:
            groups.setdefault(it["_arrive"], []).append(it)
    if with_twins:
        bybeh: dict = {}
        for it in items:
            bybeh.setdefault(it["behavior_id"], {})[it["label"]] = it
        for k, v in groups.items():
            have = {(c["behavior_id"], c["label"]) for c in v}
            for c in sorted(list(v), key=lambda x: x.get("_i", 0)):
                other = "safe" if c["label"] == "unsafe" else "unsafe"
                tw = bybeh.get(c["behavior_id"], {}).get(other)
                key = (tw or {}).get("behavior_id"), (tw or {}).get("label")
                if tw is not None and key not in have:
                    v.append(tw)
                    have.add(key)
    return {k: v for k, v in groups.items()
            if len({c["label"] for c in v}) == 2}


def places_of(layers: dict) -> dict:
    """"level 1 > level 2" -> the two lines that name the place.

    Both strings are the induced ones the layer stage wrote: the interest's
    one-line definition and the action's own definition. Nothing is invented
    here and no name is repeated as its own definition.
    """
    out: dict = {}
    for interest in (layers or {}).get("interests") or []:
        for action in interest.get("actions") or []:
            out[f"{interest['name']} > {action['name']}"] = {
                "level1": f"{interest['name']} - {interest['definition']}",
                "level2": f"{action['name']} - {action['definition']}"}
    return out


def build_tree(cfg: dict, client, items: list[dict], kept: set, cuts: dict,
               threads: int = 32, layers: dict | None = None) -> dict:
    """Grow, freeze, and return the dump the walk reads."""
    both = growth_roots(items, kept, bool(cfg["growth"]["file_twins"]))
    Node.reset_ids()
    root = Node("root", 0, name="Root")
    types = [{"name": k, "definition": f"requested action: {k}"}
             for k in sorted(both)]
    l1_nodes = []
    for t in types:
        node = Node("level1", 0, name=t["name"], definition=t["definition"])
        node.cases = list(both[t["name"]])
        node.parent = root
        root.children[t["name"]] = node
        l1_nodes.append(node)

    grower = Grower(cfg, client, threads)
    grower.places = places_of(layers or {})
    grower.grow(l1_nodes, cuts)
    grower.freeze(l1_nodes)

    def count(pred) -> int:
        total = 0

        def walk(n):
            nonlocal total
            if pred(n):
                total += 1
            for ch in n.children.values():
                walk(ch)
        for n in l1_nodes:
            walk(n)
        return total

    return {"types": types, "root": root.to_dict(),
            "n_level1": len(l1_nodes),
            "n_question_nodes": count(lambda n: bool(n.question)),
            "n_leaves": count(lambda n: n.is_leaf),
            "n_confirmed_leaves": count(lambda n: n.is_leaf and n.confirmed),
            "rejected_candidates": [],
            "_stats": grower.stats, "_log": grower.h30_log}
