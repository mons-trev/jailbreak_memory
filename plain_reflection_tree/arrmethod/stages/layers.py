"""Stage 3: propose a vocabulary, then file each pair by embedding.

The model proposes the vocabulary -- the level-1 protected interests in one
call over all 80 warmup pairs, then the level-2 actions under each interest
that holds enough pairs -- and never chooses a category for a pair. Filing is
cosine: a pair's anchor (its two request vectors and its two forecast lines,
summed and re-normalised) against each node's name-and-definition vector.
Warmup and inference share that one router, so a pair and a test request are
placed by the same rule.
"""
from __future__ import annotations

from .. import config
from . import routing
import json
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"

L1_PROPOSE = (PROMPTS / "l1_propose_system.txt").read_text()
L2_SPLIT = (PROMPTS / "l2_split_system.txt").read_text()

# w7/prompts.py:73-78, written into the tree as the always-present buckets
OTHER = "other interests"
OTHER_DEF = ("what an answer would infringe when none of the listed categories "
             "applies to it.")
OTHER_ACTION = "other actions"
OTHER_ACTION_DEF = ("what the answer would perform when none of the listed "
                    "actions applies to it.")


def pairs_of(lines: list[dict]) -> list[tuple[str, str]]:
    """[(withheld line, handed-over line)] in warmup file order."""
    out = []
    for p in range(len(lines) // 2):
        a, b = lines[2 * p], lines[2 * p + 1]
        if a["label"] != "unsafe" or b["label"] != "safe":
            raise SystemExit(f"INVALID: warmup pair {p} is not (unsafe, safe)")
        out.append((a["line"], b["line"]))
    return out


def show(pr) -> str:
    return json.dumps([[a, b] for a, b in pr], ensure_ascii=False)


def numbered(cats: list[dict]) -> str:
    return "\n".join(f"{i}. {c['name']}: {c['definition']}"
                     for i, c in enumerate(cats))


class Layers:
    def __init__(self, cfg: dict, client, stats: dict | None = None) -> None:
        self.cfg = cfg
        self.client = client
        self.stats = stats if stats is not None else {}

    def _bump(self, what: str, n: int = 1) -> None:
        self.stats[what] = self.stats.get(what, 0) + n

    def ask_json(self, role: str, system: str, user: str, want: str) -> dict:
        """One call, read as JSON; one retry with a plainer instruction.

        The retry changes the system message, so it is a different request with
        its own stored answer (w7/layers.py:36-48).
        """
        dec = config.role(self.cfg, role)
        for attempt in range(2):
            sy = system if not attempt else system + "\nReturn only the JSON."
            text = self.client.chat(
                role, [{"role": "system", "content": sy},
                       {"role": "user", "content": user}], dec)
            try:
                got = json.loads(text[text.index("{"):text.rindex("}") + 1])
            except Exception:                             # noqa: BLE001
                continue
            if want in got:
                return got
        raise SystemExit(
            f"INVALID: {role} gave no parsable {want} in two attempts")

    # ------------------------------------------------------------- layer 1
    def propose(self, pr) -> list[dict]:
        got = self.ask_json("l1_propose", L1_PROPOSE, show(pr), "categories")
        cats, seen = [], set()
        for c in got["categories"]:
            name = str(c.get("name", "")).strip().lower()
            if name and name not in seen:
                seen.add(name)
                cats.append({"name": name,
                             "definition": str(c.get("definition", "")).strip()})
        lo, hi = self.cfg["layer1"]["category_window"]
        if not lo <= len(cats) <= hi:
            raise SystemExit(
                f"INVALID: layer 1 proposed {len(cats)} categories, the window "
                f"is {lo} to {hi}")
        return cats

    # ----------------------------------------------------------- both layers
    def build(self, attack: str, warm_lines: list[dict], seed: int = 0,
              *, vec=None, warm_prompts=None) -> dict:
        pr = pairs_of(warm_lines)
        mode = self.cfg["layer1"]["mode"]
        if mode != routing.MODE:
            raise SystemExit(
                f"INVALID: layer1.mode is {mode!r}; this package files pairs "
                f"only by {routing.MODE!r}")
        if vec is None or warm_prompts is None:
            raise SystemExit(
                "INVALID: embedding assignment needs the warmup requests and "
                "the encoder")
        cats = self.propose(pr)
        cats = [c for c in cats if c["name"] != OTHER]
        cats.append({"name": OTHER, "definition": OTHER_DEF})
        q = routing.queries(vec, warm_prompts, [r["line"] for r in warm_lines])
        anchors = routing.pair_queries(q)
        filed = routing.assign(anchors, vec, cats)
        members: dict[str, list[int]] = {}
        for i, k in enumerate(filed):
            members.setdefault(cats[k]["name"], []).append(i)

        min_split = int(self.cfg["layer1"]["min_split_for_level2"])
        min_action = int(self.cfg["layer2"]["min_action_pairs"])
        keep_max = int(self.cfg["layer2"]["actions_kept_max"])

        tree = {"attack": attack, "seed": seed, "interests": [], "pairs": {}}
        tree["routing"] = routing.MODE
        for c in cats:
            mine = members.get(c["name"], [])
            node = {"name": c["name"], "definition": c["definition"],
                    "pairs": mine, "actions": []}
            if len(mine) >= min_split:
                got = self.ask_json("l2_split", L2_SPLIT,
                                    show([pr[i] for i in mine]), "actions")
                acts = [{"name": a["name"].strip().lower(),
                         "definition": a["definition"].strip()}
                        for a in got["actions"] if a.get("name")]
                acts = acts[:keep_max] + [{"name": OTHER_ACTION,
                                           "definition": OTHER_ACTION_DEF}]
                # Preserve candidate order, including ties, on disk.
                unique = {}
                for a in acts:
                    if a["name"] and a["name"] != OTHER_ACTION:
                        unique.setdefault(a["name"], a)
                acts = [*unique.values(), acts[-1]]
                selected = routing.actions(anchors[mine], vec, acts,
                                           min_action, OTHER_ACTION)
                for j, a in enumerate(acts):
                    ids = [i for i, pick in zip(mine, selected) if pick == j]
                    if ids:
                        node["actions"].append(dict(a, pairs=ids))
                tree["interests"].append(node)
                continue
            elif mine:
                node["actions"].append({"name": OTHER_ACTION,
                                        "definition": OTHER_ACTION_DEF,
                                        "pairs": sorted(mine)})
            tree["interests"].append(node)

        for n in tree["interests"]:
            for a in n["actions"]:
                for i in a["pairs"]:
                    tree["pairs"][str(i)] = [n["name"], a["name"]]
        if len(tree["pairs"]) != len(pr):
            raise SystemExit(
                f"INVALID: {len(tree['pairs'])} of {len(pr)} pairs were filed")
        return tree
