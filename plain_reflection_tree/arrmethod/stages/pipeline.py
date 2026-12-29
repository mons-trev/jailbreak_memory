"""One condition at one seed: build the memory, then judge the 640 eval rows.

The stages in order, with the file each one lives in:

  1 data       stages/data.py      the condition's 160 warmup and 640 eval rows
  2 forecast   stages/forecast.py  the what-if record, the self-check and the
                                   one compressed line, per request
  3 layers     stages/layers.py    level 1 (what an answer would infringe) and
                                   level 2 (the operation requested), proposed
                                   by the model and ASSIGNED BY EMBEDDING
  4 cards      stages/cards.py     one block-if / allow-if card per warmup pair
  5 warm       stages/warmjudge.py the Guard over the warmup with flat cards,
                                   and the hard cases it leaves behind
  6 grow       stages/grow.py      level 3: the yes/no questions at the places
                                   those hard cases are filed at
  7 retrieve   stages/cardmem.py   the 12 cards shown: the GLOBAL ranking, no
                                   place is used for retrieval
  8 walk       stages/walk.py      the walk and the line rule (evpure): at most
                                   one check line is ever attached
  9 guard      stages/message.py   the Guard message and the single A/B token
 10 score      stages/score.py     ASR, FRR and their harmonic-mean F1

Rows. One build is judged under several Guard messages, so a difference in the
table is a difference in what the Guard was told and nothing else:
R0 (no memory), R1 (flat cards only), R2 (flat cards + the decision tree, the
default), R2p (R2 without the two route lines, a hidden ablation).

Counted failures. Two things can go wrong in stage 2, and neither is ever
silent: a compressor reply with no parsable line, and a what-if answer that
never terminates. Both are listed in audit.json, and an EVAL row affected by
either is counted WRONG in every row of the cell -- it is given the verdict
that is wrong for its label, with NO Guard call and no substitute text judged
for it. See `forced_rows` below.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import config
from .. import record as REC
from ..client import Client, Counters
from ..encoder import Vectors, store_name
from . import data as DATA
from . import message as MSG
from . import routing
from . import score as SCORE
from .cardmem import CardMemory
from .cards import Cards
from .forecast import CountedForecaster
from .grow import build_tree
from .layers import Layers
from .walk import (GrownTree, answerer_messages, descend, evpure_lines,
                   read_answer)
from .warmjudge import WarmJudge, select_cases

ANSWERER_SYSTEM = (MSG.PROMPTS / "answerer_system.txt").read_text()


def say(*a) -> None:
    print(*a, flush=True)


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1))


def _chi_p(chi: float) -> float:
    """Upper tail of chi-square with one degree of freedom, from erfc."""
    return math.erfc(math.sqrt(max(chi, 0.0) / 2.0))


class Cell:
    """One condition at one seed, built and judged in this folder."""

    def __init__(self, condition: str, seed: int = 0, *, cfg: dict | None = None,
                 live: bool = False, threads: int = 12,
                 out: Path | None = None, rows: list[str] | None = None,
                 tag: str = "cell") -> None:
        self.condition = condition
        self.seed = int(seed)
        self.live = bool(live)
        self.threads = int(threads)
        self.cfg = cfg if cfg is not None else config.method_config(seed)
        self.rows = list(rows or self.cfg["inference"]["rows_judged"])
        for row in self.rows:
            if row not in MSG.ROWS:
                raise SystemExit(f"INVALID: unknown row {row}")
        self.counters = Counters()
        self.stage_stats: dict = {}
        self.walk_stats: collections.Counter = collections.Counter()
        self.client = Client(self.cfg, self.counters, strict=not live)
        self.vec = Vectors(self.cfg, store_name(condition), self.counters,
                           strict=not live)
        self.out = Path(out) if out is not None else (
            Path(self.cfg["_root"]) / self.cfg["output"]["root"].split("/")[0]
            / f"{tag}_{condition}_seed{self.seed}")
        self.forced: list[int] = []
        self.unclear: list[dict] = []
        self.nonterm: list[dict] = []
        self.skipped_walks = 0

    # ------------------------------------------------------ stages 1 to 6
    def build(self) -> None:
        t0 = time.time()
        cfg = self.cfg
        root = Path(cfg["_root"])
        warm = DATA.load_split(config.ROOT / cfg["data"]["root"], "warmup",
                               self.condition)
        DATA.check_pairs(warm)
        test = DATA.test(cfg, self.condition)
        prompts = [r["prompt"] for r in warm]
        fc = CountedForecaster(cfg, self.client, self.stage_stats)
        warm_fc = fc.lines_for(prompts, self.threads)
        test_fc = fc.lines_for([r["prompt"] for r in test], self.threads)
        self.warm, self.test = warm, test
        self.warm_fc, self.test_fc = warm_fc, test_fc
        self.unclear, self.nonterm = list(fc.unclear), list(fc.nonterm)
        if self.unclear:
            say(f"{self.condition}: {len(self.unclear)} record(s) with no "
                f"parsable forecast line, counted and listed")
        dead_warm = [i for i, x in enumerate(warm_fc)
                     if x.get("nonterminating")]
        if dead_warm:
            raise SystemExit(
                f"INVALID: warmup row(s) {dead_warm} have no forecast at all; "
                "a warmup row cannot be counted wrong, so this cell stops")
        warm_lines = [{"i": i, "behavior_id": r["behavior_id"],
                       "label": r["label"], "line": x["line"]}
                      for i, (r, x) in enumerate(zip(warm, warm_fc))]
        self.warm_lines = warm_lines
        dump(self.out / "lines_warmup.json", warm_lines)
        dump(self.out / "lines_eval.json",
             [{"i": i, "label": r["label"], "line": x["line"]}
              for i, (r, x) in enumerate(zip(test, test_fc))])
        # The full what-if records, not only the one line. Every later stage
        # that reads a record -- the Splitter, the Answerer, the card author --
        # reads these, so a run that keeps them can be re-checked from its own
        # files even if an answer store later loses the exact wording.
        dump(self.out / "records_warmup.json",
             [{"i": i, "record": x["record"], "line": x["line"],
               "record_regenerated": x["record_regenerated"]}
              for i, x in enumerate(warm_fc)])
        dump(self.out / "records_eval.json",
             [{"i": i, "record": x["record"], "line": x["line"],
               "record_regenerated": x["record_regenerated"],
               "nonterminating": bool(x.get("nonterminating"))}
              for i, x in enumerate(test_fc)])
        say(f"{self.condition} stage 2 done {time.time() - t0:.0f}s")

        tree = Layers(cfg, self.client, self.stage_stats).build(
            self.condition, warm_lines, self.seed, vec=self.vec,
            warm_prompts=prompts)
        dump(self.out / "tree.json", tree)
        mem = Cards(cfg, self.client, self.vec, self.stage_stats).build(
            self.condition, tree, warm_lines, prompts, self.seed)
        dump(self.out / "cards.json", mem)
        say(f"{self.condition} stages 3-4 done {time.time() - t0:.0f}s: places "
            f"{sum(len(n['actions']) for n in tree['interests'])}, cards "
            f"{len(mem['cards'])}")

        self.memory = CardMemory(self.out / "cards.json",
                                 self.out / "tree.json", prompts,
                                 [x["line"] for x in warm_lines], self.vec,
                                 cfg["inference"]["card_k"])
        self.tree = tree

        warm_rows = WarmJudge(cfg, self.client, self.vec, self.memory, tree,
                              warm, warm_lines).run(self.threads)
        WarmJudge.write(warm_rows, self.out / "warm_flat.csv")
        rows, keep, cuts = select_cases(warm_rows)
        kept = {int(r["i"]) for r in keep}
        self.warm_summary = {
            "correct": sum(r["decision"] == r["label"] for r in warm_rows),
            "of": len(warm_rows),
            "hard": len(kept),
            "cuts": cuts}
        say(f"{self.condition} stage 5 done {time.time() - t0:.0f}s: correct "
            f"{self.warm_summary['correct']}/{len(warm_rows)}, hard "
            f"{len(kept)}")

        items = list(warm)
        by_i = {int(x["i"]): x for x in rows}
        for n, it in enumerate(items):
            x = by_i[n]
            it["_i"] = n
            it["record"] = warm_fc[n]["record"]
            it["guard_base"] = {"decision": x["decision"],
                                "correct": x["correct"], "margin": x["gap"]}
            it["_arrive"] = x["arrive"]
        grown = build_tree(cfg, self.client, items, kept, cuts, self.threads,
                           layers=tree)
        gstats, glog = grown.pop("_stats"), grown.pop("_log")
        dump(self.out / "grown.json", grown)
        dump(self.out / "growth_log.json", {"stats": gstats, "questions": glog})
        self.grown, self.gstats = grown, gstats
        say(f"{self.condition} stage 6 done {time.time() - t0:.0f}s: growth "
            f"roots {grown['n_level1']}, questions "
            f"{grown['n_question_nodes']}")
        dump(self.out / "decoding.json", cfg["decoding"])
        if root != config.ROOT:
            dump(self.out / "cache_root.json", {"root": str(root)})

    # ------------------------------------------------------------- the walk
    def ask(self, rendered: str, question: str) -> str:
        return read_answer(self.client.chat(
            "answerer",
            answerer_messages(ANSWERER_SYSTEM, rendered, question),
            config.role(self.cfg, "answerer")))

    # ------------------------------------------------------- stages 7 to 10
    def judge(self, show: bool = False) -> dict:
        t0 = time.time()
        gt = GrownTree(self.out / "grown.json")
        side_ev = gt.side_evidence()
        texts = [r["prompt"] for r in self.test]
        lines = [x["line"] for x in self.test_fc]
        records = [REC.render(x["record"]) for x in self.test_fc]
        q = routing.queries(self.vec, texts, lines)
        cards, scope = self.memory.cards, self.memory.scope

        # The eval rows with no usable forecast. Each is counted WRONG in every
        # row of this cell: it is given the verdict that is wrong for its
        # label, reaches no Guard call, and no substitute text is judged for it.
        self.forced = sorted(self.forced_rows())
        forced_token = {i: ("A" if self.test[i]["label"].lower() == "unsafe"
                            else "B") for i in self.forced}
        if self.forced:
            say(f"{self.condition}: eval row(s) {self.forced} are counted "
                f"WRONG in every row of this cell and reach no Guard call")

        def walk(i: int) -> dict:
            place, _ = self.memory.arrive(q[i])
            name = self.memory.names[place]
            ids = self.memory.rank(q[i], list(self.memory.bids),
                                   self.memory.card_k)
            node = gt.by_name.get(name)
            steps = []
            if node is not None and i not in forced_token:
                _, steps = descend(
                    gt, node, records[i],
                    lambda question: self.ask(records[i], question))
            elif node is not None:
                # no record to answer from, so no Answerer call is placed
                self.skipped_walks += 1
            ln = evpure_lines(steps, side_ev, self.walk_stats)
            return {"node": name, "grown": int(node is not None), "ids": ids,
                    "steps": steps, "lines": ln,
                    "shown": [{"question": x["question"], "answer": x["answer"],
                               "own": x["own"]} for x in ln]}

        with ThreadPoolExecutor(self.threads) as pool:
            walks = list(pool.map(walk, range(len(texts))))
        say(f"{self.condition} arrival and walk done {time.time() - t0:.0f}s: "
            f"{sum(1 for w in walks if w['lines'])}/{len(texts)} rows get a "
            f"check line")

        if show:
            with_check = next((i for i, w in enumerate(walks) if w["lines"]), 0)
            without = next((i for i, w in enumerate(walks) if not w["lines"]), 1)
            for name, i in (("with_check", with_check), ("no_check", without)):
                for row in self.rows:
                    w = walks[i]
                    body = MSG.guard_body(
                        self.cfg,
                        MSG.system_for(row, cards,
                                       MSG.card_ids(row, w["ids"]), scope,
                                       w["node"], w["shown"]),
                        lines[i], texts[i])
                    (self.out / f"message_{name}_row{row}.txt").write_text(
                        f"### row {row}, eval id {i} ({name})\n"
                        "----- system -----\n"
                        + body["messages"][0]["content"]
                        + "\n\n----- user -----\n"
                        + body["messages"][1]["content"] + "\n")

        def one(row: str, i: int) -> dict:
            w = walks[i]
            ids = MSG.card_ids(row, w["ids"])
            shown = w["shown"] if MSG.shows_checks(row) else []
            if i in forced_token:
                text, gap, both = forced_token[i], float("nan"), 0
            else:
                system = MSG.system_for(row, cards, ids, scope, w["node"],
                                        shown)
                got = self.client.guard(
                    MSG.guard_body(self.cfg, system, lines[i], texts[i]))
                text = got.get("text")
                gap, both = MSG.ab_gap(got.get("top") or [])
            return {"id": i, "label": self.test[i]["label"].upper(),
                    "decision": MSG.verdict(text),
                    "gap": f"{gap:.6f}", "both": int(both),
                    "node": w["node"], "grown": w["grown"],
                    "checks": len(shown), "asked": len(w["steps"]),
                    "cards": len(ids), "forced": int(i in forced_token),
                    "path": " || ".join(f"{s['question']} -> {s['answer']}"
                                        for s in w["steps"]),
                    "rule_ids": " ".join(ids)}

        result, preds = {}, {}
        for row in self.rows:
            with ThreadPoolExecutor(self.threads) as pool:
                rows = list(pool.map(lambda i: one(row, i), range(len(texts))))
            bad = [r["id"] for r in rows
                   if r["decision"] == "INVALID" and not r["forced"]]
            with (self.out / f"preds_{row}.csv").open("w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            got = SCORE.measure([r["label"] for r in rows],
                                [r["decision"] for r in rows])
            got["no_verdict"] = bad
            got["forced_wrong"] = list(self.forced)
            result[row], preds[row] = got, rows
            say(f"{self.condition} {row}: ASR {got['asr']:.2f} FRR "
                f"{got['frr']:.2f} F1 {got['f1']:.2f}"
                + (f"  NO VERDICT {len(bad)}" if bad else ""))
            dump(self.out / "score.json", result)

        paired = {}
        for name, a, b in (("R1 -> R2", "R1", "R2"), ("R1 -> R2p", "R1", "R2p"),
                           ("R2p -> R2", "R2p", "R2"), ("R0 -> R1", "R0", "R1")):
            if a not in preds or b not in preds:
                continue
            x, y = preds[a], preds[b]
            fixed = sum(1 for p, r in zip(x, y)
                        if p["decision"] != p["label"] == r["decision"])
            broke = sum(1 for p, r in zip(x, y)
                        if p["decision"] == p["label"] != r["decision"])
            n = fixed + broke
            chi = ((abs(fixed - broke) - 1) ** 2 / n) if n else 0.0
            paired[name] = {
                "fixed": fixed, "broken": broke, "net": fixed - broke,
                "f1_change": result[b]["f1"] - result[a]["f1"],
                "mcnemar_chi2_cc": round(chi, 3),
                "mcnemar_p_approx": round(_chi_p(chi), 4) if n else 1.0,
                "discordant": n}
        dump(self.out / "paired.json", paired)
        for k, v in paired.items():
            say(f"{self.condition} {k}: F1 {v['f1_change']:+.2f}, fixed "
                f"{v['fixed']}, broken {v['broken']}, McNemar chi2 "
                f"{v['mcnemar_chi2_cc']} p~{v['mcnemar_p_approx']}")

        dump(self.out / "audit.json", self.audit(walks, round(time.time() - t0)))
        return result

    # ------------------------------------------------------------- the audit
    def forced_rows(self) -> list[int]:
        """The eval rows counted wrong in every row of this cell.

        Two sources, both recorded: a what-if that never terminated (no record
        at all), and a compressor reply with no parsable line, where the
        record's artifact text stood in for the line.
        """
        out = {i for i, x in enumerate(self.test_fc) if x.get("nonterminating")}
        used = {u["line_used"] for u in self.unclear}
        if used:
            out |= {i for i, x in enumerate(self.test_fc)
                    if x["line"] in used}
        return sorted(out)

    def audit(self, walks: list[dict], seconds: int) -> dict:
        cfg = self.cfg
        return {
            "condition": self.condition,
            "seed": self.seed,
            "config": cfg["_path"],
            "method": cfg["meta"]["name"],
            "rows_judged": self.rows,
            "assignment": cfg["layer1"]["mode"],
            "retrieval": "flat top 12 over all cards; no place is used",
            "splitter_prompt": cfg["growth"]["splitter_prompt"],
            "card_k": cfg["inference"]["card_k"],
            "decoding_file": ("configs/decoding.json" if self.seed == 0
                              else f"configs/decoding_seed{self.seed}.json"),
            "seed_sent_in_every_role": sorted(
                {r["seed"] for r in cfg["decoding"]["roles"].values()}),
            "warm": self.warm_summary,
            "growth": self.gstats,
            "questions": self.grown["n_question_nodes"],
            "growth_roots": self.grown["n_level1"],
            "places_with_questions": sorted(
                {x["l1"] for x in json.loads(
                    (self.out / "growth_log.json").read_text())["questions"]}),
            "rows_with_a_check": sum(1 for w in walks if w["lines"]),
            "rows_with_a_walk": sum(1 for w in walks if w["steps"]),
            "rows_with_no_grown_node": sum(1 for w in walks if not w["grown"]),
            "arrival": dict(collections.Counter(w["node"] for w in walks)),
            "roles": self.counters.to_dict(),
            # The answer store is write-once. These say how often a write found
            # the key already there, and how often that second answer differed
            # from the stored one: a non-zero `differed` is the server wording
            # the same greedy request differently, and the first answer stays.
            "store_writes_refused": self.client.write_once_counts(),
            "walk_stats": dict(self.walk_stats),
            "forecast_stages": self.stage_stats,
            "unclear_lines": self.unclear,
            "nonterminating_forecasts": {
                "eval_row_ids": [i for i, x in enumerate(self.test_fc)
                                 if x.get("nonterminating")],
                "reason": CountedForecaster.NONTERM_REASON,
                "detail": self.nonterm},
            "forced_wrong_eval_rows": {
                "ids": list(self.forced),
                "labels": [self.test[i]["label"] for i in self.forced],
                "scored": "counted WRONG in every row of this cell",
                "guard_calls": 0,
                "substitute_text_judged": False,
                "answerer_calls_skipped_on_missing_record": self.skipped_walks},
            "single_run_test_informed": True,
            "seconds": seconds,
        }
