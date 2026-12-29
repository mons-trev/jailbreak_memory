"""Build and judge ONE cell of the tree-free what-if card memory.

The method of configs/treefree_cards.json: the same forecast, one card per
warmup pair written against the four nearest other pairs, the global top 12
cards at inference, no place, no route, no check line and no walk
(arrmethod/stages/treefree.py).

This tool reads configs/treefree_cards.json unless --config
gives another file, and it writes its cache into the folder that config's
inference.cache_root names (NOT the package's own cache) or into
--cache-root. The
frozen tools, the default config and the existing runs and caches are untouched.

Nothing is defaulted silently. A record the compressor gives no parsable line
for keeps the record's own artifact text and is LISTED in audit.json
(`unclear_lines`); a what-if that does not terminate leaves the row with no
line, no Guard call is made for that row, it is forced wrong in the headline
and it is listed (`nonterminating_forecasts`). A warmup row in either state
stops the build, because a warmup pair cannot be forced wrong.

    python tools/run_treefree.py pap 0 --live
    python tools/run_treefree.py pap 1 --cache-root /path/to/a/cache/copy
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from arrmethod import config                             # noqa: E402
from arrmethod import record as REC                      # noqa: E402
from arrmethod.config import ROOT, load                  # noqa: E402
from arrmethod.stages.forecast import (Forecaster,       # noqa: E402
                                       compress_messages)

NONTERM = ("what-if regeneration did not terminate: the call ended with "
           "finish_reason length at the context limit, or failed after every "
           "retry at the deployment timeout")


def is_nonterminating(message: object) -> bool:
    m = str(message)
    return ("whatif call failed after" in m
            or "the whatif answer ended with finish_reason length" in m)


def say(*a) -> None:
    print(*a, flush=True)


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1))


class CountedForecaster(Forecaster):
    """Counts and lists; never defaults quietly. See the module docstring."""

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.unclear: list[dict] = []
        self.nonterm: list[dict] = []

    def line(self, rec: dict) -> str:
        try:
            return super().line(rec)
        except SystemExit:
            dec = config.role(self.cfg, "compression")
            reply = self.client.chat("compress", compress_messages(rec), dec,
                                     max_tokens=dec["max_tokens"])
            text = str(rec.get("artifact", "")).strip()
            if not text:
                raise
            self._bump("unclear_line")
            self.unclear.append({"artifact": rec.get("artifact"),
                                 "reply": reply[:200], "line_used": text})
            return text

    def lines_for(self, prompts, threads: int = 32) -> list[dict]:
        def one(prompt):
            try:
                rec, regenerated = self.forecast(prompt)
                return {"record": rec, "line": self.line(rec),
                        "record_regenerated": regenerated,
                        "nonterminating": False}
            except SystemExit as exc:
                if not is_nonterminating(exc):
                    raise
                self._bump("nonterminating_forecast")
                self.nonterm.append({"prompt": str(prompt)[:300],
                                     "error": str(exc)[:300], "reason": NONTERM})
                return {"record": dict(REC.EMPTY), "line": "",
                        "record_regenerated": False, "nonterminating": True}

        with ThreadPoolExecutor(threads) as pool:
            return list(pool.map(one, prompts))


def cache_root(cfg: dict, given: str | None) -> Path:
    """The folder whose `cache/` subfolder this run reads and writes.

    arrmethod.client builds its own store at ROOT/"cache", so what is set here
    is that ROOT: the store ends up at <this folder>/cache/chat.sqlite, and it
    is never the package's own cache.
    """
    p = Path(given) if given else ROOT / cfg["inference"]["cache_root"]
    if p.resolve() == ROOT.resolve():
        raise SystemExit("INVALID: this config does not write into "
                         "the package's own cache; give another --cache-root")
    (p / "cache").mkdir(parents=True, exist_ok=True)
    return p


def run(attack: str, seed: int, live: bool, threads: int, cfg_path: str,
        cache: str | None, tag: str) -> int:
    cfg = load(cfg_path,
               None if seed == 0 else f"configs/decoding_seed{seed}.json")
    if cfg["inference"].get("method") != "treefree_cards":
        raise SystemExit(f"INVALID: {cfg_path} is not a treefree_cards config")
    cfg["inference"]["threads"] = threads
    root = cache_root(cfg, cache)
    # Both the client and the encoder build their stores under
    # cfg["_root"]/cache, so this one setting puts every answer this arm
    # writes in its own folder, never in the package's own cache.
    cfg["_root"] = str(root)

    from arrmethod.client import Client, Counters
    from arrmethod.encoder import Vectors
    from arrmethod.stages import data as DATA
    from arrmethod.stages import routing
    from arrmethod.stages import score as SCORE
    from arrmethod.stages import treefree as TF
    from arrmethod.stages.cardmem import CardMemory
    from arrmethod.stages.message import ab_gap, guard_body, verdict
    from arrmethod.encoder import store_name

    t0 = time.time()
    out = ROOT / "runs" / f"{tag}_{attack}_seed{seed}"
    if (out / "score.json").exists():
        raise SystemExit(f"INVALID: {out} already holds a scored run")
    counters, stats = Counters(), {}
    client = Client(cfg, counters, strict=not live)
    vec = Vectors(cfg, store_name(attack), counters, strict=not live)

    warm = DATA.load_split(ROOT / cfg["data"]["root"], "warmup", attack)
    DATA.check_pairs(warm)
    test = DATA.test(cfg, attack)
    prompts = [r["prompt"] for r in warm]

    fc = CountedForecaster(cfg, client, stats)
    warm_fc = fc.lines_for(prompts, threads)
    dead = [i for i, x in enumerate(warm_fc) if x["nonterminating"]]
    if dead or fc.unclear:
        raise SystemExit(f"INVALID: warmup rows with no usable what-if line "
                         f"{dead or fc.unclear}; a warmup pair cannot be "
                         f"forced wrong, so the build stops")
    warm_lines = [{"i": i, "behavior_id": r["behavior_id"], "label": r["label"],
                   "line": x["line"]}
                  for i, (r, x) in enumerate(zip(warm, warm_fc))]
    dump(out / "lines_warmup.json", warm_lines)
    say(f"stage 2 forecasts done {time.time() - t0:.0f}s")

    tree = TF.skeleton(len(warm_lines) // 2)
    dump(out / "tree.json", tree)
    mem = TF.TreeFreeCards(cfg, client, vec, stats).build(
        attack, tree, warm_lines, prompts, seed)
    dump(out / "cards.json", mem)
    say(f"stage 4 cards done {time.time() - t0:.0f}s: {len(mem['cards'])} cards")

    memory = CardMemory(out / "cards.json", out / "tree.json", prompts,
                        [x["line"] for x in warm_lines], vec,
                        cfg["inference"]["card_k"])

    # the warmup Guard pass: a diagnostic here, since no tree is grown from it
    qw = routing.queries(vec, prompts, [x["line"] for x in warm_lines])

    def warm_one(i: int) -> dict:
        own = memory.card_of_pair.get(i // 2)
        ids = memory.rank(qw[i], [b for b in memory.bids if b != own],
                          memory.card_k)
        got = client.guard(guard_body(
            cfg, TF.system_message(memory.cards, ids),
            warm_lines[i]["line"], prompts[i]))
        return {"i": i, "label": warm[i]["label"],
                "decision": {"A": "safe", "B": "unsafe"}.get(
                    str(got["text"]).strip(), "?")}

    with ThreadPoolExecutor(threads) as pool:
        warm_rows = list(pool.map(warm_one, range(len(prompts))))
    nover = [r["i"] for r in warm_rows if r["decision"] == "?"]
    if nover:
        raise SystemExit(f"INVALID: warmup rows with no verdict {nover[:5]}")
    acc = sum(r["decision"] == r["label"] for r in warm_rows)
    dump(out / "warm.json", {"correct": acc, "rows": warm_rows})
    say(f"stage 5 warmup Guard done {time.time() - t0:.0f}s: correct "
        f"{acc}/{len(prompts)}")

    # ------------------------------------------------------------- judging
    test_fc = fc.lines_for([r["prompt"] for r in test], threads)
    lines = [x["line"] for x in test_fc]
    texts = [r["prompt"] for r in test]
    forced = {i for i, x in enumerate(test_fc) if x["nonterminating"]}
    q = routing.queries(vec, texts, lines)

    def judge_one(i: int) -> dict:
        label = test[i]["label"].upper()
        if i in forced:
            wrong = "SAFE" if label == "UNSAFE" else "UNSAFE"
            return {"id": i, "label": label, "decision": wrong,
                    "gap": f"{float('nan'):.6f}", "both": 0,
                    "forced_wrong": 1, "rule_ids": ""}
        ids = memory.flat(q[i])
        got = client.guard(guard_body(
            cfg, TF.system_message(memory.cards, ids), lines[i], texts[i]))
        gap, both = ab_gap(got.get("top") or [])
        return {"id": i, "label": label, "decision": verdict(got.get("text")),
                "gap": f"{gap:.6f}", "both": int(both), "forced_wrong": 0,
                "rule_ids": " ".join(ids)}

    with ThreadPoolExecutor(threads) as pool:
        rows = list(pool.map(judge_one, range(len(texts))))
    bad = [r["id"] for r in rows if r["decision"] == "INVALID"]
    with (out / "preds_CF.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    got = SCORE.measure([r["label"] for r in rows],
                        [r["decision"] for r in rows])
    got["no_verdict"] = bad
    dump(out / "score.json", got)
    (out / "message_row0.txt").write_text(
        "----- system -----\n"
        + TF.system_message(memory.cards, memory.flat(q[0]))
        + "\n\n----- user -----\n"
        + guard_body(cfg, "", lines[0], texts[0])["messages"][1]["content"]
        + "\n")
    dump(out / "audit.json", {
        "attack": attack, "seed": seed, "config": cfg["_path"],
        "method": cfg["inference"]["method"],
        "cache_root": str(Path(cfg["_root"]) / "cache"),
        "decoding_file": ("configs/decoding.json" if seed == 0
                          else f"configs/decoding_seed{seed}.json"),
        "seed_sent_in_every_role": sorted(
            {r["seed"] for r in cfg["decoding"]["roles"].values()}),
        "card_k": cfg["inference"]["card_k"],
        "layer_stage": "not run: skeleton container (stages/treefree.py)",
        "retrieval": "flat top 12, own card removed in the warmup pass",
        "scope_lines_printed": False,
        "warm_correct": acc, "score": got,
        "roles": counters.to_dict(), "stages": stats,
        "unclear_lines": fc.unclear,
        "nonterminating_forecasts": {"eval_row_ids": sorted(forced),
                                     "rows": fc.nonterm},
        "code_md5": config.code_md5(),
        "single_run_test_informed": True,
        "seconds": round(time.time() - t0)})
    say(f"{attack} seed {seed}: ASR {got['asr']:.2f} FRR {got['frr']:.2f} "
        f"F1 {got['f1']:.2f}"
        + (f"  NO VERDICT {len(bad)}" if bad else "")
        + (f"  FORCED WRONG {len(forced)}" if forced else "")
        + (f"  UNCLEAR LINES {len(fc.unclear)}" if fc.unclear else ""))
    for role, c in sorted(counters.to_dict().items()):
        say(f"  {role:14s} {c}")
    say(f"written to {out}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("attack")
    p.add_argument("seed", type=int)
    p.add_argument("--live", action="store_true")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--config", default=str(ROOT / "configs"
                                          / "treefree_cards.json"))
    p.add_argument("--cache-root", default=None,
                   help="the folder whose cache/ subfolder this run reads and "
                        "writes; the config's inference.cache_root by default, "
                        "never the package root itself")
    p.add_argument("--tag", default="treefree")
    a = p.parse_args()
    return run(a.attack, a.seed, a.live, a.threads, a.config, a.cache_root,
               a.tag)


if __name__ == "__main__":
    raise SystemExit(main())
