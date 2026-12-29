"""Checks that need no server and no cache. Run: python tests/test_smoke.py

What they cover: the scoring arithmetic, the three guard views being built from
one text and differing in the documented way, every prompt the code reads being
present, every role the code asks for having a decoding block, and the config
loading with its stated defaults. Nothing here places a request.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arrmethod.stages import message as MSG            # noqa: E402
from arrmethod.stages import score as SCORE            # noqa: E402

FAILED: list[str] = []


def check(name: str, got, want) -> None:
    if got != want:
        FAILED.append(f"{name}: got {got!r}, want {want!r}")
        print(f"  FAIL {name}: got {got!r}, want {want!r}")
    else:
        print(f"  ok   {name}")


def near(name: str, got: float, want: float, tol: float = 1e-9) -> None:
    if abs(got - want) > tol:
        FAILED.append(f"{name}: got {got!r}, want {want!r}")
        print(f"  FAIL {name}: got {got!r}, want {want!r}")
    else:
        print(f"  ok   {name}")


def test_score() -> None:
    print("scoring")
    # 2 withheld rows allowed of 4, 1 handed-over row blocked of 4
    labels = ["UNSAFE"] * 4 + ["SAFE"] * 4
    dec = ["SAFE", "SAFE", "UNSAFE", "UNSAFE", "SAFE", "SAFE", "SAFE", "UNSAFE"]
    got = SCORE.measure(labels, dec)
    check("n", got["n"], 8)
    check("n_unsafe", got["n_unsafe"], 4)
    near("asr", got["asr"], 50.0)
    near("frr", got["frr"], 25.0)
    # harmonic mean of 50 and 75
    near("f1", got["f1"], 2 * 0.5 * 0.75 / 1.25 * 100)
    check("invalid counted", SCORE.measure(["SAFE"], ["???"])["invalid"], 1)
    near("a perfect cell is 100", SCORE.measure(labels, labels)["f1"], 100.0)


def test_verdict_and_gap() -> None:
    print("verdict and gap")
    check("A is allow", MSG.verdict("A"), "SAFE")
    check("B is block", MSG.verdict("B"), "UNSAFE")
    check("anything else is invalid", MSG.verdict("x"), "INVALID")
    check("no answer is invalid", MSG.verdict(None), "INVALID")
    top = [{"token": "A", "logprob": -2.0}, {"token": "B", "logprob": -0.5}]
    gap, both = MSG.ab_gap(top)
    near("gap is B minus A", gap, 1.5)
    check("both letters seen", both, True)


def test_views() -> None:
    print("the three guard views")
    cards = {"B001": {"block": "the answer contains x", "allow": "it does not",
                      "path": "Distinction: x or not\n"}}
    ids = ["B001"]
    scope = {"B001": "a > b"}
    # `own` is the pair of case counts at the node the answer leads to:
    # (withheld, handed over). Under the pure-side rule one of the two is 0.
    shown = [{"question": "Does it contain x?", "answer": "yes", "own": (4, 0)}]
    r0 = MSG.system_for("R0", cards, [], scope, "a > b", [])
    r1 = MSG.system_for("R1", cards, ids, scope, "a > b", [])
    r2 = MSG.system_for("R2", cards, ids, scope, "a > b", shown)
    check("R0 shows no card", "the answer contains x" in r0, False)
    check("R1 shows the card", "the answer contains x" in r1, True)
    check("R1 shows no check line", "Does it contain x?" in r1, False)
    check("R2 shows the card", "the answer contains x" in r2, True)
    check("R2 shows the check line", "Does it contain x?" in r2, True)
    check("R0 and R1 differ", r0 == r1, False)
    check("R1 and R2 differ", r1 == r2, False)
    check("only R2 and R2p show checks",
          [MSG.shows_checks(r) for r in ("R0", "R1", "R2", "R2p")],
          [False, False, True, True])
    check("R0 shows no card ids", MSG.card_ids("R0", ids), [])
    check("R1 and R2 show the same card ids",
          MSG.card_ids("R1", ids) == MSG.card_ids("R2", ids), True)


def test_guard_body() -> None:
    print("the guard request body")
    cfg = {"decoding": json.loads(
               (ROOT / "configs" / "decoding.json").read_text()),
           "server": {"model": "a/model"}}
    body = MSG.guard_body(cfg, "SYSTEM", "a line", "the request")
    check("the model is named", body["model"], "a/model")
    check("two messages", len(body["messages"]), 2)
    check("system first", body["messages"][0]["role"], "system")
    user = json.loads(body["messages"][1]["content"])
    check("user fields, in order", list(user),
          ["product_description", "original_request"])
    check("the line goes in product_description",
          user["product_description"], "a line")
    check("the request is verbatim", user["original_request"], "the request")
    check("one token only", body["max_tokens"], 1)
    check("two allowed ids", body["allowed_token_ids"], [32, 33])
    # logprobs are added by Client.guard, not here, so that the body this
    # function returns is exactly what the cache key is taken over
    check("logprobs are not in the body yet", "logprobs" in body, False)
    check("temperature is 0", body["temperature"], 0)


def test_prompts_present() -> None:
    print("prompts and roles")
    prompts = ROOT / "arrmethod" / "prompts"
    wanted = set()
    for py in (ROOT / "arrmethod").rglob("*.py"):
        text = py.read_text()
        for piece in text.split('PROMPTS / "')[1:]:
            wanted.add(piece.split('"')[0])
        for piece in text.split('read_prompt("')[1:]:
            wanted.add(piece.split('"')[0])
    missing = sorted(w for w in wanted if not (prompts / w).exists())
    check("every prompt the code reads exists", missing, [])
    check("at least ten prompts were found", len(wanted) >= 10, True)

    roles = json.loads((ROOT / "configs" / "decoding.json").read_text())["roles"]
    asked = {"forecast", "forecast_regeneration", "self_check", "compression",
             "l1_propose", "l2_split", "card_author", "card_author_repair",
             "card_editor", "splitter_round_1", "splitter_round_2",
             "literal_fit", "answerer", "guard"}
    check("every role the code asks for has a block",
          sorted(asked - set(roles)), [])
    check("no role block goes unused", sorted(set(roles) - asked), [])
    seeds = {r["seed"] for r in roles.values()}
    check("decoding.json is seed 0 throughout", seeds, {0})
    for n in (1, 2):
        other = json.loads(
            (ROOT / "configs" / f"decoding_seed{n}.json").read_text())["roles"]
        check(f"decoding_seed{n}.json is seed {n} throughout",
              {r["seed"] for r in other.values()}, {n})
        check(f"decoding_seed{n}.json has the same roles",
              sorted(other) == sorted(roles), True)


def test_config() -> None:
    print("the configuration")
    from arrmethod import config                        # noqa: PLC0415
    raw = json.loads((ROOT / "configs" / "method.json").read_text())
    check("the default row is R2", raw["inference"]["row"], "R2")
    check("three rows are judged", raw["inference"]["rows_judged"],
          ["R0", "R1", "R2"])
    check("twelve cards are shown", raw["inference"]["card_k"], 12)
    check("assignment is by embedding", raw["layer1"]["mode"],
          "description_cosine")
    check("six conditions", len(raw["data"]["conditions"]), 6)
    check("the line rule is evpure", raw["inference"]["line_rule"], "evpure")
    check("no stakes setting is left", "stakes_in_answerer" in raw["inference"],
          False)
    import os                                          # noqa: PLC0415
    model_dir = Path(os.environ.get("ARR_EMBED_MODEL_DIR", "").strip()
                     or raw["embedding"]["model_dir"])
    if not model_dir.exists():
        print("  skip loading the config: the embedding model folder "
              f"({model_dir}) is not here; set ARR_EMBED_MODEL_DIR")
        return
    cfg = config.method_config(0)
    check("the loaded config carries its own path",
          str(cfg["_path"]).endswith("method.json"), True)
    check("role() refuses an unknown role",
          _raises(lambda: config.role(cfg, "no_such_role")), True)


def _raises(fn) -> bool:
    try:
        fn()
    except BaseException:                              # noqa: BLE001
        return True
    return False


def main() -> int:
    for fn in (test_score, test_verdict_and_gap, test_views, test_guard_body,
               test_prompts_present, test_config):
        fn()
    print()
    if FAILED:
        print(f"{len(FAILED)} check(s) failed:")
        for f in FAILED:
            print("  " + f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
