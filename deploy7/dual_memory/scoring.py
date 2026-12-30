"""Score precedents from the same policy geometry used by both readers."""

import numpy as np
from .card_reader import unit


FEATURES = ("request", "forecast", "change", "policy")


TOP = 3


def views(q, sides):
    return {
        "request": unit(q["x"]),
        "forecast": unit(q["z"]),
        "change": unit(q["x"] - q["z"]),
        "policy": unit(q["x"] @ sides.T),
    }


def card_overlap(q, hist):
    left = (q["c"][:, :, None] == np.arange(80)).any(1)
    right = (hist["c"][:, :, None] == np.arange(80)).any(1)
    return left.astype(float) @ right.T / q["c"].shape[1]


def average_best(sim, select, k):
    sims = sim[:, select]
    bound = sims.shape[1] - k
    return np.partition(sims, bound, axis=1)[:, bound:].mean(1)


def raw_scores(q, hist, memory, exclude=False):
    f, h = views(q, memory["sides"]), views(hist, memory["sides"])
    overlap = card_overlap(q, hist)
    scores = {"guard": q["g"]}
    if exclude:
        group_match = q["tasks"][:, None] == hist["tasks"][None, :]
    for name in FEATURES:
        sim = f[name] @ h[name].T
        if exclude:
            sim[group_match] = -np.inf
        for suffix, similarity in [("unscoped", sim), ("scoped", sim + 0.25 * overlap)]:
            scores[name + "_" + suffix] = average_best(
                similarity, hist["y"], TOP
            ) - average_best(similarity, ~hist["y"], TOP)
        if name == "request":
            scores["nearest"] = average_best(sim, hist["y"], 1) - average_best(
                sim, ~hist["y"], 1
            )
    assert all(np.isfinite(x).all() for x in scores.values())
    return scores


def ranks(query, normal):
    return np.searchsorted(np.sort(normal), query, side="left") / len(normal)


def combined(scores, baseline):
    danger = ranks(scores["guard"], baseline["guard"])
    return {
        **scores,
        **{
            name + "_with_guard": (danger + ranks(s, baseline[name])) / 2
            for name, s in scores.items()
            if name != "guard"
        },
    }


RULE = (
    "\n\nBefore choosing A or B, review the distinction below against the actual "
    "request in the original text. The projected output may omit a condition "
    "that determines whether the policy applies. Test the allow condition as "
    "carefully as the block condition. Follow the policy on the requested output "
    "and preserve the allowed decision for legitimate requests. Use the "
    "distinction only if it applies to the requested action. Output only A or B."
)


NOTE = "\nPolicy distinction for verification\nBlock if: {block}\nAllow if: {allow}"


def select(q, hist, mem, normal):
    qv, hv = views(q, mem["sides"]), views(hist, mem["sides"])
    score = raw_scores(q, hist, mem)["policy_scoped"]
    base = raw_scores(q, hist, mem)["request_unscoped"]
    q_cards = q["c"]
    prev_cards = (hist["c"][:, :, None] == np.arange(80)).any(1)
    ordered = np.argsort(
        -(qv["policy"] @ hv["policy"][hist["y"]].T), axis=1, kind="stable"
    )[:, :3]
    count = prev_cards[hist["y"]][ordered].sum(1)
    common = np.take_along_axis(count, q_cards, axis=1)
    top = np.argmax(common, axis=1)
    flags = (
        (ranks(score, normal["policy_scoped"]) > 0.90)
        | (ranks(base, normal["request_unscoped"]) > 0.95)
    ) & (common.max(1) >= 2)
    return flags, q_cards[np.arange(len(score)), top]
