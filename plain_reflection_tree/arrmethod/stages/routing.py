"""The same cosine router for filing pairs and routing individual requests."""

from __future__ import annotations

from ..encoder import top, unit

MODE = "description_cosine"


def queries(vec, prompts, lines):
    if len(prompts) != len(lines):
        raise ValueError("Mismatched requests and forecasts")
    return unit(vec.query(prompts) + vec.query(lines))


def pair_queries(q):
    if len(q) % 2:
        raise ValueError("Unpaired warmup rows")
    return unit(q[0::2] + q[1::2])


def descriptions(vec, nodes):
    return vec.doc([n["name"] + ". " + n["definition"] for n in nodes])


def ranked(q, descriptions):
    return top(descriptions @ q, len(descriptions))


def assign(qs, vec, nodes):
    targets = descriptions(vec, nodes)
    return [int(ranked(q, targets)[0]) for q in qs]


def actions(qs, vec, candidates, minimum, other):
    # Remove under-supported actions and re-score against the final
    # vocabulary. Folding them blindly into "other" changes the rule at test.
    targets = descriptions(vec, candidates)
    picked = [int(ranked(q, targets)[0]) for q in qs]
    keep = [
        j
        for j, n in enumerate(candidates)
        if n["name"] == other or picked.count(j) >= minimum
    ]
    if len(keep) == len(candidates):
        return picked
    remaining = targets[keep]
    return [keep[ranked(q, remaining)[0]] for q in qs]
