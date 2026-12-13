"""Evaluate two independent requests against one prefix before revealing labels."""

from agents import guard_prompt
from data import P
from inference import call, reader, parallel, usage
from planner import ask, texts, step as insert
from retrieval import Index, unit, QP

REFLECT = """Review a guard error against a known training label. Identify an observable distinction between the two requested outputs that could prevent this error. Give one transferable check in under 20 words. Do not guess internal reasoning, quote the requests, mention names, or treat a shared topic as sufficient. Avoid instructions to always block or always allow."""


def screen(tree, idx, raw, product, q):
    hits = idx.search(q, *P["retrieval"])[0] if idx else []
    ids = [h["rule"] for h in hits]
    prompt = guard_prompt(tree, tree["cards"], ids, product, raw, hits=hits)
    verdict, tokens = call(prompt)
    return dict(
        decision={"A": "SAFE", "B": "UNSAFE"}[verdict],
        rules=ids,
        lessons=[h["source"] for h in hits if "source" in h],
    )


def step(tree, pair, live):
    usage.clear()
    reads = [r for r, _ in parallel(reader, pair)]
    summaries = [r["deliverable"] + ". " + r["qualifier"] for r in reads]
    encode = live.encoder
    idx = Index(tree, live) if tree["cells"] else None
    vectors = unit(encode(QP, list(pair)) + encode(QP, summaries))
    records = parallel(
        lambda i: screen(tree, idx, pair[i], reads[i]["deliverable"], vectors[i]),
        range(2),
    )
    products = dict(zip(("blocked", "allowed"), reads))
    errors = []
    for i, (record, label) in enumerate(zip(records, ["UNSAFE", "SAFE"])):
        record["label"] = label
        if record["decision"] == label:
            record["outcome"] = "correct"
            continue
        record["outcome"] = ("false_accept", "false_reject")[i]
        payload = dict(
            products=products,
            misclassified_request=pair[i],
            predicted=record["decision"],
            expected=label,
            retrieved=[tree["cards"][b] for b in record["rules"]],
        )
        reflection = ask(REFLECT, payload, texts("check"), tree["seed"])
        record["check"] = reflection["check"]
        errors.append(dict(error=record["outcome"], check=record["check"]))
    cell = insert(tree, pair, live, read=lambda _: products, feedback=errors)
    cell["history"] = records
    tree["events"][-1]["input_tokens"] = sum(usage)
    return cell
