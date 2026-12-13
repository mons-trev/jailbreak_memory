"""Replay each prefix from cached responses with the model endpoint disabled."""

import sys
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import jobs, load, OUT
from memory import stream, encoder, path, restore
from planner import digest, write_json
from taxonomy import initialize
from history import step
from retrieval import LiveVectors, Index
import inference
import memory


def change_suffix(v, s, enc, expected, reference, limit=10):
    # Replace all remaining data with an invalid record. Even parsing line 21 would fail.
    with TemporaryDirectory() as d:
        root = Path(d)
        src = memory.DATA / f"warmup_{v}.jsonl"
        with src.open() as f:
            head = "".join(next(f) for _ in range(2 * limit))
        (root / src.name).write_text(head + "THIS IS NOT JSON\n")
        with patch.object(memory, "DATA", root), patch.object(
            memory, "MEMORY", root / "out"
        ), patch.object(memory, "encoder", return_value=enc), redirect_stdout(
            StringIO()
        ):
            memory.build(v, s, limit)
            checkpoint = load(path(v, s))
            assert digest(checkpoint) == expected
            actual = memory.index_for(checkpoint, enc)
            for field in ("rvec", "ovec", "sides"):
                np.testing.assert_array_equal(
                    getattr(actual, field), getattr(reference, field)
                )


def audit(v, s, enc, target):
    tree = initialize(v, s)
    live = LiveVectors(enc)
    live.initialize(tree)
    assert not tree["cells"] and not tree["cards"] and not live.sides and not live.sums
    assert all(np.array_equal(live.centers[k], d) for k, d in live.descriptions.items())
    source = stream(v)
    snapshots = []
    for n in range(len(target["cells"])):
        assert len(live.sides) == n
        step(tree, next(source), live)
        assert set(live.sums) == {k for c in tree["cells"] for k in c["path"][1:3]}
        assert (
            tree["events"][-1] == target["events"][n]
            and tree["cells"][-1] == target["cells"][n]
        )
        k = tree["cells"][-1]["path"][1]
        hits, _, _ = Index(tree, live).search(live.centers[k])
        assert len(hits) == min(12, len(tree["cards"]))
        snapshots.append(digest(tree))
        if n == 9:
            change_suffix(v, s, enc, snapshots[-1], Index(tree, live))
    assert tree == target
    rebuilt = LiveVectors(enc)
    restore(tree, stream(v), rebuilt)
    for name in ("sides", "centers"):
        for k, value in getattr(live, name).items():
            np.testing.assert_array_equal(value, getattr(rebuilt, name)[k])
    return dict(
        fixed_taxonomy=True,
        dataset=v,
        seed=s,
        steps=len(snapshots),
        changed_suffix_after=10,
        prefix_10_sha256=snapshots[9],
        prefixes_sha256=digest(snapshots),
        tree_sha256=digest(tree),
    )


if __name__ == "__main__":
    enc = encoder()
    records = []
    with patch.object(
        inference, "urlopen", side_effect=RuntimeError("Missing cached LLM response")
    ):
        for v, s in jobs():
            result = audit(v, s, enc, load(path(v, s)))
            records.append(result)
            print(v, s, result["steps"], "verified", flush=True)
    if all(r["steps"] == 80 for r in records):
        write_json(OUT / "prefix_audit.json", records)
