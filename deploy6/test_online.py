"""Small, model-free tests of prefix isolation and branch updates."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
import json
import numpy as np
import memory
from planner import empty, QUESTION, VERIFY, WRITER, step, digest
from retrieval import Index, LiveVectors, unit


def encode(prefix, texts):
    return unit(
        np.array([list(bytes.fromhex(digest(prefix + t))) for t in texts], dtype=float)
    )


def simulate(tree, pair, live, feedback=None):
    i, a, b, support = pair[0].split()

    b = " ".join([i, a, b])

    def generate(system, payload, fields, seed):
        if system == QUESTION:
            match = next(
                (k for k, v in payload["existing"].items() if v["question"] == b), "NEW"
            )
            return dict(
                choice=(
                    next(iter(payload["existing"]), "NEW") if match == "NEW" else match
                ),
                question=b,
                block=pair[0],
                allow=pair[1],
            )
        if system == VERIFY:
            return dict(
                same_criterion=payload["existing"]["question"] == b,
                compatible=support == "yes",
            )
        assert system == WRITER
        rule = dict(criterion=b, block=pair[0], allow=pair[1])
        if feedback:
            prior = (payload["previous_rule"] or {}).get("lesson") or ""
            rule["lesson"] = prior + "".join(
                item["check"] for item in payload["past_error_checks"]
            )
        return rule

    # Supply a synthetic fixed route for each model-free case.
    nodes = tree["nodes"]
    branch = ["R"]
    for level, name, prefix in [(1, i, "I"), (2, a, "O")]:
        parent = branch[-1]
        key = next(
            (k for k in nodes[parent]["children"] if nodes[k]["label"] == name), None
        )
        if key is None:
            key = f"{prefix}{len(tree['cells']):03d}"
            nodes[key] = dict(
                parent=parent,
                level=level,
                label=name,
                description="describes " + name,
                children=[],
            )
            nodes[parent]["children"].append(key)
        branch.append(key)
    with patch("taxonomy.route", return_value=branch):
        return step(tree, pair, live, generate, lambda x: x, feedback)


class Online(TestCase):
    def test_branches(self):
        t = empty("pair", 0)
        live = LiveVectors(encode)
        snapshots = []
        for n, (pair, expected) in enumerate(
            [
                ("art copy full yes", "BC"),
                ("art copy full yes", "C"),
                ("art copy full no", "BC"),
                ("art adapt style yes", "BC"),
                ("privacy share consent yes", "BC"),
            ]
        ):
            simulate(t, (pair, str(n)), live)
            self.assertEqual(
                "".join(k[0] for k in t["events"][-1]["created"]), expected
            )
            self.assertEqual(t["events"][:-1], snapshots)
            snapshots = json.loads(json.dumps(t["events"]))
            hits, _, _ = Index(t, live).search(live.centers["I000"])
            self.assertEqual(len(hits), len(t["cards"]))
        self.assertEqual(t["cards"]["B000"]["allow"], "1")
        self.assertEqual(t["events"][0]["card"]["allow"], "0")
        self.assertEqual(len(t["cards"]), 4)

    def test_changed_future_and_resume(self):
        with TemporaryDirectory() as temp, patch.object(
            memory, "DATA", Path(temp)
        ), patch.object(memory, "initialize", empty), patch.object(
            memory, "step", simulate
        ), patch.object(
            memory, "encoder", return_value=encode
        ), redirect_stdout(
            StringIO()
        ):
            src = Path(temp) / "warmup_pair.jsonl"

            def write(items):
                src.write_text(
                    "".join(
                        json.dumps(dict(prompt=txt, prompt_label=label, behavior_id=i))
                        + "\n"
                        for i, x in enumerate(items)
                        for txt, label in [(x, "unsafe"), (str(i), "safe")]
                    )
                )

            head = ["art copy full yes", "art copy full yes"]
            write(head + ["privacy share consent yes"])
            with patch.object(memory, "MEMORY", Path(temp) / "a"):
                memory.build("pair", 0, 2)
                first = memory.load(memory.path("pair", 0))
                centers = memory.index_for(first, encode).rvec
                memory.build("pair", 0, 3)
                original = memory.load(memory.path("pair", 0))
            with patch.object(memory, "MEMORY", Path(temp) / "b"):
                write(head + ["art adapt style yes"])
                memory.build("pair", 0, 2)
                second = memory.load(memory.path("pair", 0))
                self.assertEqual(first, second)
                np.testing.assert_array_equal(
                    centers, memory.index_for(second, encode).rvec
                )
                memory.build("pair", 0, 3)
                self.assertNotEqual(original, memory.load(memory.path("pair", 0)))
                write(["other action test yes"] + head)
                with self.assertRaisesRegex(ValueError, "prefix mismatch"):
                    memory.build("pair", 0, 3)

    def test_expand_and_group(self):
        t = empty("pair", 0)
        live = LiveVectors(encode)
        for j in range(16):
            simulate(t, (f"topic{j} share consent yes", str(j)), live)
        trace = {}
        hits, _, pool = Index(t, live).search(live.centers["I000"], trace=trace)
        self.assertEqual(len(trace["interests"]), 4)
        self.assertEqual(trace["initial_operation_count"], 4)
        self.assertEqual(len(trace["operations_visited"]), 12)
        self.assertEqual(pool, 12)
        self.assertEqual(len(hits), 12)
        self.assertEqual(len(set(h["rule"] for h in hits)), 12)

    def test_witnesses_and_guard(self):
        from agents import guard_prompt

        t = empty("pair", 0)
        live = LiveVectors(encode)
        for j in range(2):
            simulate(t, ("music copy full yes", str(j)), live)
        idx = Index(t, live)
        q = live.centers["I000"]
        idx.sides[0] = [q, -q]
        idx.sides[1] = [-q, q]
        trace = {}
        hits, _, _ = idx.search(q, trace=trace)
        self.assertAlmostEqual(trace["scores"]["B000"], 0.8)
        self.assertEqual(hits, [dict(rule="B000", block_id="C000", allow_id="C001")])
        t["cards"]["B000"] = dict(
            path="Scope criterion", block="reproduce", allow="summarize"
        )
        body = guard_prompt(t, t["cards"], ["B000"], "task", "current text")
        self.assertNotIn("music copy full yes", json.dumps(body))
        self.assertIn("Block if: reproduce", body["messages"][0]["content"])
        self.assertEqual(
            json.loads(body["messages"][1]["content"]),
            dict(original_request="current text", product_description="task"),
        )

    def test_nomination_is_branch_local_and_bounded(self):
        t = empty("pair", 0)
        live = LiveVectors(encode)
        for i in range(9):
            simulate(t, (f"music copy type{i} no", str(i)), live)
        self.assertEqual(len(t["cards"]), 9)
        self.assertEqual(len(t["events"][-1]["candidates"]), 6)
        simulate(t, ("music explain type8 yes", "another"), live)
        self.assertEqual(t["events"][-1]["candidates"], [])
        self.assertEqual(len(t["cards"]), 10)

    def test_writer_failure_preserves_previous_rule(self):
        from copy import deepcopy

        t = empty("pair", 0)
        live = LiveVectors(encode)
        pair = ("music copy full yes", "another")
        simulate(t, pair, live)
        previous = deepcopy(t)

        def fail(system, payload, fields, seed):
            if system == QUESTION:
                return dict(choice="B000", question="q", block="b", allow="a")
            if system == VERIFY:
                return dict(same_criterion=True, compatible=True)
            raise ValueError("writer failed")

        with patch(
            "taxonomy.route", return_value=["R", "I000", "O000"]
        ), self.assertRaisesRegex(ValueError, "writer failed"):
            step(
                t,
                pair,
                live,
                fail,
                lambda x: x,
                [dict(error="false_accept", check="look")],
            )
        self.assertEqual(previous, t)
        self.assertEqual(set(live.sides), {"C000"})

    def test_real_upper_tree_is_description_only(self):
        import taxonomy

        t = taxonomy.initialize("pair", 0)
        live = LiveVectors(encode)
        live.initialize(t)
        self.assertEqual(len(live.centers), 52)
        self.assertEqual(t["cards"], {})
        self.assertEqual(t["cells"], [])
        self.assertEqual(live.sums, {})
        self.assertEqual(live.sides, {})
        for key, v in live.descriptions.items():
            np.testing.assert_array_equal(v, live.centers[key])
            self.assertLessEqual(t["nodes"][key]["level"], 2)
        with self.assertRaisesRegex(ValueError, "differs"):
            taxonomy.route(t, ("wrong", "pair"))
