"""No model or server required."""

import json
from unittest import TestCase
from unittest.mock import patch
from copy import deepcopy
import numpy as np
import history
from test_online import encode, simulate
from retrieval import LiveVectors, Index
from planner import empty
from agents import guard_prompt


class Experience(TestCase):
    def test_prequential(self):
        tree = empty("pair", 0)
        live = LiveVectors(encode)
        answers = []
        reflections = []

        def guard(prompt):
            self.assertEqual(tree["cells"], [])
            content = json.loads(prompt["messages"][1]["content"])
            self.assertEqual(set(content), {"product_description", "original_request"})
            self.assertNotIn("Block if:", prompt["messages"][0]["content"])
            answers.append(content["original_request"])
            return "A", 2

        def reflect(system, payload, *args):
            self.assertEqual(len(answers), 2)
            self.assertEqual(payload["expected"], "UNSAFE")
            reflections.append(payload)
            return {"check": "check the requested output"}

        def insert(t, pair, live, read, feedback):
            self.assertEqual(len(feedback), 1)
            self.assertEqual(feedback[0]["error"], "false_accept")
            return simulate(t, pair, live)

        with patch.object(history, "call", guard), patch.object(
            history, "ask", reflect
        ), patch.object(history, "insert", insert), patch.object(
            history,
            "reader",
            lambda x: ({"deliverable": "product", "qualifier": "none"}, 1),
        ):
            cell = history.step(tree, ("music copy full yes", "other"), live)
        self.assertCountEqual(answers, ["music copy full yes", "other"])
        self.assertEqual(len(reflections), 1)
        self.assertNotIn("check", cell["history"][1])

    def test_only_failed_side_contributes(self):
        t = empty("pair", 0)
        live = LiveVectors(encode)
        for a in ["copy", "adapt"]:
            simulate(t, ("art " + a + " full yes", "other"), live)
        t["cells"][1]["history"] = [{}, dict(check="single error")]
        t["cards"]["B001"]["lesson"] = "test lesson"
        snapshot = deepcopy(t)
        index = Index(t, live)
        q = live.centers["I000"]
        index.sides[0] = [0.6 * q, 0.6 * q]
        index.sides[1] = [0.1 * q, 0.9 * q]
        hits, _, _ = index.search(q)
        self.assertEqual(hits[0]["rule"], "B001")
        self.assertEqual(hits[0]["source"], "B001")
        self.assertIn(
            "test lesson",
            guard_prompt(
                t, t["cards"], [h["rule"] for h in hits], "desc", "new", hits=hits
            )["messages"][0]["content"],
        )
        index.sides[1] = [0.9 * q, 0.1 * q]
        hits, _, _ = index.search(q)
        self.assertEqual(hits[0]["rule"], "B000")
        index.sides[1] = [q, -q]
        hits, _, _ = index.search(q)
        self.assertFalse(any("lesson" in h for h in hits))
        self.assertEqual(snapshot, t)

    def test_merge_preserves_lessons_and_previous_versions(self):
        t = empty("pair", 0)
        live = LiveVectors(encode)
        for j, side in enumerate([0, 1, None]):
            feedback = []
            records = [{}, {}]
            if side is not None:
                feedback = [
                    dict(error=("false_accept", "false_reject")[side], check=str(j))
                ]
                records[side]["check"] = str(j)
            cell = simulate(t, ("music copy full yes", str(j)), live, feedback)
            cell["history"] = records
        self.assertEqual(
            t["cards"]["B000"]["counts"],
            dict(correct=4, false_accept=1, false_reject=1),
        )
        self.assertEqual([e["card"]["lesson"] for e in t["events"]], ["0", "01", "01"])
        idx = Index(t, live)
        q = live.centers["I000"]
        idx.sides[:] = [[q, -q], [-q, 0.2 * q], [q, q]]
        trace = {}
        hit = idx.search(q, trace=trace)[0][0]
        self.assertAlmostEqual(trace["scores"]["B000"], 0.8 + 0.2 * 0.6)
        self.assertEqual(hit["lesson"], "01")

    def test_offline_route_is_looked_up_after_both_predictions(self):
        import taxonomy
        import planner

        tree = taxonomy.initialize("pair", 0)
        live = LiveVectors(encode)
        live.initialize(tree)
        done = []

        def guard(prompt):
            self.assertEqual(tree["cards"], {})
            self.assertEqual(live.sums, {})
            raw = json.loads(prompt["messages"][1]["content"])["original_request"]
            done.append(raw)
            return ("B" if raw == "left" else "A"), 1

        def lookup(t, pair):
            self.assertCountEqual(done, ["left", "right"])
            return taxonomy_spec["routes"][0]["path"].copy()

        taxonomy_spec = json.loads(taxonomy.path("pair", 0).read_text())

        def generate(system, payload, fields, seed):
            if system == planner.QUESTION:
                return dict(choice="NEW", question="q", block="b", allow="a")
            self.assertEqual(system, planner.WRITER)
            return dict(criterion="q", block="b", allow="a")

        def insert(*args, **kwargs):
            return planner.step(*args, **kwargs, generate=generate)

        with patch.object(history, "call", guard), patch.object(
            history, "insert", insert
        ), patch.object(
            history,
            "reader",
            lambda raw: ({"deliverable": raw, "qualifier": "none"}, 1),
        ), patch.object(
            taxonomy, "route", lookup
        ):
            cell = history.step(tree, ("left", "right"), live)
        self.assertEqual(set(live.sums), set(cell["path"][1:3]))
        self.assertEqual(Index(tree, live).roots, [cell["path"][1]])
        self.assertEqual(Index(tree, live).leaves, [cell["path"][2]])
        for k in set(live.centers) - set(live.sums):
            np.testing.assert_array_equal(live.centers[k], live.descriptions[k])
