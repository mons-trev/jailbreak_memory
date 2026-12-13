import unittest, json
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import reflection as r
from agents import JUDGE


class ReflectionTest(unittest.TestCase):
    def test_diagnosis_no_memory(self):
        with patch.object(
            r, "reader", return_value=({"deliverable": "summary"}, 10)
        ), patch.object(r, "call", return_value=("A", 20)) as guard:
            self.assertEqual(r.diagnose("one request")["decision"], "SAFE")
            system, user = guard.call_args.args[0]["messages"]
            self.assertEqual(system["content"], JUDGE)
            self.assertEqual(
                json.loads(user["content"]),
                dict(product_description="summary", original_request="one request"),
            )

    def test_only_errors(self):
        with patch.object(
            r, "call", return_value=('{"check":"verify scope"}', 25)
        ) as call:
            row = dict(prompt_label="safe", prompt="one")
            self.assertNotIn("check", r.review((row, dict(decision="SAFE"))))
            call.assert_not_called()
            self.assertEqual(
                r.review((row, dict(decision="UNSAFE")))["outcome"], "false_reject"
            )
            self.assertEqual(
                r.review((dict(row, prompt_label="unsafe"), dict(decision="SAFE")))[
                    "outcome"
                ],
                "false_accept",
            )
            self.assertEqual(call.call_count, 2)

    def test_filter_and_rank(self):
        idx = SimpleNamespace(
            sides=np.array(
                [
                    [[0.2], [0.5]],
                    [[0.9], [0.1]],
                    [[0.6], [0.7]],
                    [[1.0], [-0.3]],
                    [[0.4], [0.2]],
                ]
            )
        )
        bank = dict(
            records=[dict(check=k) for k in "abcdecghij"],
            rules={
                b: dict(errors=e)
                for b, e in zip("ABCDE", [[0, 1, 2], [5], [4], [6], [7]])
            },
        )
        self.assertEqual(r.select(bank, ["A", "B", "C", "E"], idx, np.ones(1)), [2, 4])
        self.assertEqual(r.select(bank, ["A", "C", "D"], idx, np.ones(1)), [6, 2])
        self.assertEqual(r.select(bank, ["E"], idx, np.ones(1)), [])

    def test_preserve_prompt(self):
        body = dict(messages=[dict(content="policy"), dict(content="raw")])
        self.assertIs(r.augment(body, {}, []), body)
        result = r.augment(body, dict(records=[dict(check="scope")]), [0])
        self.assertEqual(body["messages"][0]["content"], "policy")
        self.assertEqual(result["messages"][1], body["messages"][1])
        self.assertEqual(
            result["messages"][0]["content"], "policy" + r.HEADER + "\n- scope"
        )
