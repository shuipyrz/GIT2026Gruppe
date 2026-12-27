"""Offline regression tests using the saved pilot responses."""
import copy
import hashlib
import json
import unittest

import run_prompt_comparison as runner


class EvidenceRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = runner.PREVIOUS_RUN
        cls.plan = runner.read_json(cls.folder / "request_plan.json")
        cls.l1, cls.l2, _ = runner.original.load_taxonomy()
        cls.raw = sorted((cls.folder / "raw_responses").glob("*enhanced*.json"))

    def test_saved_responses(self):
        self.assertEqual(len(self.raw), 3)
        for path in self.raw:
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            content = runner.read_json(path)["choices"][0]["message"]["content"]
            rows = runner.parse_response(content, self.plan[1], self.l1, self.l2)
            self.assertEqual(len(rows), len(self.plan[1]["keys"]))
            invalid = [r for r in rows if r["evidence_validation"] == "invalid"]
            if path.name.endswith(("_1.json", "_2.json")):
                self.assertEqual(len(invalid), 1)
            else:
                self.assertEqual(invalid, [])
            self.assertTrue(any(r["evidence_normalizations"] for r in rows))
            self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_false_evidence_is_not_verified(self):
        content = runner.read_json(self.raw[0])["choices"][0]["message"]["content"]
        obj = copy.deepcopy(json.loads(content))
        obj["results"][0]["supporting_evidence"] = [
            {"source": "example_values", "value": "[999999999]", "interpretation": "Invented"}
        ]
        rows = runner.parse_response(json.dumps(obj), self.plan[1], self.l1, self.l2)
        self.assertEqual(rows[0]["evidence_validation"], "invalid")
        self.assertEqual(rows[0]["supporting_evidence"], [])
        self.assertTrue(rows[0]["evidence_errors"])

    def test_core_remains_strict(self):
        content = runner.read_json(self.raw[0])["choices"][0]["message"]["content"]
        for key, value in (("node_id", "missing"), ("L1_code", "L99"),
                           ("confidence", 2), ("field_name", "wrong")):
            obj = json.loads(content)
            obj["results"][0][key] = value
            with self.assertRaises(ValueError):
                runner.parse_response(json.dumps(obj), self.plan[1], self.l1, self.l2)
        obj = json.loads(content)
        del obj["results"][0]["reasoning"]
        with self.assertRaises(ValueError):
            runner.parse_response(json.dumps(obj), self.plan[1], self.l1, self.l2)
        obj = json.loads(content)
        obj["results"].pop()
        with self.assertRaises(ValueError):
            runner.parse_response(json.dumps(obj), self.plan[1], self.l1, self.l2)

    def test_numeric_codes(self):
        self.assertEqual(runner.normalize_evidence_value("12.0", 12), (12, "numeric_string"))
        for value, actual in (("012", 12), ("12", "0012"), ("[1,2]", [1, 3]),
                              ("true", True), ("[true]", [1])):
            with self.assertRaises(ValueError):
                runner.normalize_evidence_value(value, actual)

    def test_baseline_unchanged(self):
        old = runner.read_json(runner.OUTPUT / "run_05c1136e1b02" / "request_plan.json")
        baseline = next(b for b in self.plan if b["arm"] == "baseline")
        self.assertEqual(baseline["request"], old[0]["request"])
        saved = runner.read_json(self.folder / "checkpoints" / "0000_baseline.json")
        self.assertEqual(len(runner.parse_response(saved["content"], baseline, self.l1, self.l2)), 7)


if __name__ == "__main__":
    unittest.main()
