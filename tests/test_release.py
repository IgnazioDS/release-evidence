import json
import unittest

import release as app


class EvidenceTests(unittest.TestCase):
    def test_pairs(self):
        for case, expected in {"failed": "failure", "missing": "missing",
                               "conflict": "conflict", "passing": "success"}.items():
            with self.subTest(case=case):
                _, runs = app.CASES[case]
                fixed = app.select_evidence(runs, app.CANDIDATE, "fixed")
                self.assertEqual(fixed["checks"]["tests"]["result"], expected)
                self.assertEqual(fixed, app.select_evidence(runs[::-1], app.CANDIDATE, "fixed"))
                self.assertNotIn(app.OTHER, json.dumps(fixed))
                if case in ("failed", "missing"):
                    baseline = app.select_evidence(runs, app.CANDIDATE, "baseline")
                    tests = baseline["checks"]["tests"]
                    self.assertEqual((tests["result"], tests["shas"]), ("success", [app.OTHER]))

    def test_pending_and_identical_duplicates(self):
        pending = app.Run("tests", app.CANDIDATE, 5, "failure", "running")
        data = app.select_evidence([pending, app.PASS, app.PASS], app.CANDIDATE, "fixed")
        self.assertEqual(data["checks"]["tests"]["result"], "success")


class AgentTests(unittest.TestCase):
    def test_response_validation(self):
        decision = {"decision": "hold", "reasons": ["Tests failed"]}
        self.assertEqual(app.parse_answer(json.dumps(decision)), decision)
        self.assertEqual(app.parse_answer('{"decision":"go","reasons":[]}')["decision"], "go")
        for invalid in ("", "[]", "false", '{"decision":"go"}', '{"decision":"maybe","reasons":["x"]}',
                        '{"decision":"go","reasons":[" "]}', '{"decision":"hold","reasons":[]}'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                app.parse_answer(invalid)

    def test_tool_error_drives_decision(self):
        class FixtureModel:
            def decide(self, checks):
                all_green = all(result == "success" for result in checks.values())
                answer = {"decision": "go" if all_green else "hold", "reasons": [checks["tests"]]}
                return answer, {"input": 42, "output": 8, "finish_reason": "stop"}

        model = FixtureModel()
        for case in ("failed", "missing", "conflict", "passing"):
            with self.subTest(case=case):
                self.assertTrue(app.review(case, "fixed", model, None)["agreed"])
        row = app.review("failed", "baseline", model, None)
        self.assertFalse(row["agreed"])
        self.assertEqual(app.evidence_summary([row])["baseline"]["false_go"], 1)
