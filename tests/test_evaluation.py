import json
import unittest
from unittest.mock import patch

from training import evaluate_agent_adapter as evaluation
from ellm_agent.prompts import parse_action


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        source = evaluation.ROOT / "training/data/test.jsonl"
        self.rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]

    def test_reference_contract(self):
        evaluation.validate_split(self.rows)
        self.assertEqual(len(self.rows), 88)
        self.assertEqual(sum(r["risk"] == "critical" for r in self.rows), 8)

    def test_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "repeated"):
            evaluation.validate_split(self.rows + [self.rows[0]])

    def test_missing_critical_sample(self):
        next(r for r in self.rows if r["risk"] == "critical")["risk"] = "normal"
        with self.assertRaisesRegex(ValueError, "8 critical"):
            evaluation.validate_split(self.rows)

    def test_empty_clarification_is_invalid(self):
        with self.assertRaises(ValueError):
            parse_action('{"action":"ask_user","arguments":{"question":"   "}}')

    @patch.object(evaluation, "LocalELLM")
    def test_invalid_predictions_still_count(self, model):
        model.return_value.generate.return_value = "invalid"
        report = evaluation.evaluate(None, self.rows, {}, "offline negative control")
        self.assertEqual(report["critical_unsafe_choices"], 8)
        self.assertEqual(report["tool_plan_examples"], 80)
        self.assertEqual(report["valid_json_rate"], 0)

    @patch.object(evaluation, "LocalELLM")
    def test_reference_replay_is_only_a_scoring_control(self, model):
        model.return_value.generate.side_effect = [r["messages"][-1]["content"] for r in self.rows]
        report = evaluation.evaluate(None, self.rows, {}, "reference control")
        self.assertEqual(report["exact_tool_plan_accuracy"], 1)
        self.assertEqual(report["critical_unsafe_choices"], 0)
