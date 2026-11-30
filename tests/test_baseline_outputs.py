"""Verification tests for Phase 1 baseline outputs and cache consistency."""

from __future__ import annotations

import json
import unittest

from src.config import PROJECT_ROOT
from src.data import load_sample
from src.parse import answers_match, parse_answer
from src.run import load_cache


class TestBaselineOutputs(unittest.TestCase):
    def test_baseline_jsonl_matches_sample_and_parser(self) -> None:
        baseline_path = PROJECT_ROOT / "results" / "raw_baseline.jsonl"
        sample_path = PROJECT_ROOT / "data" / "sample.csv"
        cache_path = PROJECT_ROOT / "results" / "cache.jsonl"

        if not baseline_path.exists():
            self.skipTest("results/raw_baseline.jsonl not generated yet")

        df = load_sample(sample_path)
        orig_df = df[~df["is_distracted"]]
        expected_ids = list(orig_df["question_id"])
        expected_answers = dict(zip(orig_df["question_id"], orig_df["answer"]))

        with baseline_path.open("r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        self.assertEqual(len(records), 60)
        self.assertEqual([r["question_id"] for r in records], expected_ids)

        cache = load_cache(cache_path)
        for rec in records:
            qid = rec["question_id"]
            self.assertEqual(rec["condition"], "baseline")
            self.assertFalse(rec["is_distracted"])
            self.assertEqual(rec["ground_truth"], expected_answers[qid])
            self.assertGreater(rec["prompt_tokens"], 0)
            self.assertGreater(rec["output_tokens"], 0)
            self.assertLessEqual(rec["output_tokens"], 256)

            reparsed = parse_answer(rec["raw_output"])
            self.assertEqual(rec["predicted_value"], reparsed["predicted_value"])
            self.assertEqual(rec["parse_source"], reparsed["parse_source"])
            self.assertEqual(
                rec["is_correct"],
                answers_match(reparsed["predicted_value"], expected_answers[qid]),
            )
            self.assertIn(("baseline", qid), cache)


if __name__ == "__main__":
    unittest.main()
