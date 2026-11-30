"""Unit tests for dataset sampling and numeric answer parsing."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.config import PROJECT_ROOT
from src.data import load_sample
from src.parse import answers_match, parse_answer


class TestParseAnswer(unittest.TestCase):
    def test_standard_hash_marker(self) -> None:
        res = parse_answer("Step 1: 60 + 12 = 72.\n#### 72")
        self.assertEqual(res["predicted_value"], 72.0)
        self.assertEqual(res["parse_source"], "hash_marker")
        self.assertTrue(res["has_hash_marker"])
        self.assertFalse(res["parse_failed"])

    def test_last_number_after_hash_marker(self) -> None:
        res = parse_answer("Reasoning...\n#### 60 + 12 = 72")
        self.assertEqual(res["predicted_value"], 72.0)
        self.assertEqual(res["parse_source"], "hash_marker")

    def test_multiple_hash_markers(self) -> None:
        res = parse_answer("Draft #### 10\nFinal #### 72")
        self.assertEqual(res["predicted_value"], 72.0)
        self.assertEqual(res["parse_source"], "hash_marker")

    def test_commas_currency_boxed_and_trailing_dot(self) -> None:
        self.assertEqual(parse_answer("#### 845,640")["predicted_value"], 845640.0)
        self.assertEqual(parse_answer("#### $1,250.")["predicted_value"], 1250.0)
        self.assertEqual(parse_answer(r"#### \boxed{307}")["predicted_value"], 307.0)
        self.assertEqual(parse_answer("#### -15.5")["predicted_value"], -15.5)

    def test_hyphenated_subtraction_does_not_negate_result(self) -> None:
        res = parse_answer("100-28=72")
        self.assertEqual(res["predicted_value"], 72.0)
        res2 = parse_answer("Total is 100-28")
        self.assertEqual(res2["predicted_value"], 28.0)

    def test_fallback_without_hash_marker(self) -> None:
        res = parse_answer("Therefore Steve is 72 inches tall.")
        self.assertEqual(res["predicted_value"], 72.0)
        self.assertEqual(res["parse_source"], "fallback_last_number")
        self.assertFalse(res["has_hash_marker"])
        self.assertFalse(res["parse_failed"])

    def test_fallback_when_hash_marker_has_no_digits(self) -> None:
        res = parse_answer("The total is 72.\n#### unknown")
        self.assertEqual(res["predicted_value"], 72.0)
        self.assertEqual(res["parse_source"], "fallback_last_number")
        self.assertTrue(res["has_hash_marker"])

    def test_unparsed_output(self) -> None:
        res = parse_answer("I am not sure how to solve this problem.")
        self.assertIsNone(res["predicted_value"])
        self.assertIsNone(res["predicted_raw"])
        self.assertEqual(res["parse_source"], "unparsed")
        self.assertTrue(res["parse_failed"])

    def test_answers_match(self) -> None:
        self.assertTrue(answers_match(845640.0, "845,640"))
        self.assertTrue(answers_match(72.0, "72"))
        self.assertFalse(answers_match(71.0, "72"))
        self.assertFalse(answers_match(None, "72"))


class TestSampleDataset(unittest.TestCase):
    def test_sample_csv_stratification(self) -> None:
        sample_path = PROJECT_ROOT / "data" / "sample.csv"
        if not sample_path.exists():
            self.skipTest("data/sample.csv not generated yet")

        df = load_sample(sample_path)
        self.assertEqual(len(df), 300)
        self.assertEqual(df["question_id"].nunique(), 300)
        self.assertEqual(df["base_id"].nunique(), 60)

        originals = df[~df["is_distracted"]]
        distracted = df[df["is_distracted"]]
        self.assertEqual(len(originals), 60)
        self.assertEqual(len(distracted), 240)

        expected_combos = {
            ("in_range", "in_topic"),
            ("in_range", "out_topic"),
            ("out_range", "in_topic"),
            ("out_range", "out_topic"),
        }
        for base_id, group in df.groupby("base_id"):
            self.assertEqual(len(group), 5, f"Unexpected row count for {base_id}")
            orig_rows = group[~group["is_distracted"]]
            dist_rows = group[group["is_distracted"]]
            self.assertEqual(len(orig_rows), 1)
            combos = set(zip(dist_rows["number_label"], dist_rows["sentence_label"]))
            self.assertEqual(combos, expected_combos, f"Missing combos for {base_id}")
            self.assertTrue(all(num != "n/a" and num != "" for num in dist_rows["number"]))


if __name__ == "__main__":
    unittest.main()
