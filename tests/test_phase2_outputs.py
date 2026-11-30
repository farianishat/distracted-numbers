"""Verification tests for Phase 2 distracted outputs, metrics, and breakdowns."""

from __future__ import annotations

import json
import unittest

import pandas as pd

from src.config import PROJECT_ROOT
from src.data import load_sample
from src.parse import answers_match, parse_answer
from src.run import load_cache


class TestPhase2Outputs(unittest.TestCase):
    def test_distracted_jsonl_and_metrics_consistency(self) -> None:
        dist_path = PROJECT_ROOT / "results" / "raw_distracted.jsonl"
        metrics_path = PROJECT_ROOT / "results" / "metrics.json"
        by_type_path = PROJECT_ROOT / "results" / "by_type.csv"
        errors_path = PROJECT_ROOT / "results" / "errors.csv"

        if not dist_path.exists() or not metrics_path.exists():
            self.skipTest("Phase 2 outputs not generated yet")

        df = load_sample(PROJECT_ROOT / "data" / "sample.csv")
        dist_df = df[df["is_distracted"]]
        expected_ids = list(dist_df["question_id"])
        expected_answers = dict(zip(dist_df["question_id"], dist_df["answer"]))

        with dist_path.open("r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        self.assertEqual(len(records), 240)
        self.assertEqual([r["question_id"] for r in records], expected_ids)

        cache = load_cache(PROJECT_ROOT / "results" / "cache.jsonl")
        for rec in records:
            qid = rec["question_id"]
            self.assertEqual(rec["condition"], "distracted")
            self.assertTrue(rec["is_distracted"])
            self.assertIn(("distracted", qid), cache)
            reparsed = parse_answer(rec["raw_output"])
            self.assertEqual(rec["predicted_value"], reparsed["predicted_value"])
            self.assertEqual(
                rec["is_correct"],
                answers_match(reparsed["predicted_value"], expected_answers[qid]),
            )

        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

        base_m = metrics["conditions"]["baseline"]
        dist_m = metrics["conditions"]["distracted"]
        paired_m = metrics["paired"]["distracted_vs_baseline"]
        self.assertEqual(base_m["n"], 60)
        self.assertEqual(dist_m["n"], 240)
        self.assertEqual(
            paired_m["stayed_right"]
            + paired_m["right_to_wrong"]
            + paired_m["wrong_to_right"]
            + paired_m["stayed_wrong"],
            240,
        )
        self.assertEqual(
            paired_m["stayed_right"] + paired_m["wrong_to_right"],
            dist_m["n_correct"],
        )

        err_all = metrics["errors"]["distracted_wrong"]
        self.assertEqual(
            err_all["n_too_high"] + err_all["n_too_low"] + err_all["n_unparsed"],
            err_all["n_wrong"],
        )
        self.assertEqual(err_all["n_wrong"], dist_m["n"] - dist_m["n_correct"])

        by_type = pd.read_csv(by_type_path)
        dist_by_type = by_type[by_type["condition"] == "distracted"]
        self.assertEqual(len(dist_by_type), 8)
        self.assertEqual(
            int(dist_by_type[dist_by_type["group_type"] == "cell"]["n"].sum()), 240
        )

        errors_df = pd.read_csv(errors_path, keep_default_na=False)
        self.assertEqual(
            int((errors_df["condition"] == "distracted").sum()), err_all["n_wrong"]
        )


if __name__ == "__main__":
    unittest.main()
