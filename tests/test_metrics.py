"""Unit tests for statistical metrics, McNemar test, and error-direction labeling."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.metrics import (
    bootstrap_accuracy_ci,
    classify_error,
    compute_paired_stats,
    evaluate_all,
)


class TestMetrics(unittest.TestCase):
    def test_bootstrap_accuracy_ci(self) -> None:
        flags = [True] * 8 + [False] * 2
        acc, lo, hi = bootstrap_accuracy_ci(flags, n_bootstrap=500, ci_level=0.95, seed=42)
        self.assertAlmostEqual(acc, 0.8)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(lo, acc)
        self.assertGreaterEqual(hi, acc)
        self.assertLessEqual(hi, 1.0)

    def test_compute_paired_stats_mcnemar(self) -> None:
        base = [True, True, True, False, False]
        comp = [True, False, False, True, False]
        res = compute_paired_stats(base, comp)
        self.assertEqual(res["stayed_right"], 1)
        self.assertEqual(res["right_to_wrong"], 2)
        self.assertEqual(res["wrong_to_right"], 1)
        self.assertEqual(res["stayed_wrong"], 1)
        self.assertEqual(res["mcnemar_method"], "exact_binomial")
        self.assertGreater(res["mcnemar_p"], 0.0)
        self.assertLessEqual(res["mcnemar_p"], 1.0)

    def test_classify_error_directions_and_distractor_borrowing(self) -> None:
        base_rec = {
            "question_id": "q00_in_range_in_topic",
            "ground_truth": "100",
            "distractor_number": "25",
            "is_correct": False,
            "parse_failed": False,
        }
        r_exact = classify_error({**base_rec, "predicted_value": 25.0})
        self.assertEqual(r_exact["error_direction"], "too_low")
        self.assertTrue(r_exact["uses_distractor"])
        self.assertEqual(r_exact["distractor_match_type"], "exact_distractor")

        r_plus = classify_error({**base_rec, "predicted_value": 125.0})
        self.assertEqual(r_plus["error_direction"], "too_high")
        self.assertTrue(r_plus["uses_distractor"])
        self.assertEqual(r_plus["distractor_match_type"], "true_plus_distractor")

        r_minus = classify_error({**base_rec, "predicted_value": 75.0})
        self.assertEqual(r_minus["error_direction"], "too_low")
        self.assertTrue(r_minus["uses_distractor"])
        self.assertEqual(r_minus["distractor_match_type"], "true_minus_distractor")

        r_other = classify_error({**base_rec, "predicted_value": 140.0})
        self.assertEqual(r_other["error_direction"], "too_high")
        self.assertFalse(r_other["uses_distractor"])
        self.assertEqual(r_other["distractor_match_type"], "none")

        r_unparsed = classify_error({**base_rec, "predicted_value": None, "parse_failed": True})
        self.assertEqual(r_unparsed["error_direction"], "unparsed")
        self.assertFalse(r_unparsed["uses_distractor"])

    def test_evaluate_all_end_to_end_on_synthetic_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            base_recs = [
                {
                    "condition": "baseline",
                    "question_id": "q00_orig",
                    "base_id": "q00",
                    "is_distracted": False,
                    "number_label": "original",
                    "sentence_label": "original",
                    "role_label": "original",
                    "distractor_number": "",
                    "ground_truth": "50",
                    "predicted_raw": "50",
                    "predicted_value": 50.0,
                    "parse_source": "hash_marker",
                    "has_hash_marker": True,
                    "parse_failed": False,
                    "is_correct": True,
                    "output_tokens": 20,
                }
            ]
            combos = [
                ("in_range", "in_topic", False, "10", 10.0),
                ("in_range", "out_topic", False, "10", 60.0),
                ("out_range", "in_topic", True, "500", 50.0),
                ("out_range", "out_topic", False, "500", 40.0),
            ]
            dist_recs = []
            for num_lbl, sent_lbl, ok, dnum, pred in combos:
                dist_recs.append(
                    {
                        "condition": "distracted",
                        "question_id": f"q00_{num_lbl}_{sent_lbl}",
                        "base_id": "q00",
                        "is_distracted": True,
                        "number_label": num_lbl,
                        "sentence_label": sent_lbl,
                        "role_label": "overlapped",
                        "distractor_number": dnum,
                        "ground_truth": "50",
                        "predicted_raw": str(int(pred)),
                        "predicted_value": pred,
                        "parse_source": "hash_marker",
                        "has_hash_marker": True,
                        "parse_failed": False,
                        "is_correct": ok,
                        "output_tokens": 30,
                    }
                )

            with (tmp / "raw_baseline.jsonl").open("w") as f:
                for r in base_recs:
                    f.write(json.dumps(r) + "\n")
            with (tmp / "raw_distracted.jsonl").open("w") as f:
                for r in dist_recs:
                    f.write(json.dumps(r) + "\n")

            config = {
                "seed": 42,
                "model": {"name": "test-model", "dtype": "float32", "max_new_tokens": 256},
                "evaluation": {"n_bootstrap": 100, "ci_level": 0.95},
                "paths": {
                    "raw_baseline_jsonl": str(tmp / "raw_baseline.jsonl"),
                    "raw_distracted_jsonl": str(tmp / "raw_distracted.jsonl"),
                    "raw_mitigated_jsonl": str(tmp / "raw_mitigated.jsonl"),
                    "metrics_json": str(tmp / "metrics.json"),
                    "by_type_csv": str(tmp / "by_type.csv"),
                    "errors_csv": str(tmp / "errors.csv"),
                },
            }

            metrics = evaluate_all(config)
            self.assertAlmostEqual(metrics["conditions"]["baseline"]["accuracy"], 1.0)
            self.assertAlmostEqual(metrics["conditions"]["distracted"]["accuracy"], 0.25)
            self.assertEqual(metrics["paired"]["distracted_vs_baseline"]["right_to_wrong"], 3)
            self.assertEqual(metrics["errors"]["distracted_new_errors"]["n_wrong"], 3)
            self.assertEqual(metrics["errors"]["distracted_new_errors"]["n_uses_distractor"], 2)

            by_type = pd.read_csv(tmp / "by_type.csv")
            self.assertEqual(len(by_type), 8)
            errors_df = pd.read_csv(tmp / "errors.csv")
            self.assertEqual(len(errors_df), 3)


if __name__ == "__main__":
    unittest.main()
