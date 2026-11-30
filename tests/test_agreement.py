"""Unit tests for Part B rewording verification, majority vote, AUROC, and figures."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.agreement import (
    compute_auroc_with_ci,
    compute_majority_vote,
    evaluate_part_b,
    generate_part_b_figures,
    make_two_rewordings,
    verify_numbers_preserved,
)
from src.config import PROJECT_ROOT
from src.data import load_sample


class TestAgreement(unittest.TestCase):
    def test_rewordings_preserve_numbers_across_all_sample_rows(self) -> None:
        sample_path = PROJECT_ROOT / "data" / "sample.csv"
        if not sample_path.exists():
            self.skipTest("data/sample.csv missing")
        df = load_sample(sample_path)
        for row in df.itertuples(index=False):
            r1, r2 = make_two_rewordings(row.question_text)
            self.assertNotEqual(r1, row.question_text)
            self.assertNotEqual(r2, row.question_text)
            self.assertTrue(verify_numbers_preserved(row.question_text, r1))
            self.assertTrue(verify_numbers_preserved(row.question_text, r2))

    def test_verify_numbers_catches_changed_number(self) -> None:
        orig = "Abie had 20 bags of chips and bought 6 more."
        bad = "Abie had 21 bags of chips and bought 6 more."
        self.assertFalse(verify_numbers_preserved(orig, bad))

    def test_compute_majority_vote(self) -> None:
        val, agree, tie = compute_majority_vote([10.0, 10.0, 10.0])
        self.assertEqual(val, 10.0)
        self.assertAlmostEqual(agree, 1.0)
        self.assertFalse(tie)

        val, agree, tie = compute_majority_vote([5.0, 10.0, 10.0])
        self.assertEqual(val, 10.0)
        self.assertAlmostEqual(agree, 2.0 / 3.0)
        self.assertFalse(tie)

        val, agree, tie = compute_majority_vote([5.0, 10.0, 15.0])
        self.assertEqual(val, 5.0)
        self.assertAlmostEqual(agree, 1.0 / 3.0)
        self.assertTrue(tie)

        val, agree, tie = compute_majority_vote([None, None, None])
        self.assertIsNone(val)
        self.assertAlmostEqual(agree, 0.0)
        self.assertTrue(tie)

    def test_evaluate_part_b_and_figures_synthetic(self) -> None:
        orig_recs = [
            {
                "condition": "baseline",
                "question_id": "q00_orig",
                "base_id": "q00",
                "is_distracted": False,
                "number_label": "original",
                "sentence_label": "original",
                "ground_truth": "10",
                "predicted_value": 10.0,
                "is_correct": True,
            },
            {
                "condition": "distracted",
                "question_id": "q00_in_range_in_topic",
                "base_id": "q00",
                "is_distracted": True,
                "number_label": "in_range",
                "sentence_label": "in_topic",
                "ground_truth": "10",
                "predicted_value": 20.0,
                "is_correct": False,
            },
            {
                "condition": "distracted",
                "question_id": "q00_in_range_out_topic",
                "base_id": "q00",
                "is_distracted": True,
                "number_label": "in_range",
                "sentence_label": "out_topic",
                "ground_truth": "10",
                "predicted_value": 10.0,
                "is_correct": True,
            },
            {
                "condition": "baseline",
                "question_id": "q01_orig",
                "base_id": "q01",
                "is_distracted": False,
                "number_label": "original",
                "sentence_label": "original",
                "ground_truth": "5",
                "predicted_value": 9.0,
                "is_correct": False,
            },
        ]
        rew1_recs = [
            {**orig_recs[0], "predicted_value": 10.0, "is_correct": True},
            {**orig_recs[1], "predicted_value": 10.0, "is_correct": True},
            {**orig_recs[2], "predicted_value": 10.0, "is_correct": True},
            {**orig_recs[3], "predicted_value": 9.0, "is_correct": False},
        ]
        rew2_recs = [
            {**orig_recs[0], "predicted_value": 10.0, "is_correct": True},
            {**orig_recs[1], "predicted_value": 10.0, "is_correct": True},
            {**orig_recs[2], "predicted_value": 10.0, "is_correct": True},
            {**orig_recs[3], "predicted_value": 5.0, "is_correct": True},
        ]
        conf_by_qid = {
            "q00_orig": {"mean_answer_logprob": -0.05, "confidence": 0.95, "n_answer_tokens": 2},
            "q00_in_range_in_topic": {"mean_answer_logprob": -0.9, "confidence": 0.40, "n_answer_tokens": 2},
            "q00_in_range_out_topic": {"mean_answer_logprob": -0.1, "confidence": 0.90, "n_answer_tokens": 2},
            "q01_orig": {"mean_answer_logprob": -0.7, "confidence": 0.50, "n_answer_tokens": 1},
        }
        import src.agreement as ag

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_resolve = ag.resolve_path
            ag.resolve_path = lambda p: tmp / Path(p).name
            try:
                cfg = {
                    "seed": 42,
                    "model": {"name": "test-model"},
                    "evaluation": {"n_bootstrap": 50, "ci_level": 0.95},
                }
                b_metrics, df = evaluate_part_b(cfg, orig_recs, rew1_recs, rew2_recs, conf_by_qid)
                self.assertAlmostEqual(b_metrics["overall"]["single_accuracy"], 0.5)
                self.assertAlmostEqual(b_metrics["overall"]["majority_accuracy"], 0.75)
                self.assertGreater(b_metrics["overall"]["auroc_confidence"]["auroc"], 0.9)

                figs = generate_part_b_figures(b_metrics, df, tmp / "figures")
                self.assertEqual(len(figs), 3)
                for fp in figs:
                    self.assertTrue(fp.exists())
                    with Image.open(fp) as im:
                        self.assertAlmostEqual(im.info["dpi"][0], 300.0, delta=1.0)
            finally:
                ag.resolve_path = orig_resolve


if __name__ == "__main__":
    unittest.main()
