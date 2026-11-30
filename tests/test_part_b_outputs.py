"""Verification tests for Part B outputs, AUROCs, cache consistency, and figures."""

from __future__ import annotations

import json
import unittest

import pandas as pd
from PIL import Image

from src.agreement import load_rewordings, verify_numbers_preserved
from src.config import PROJECT_ROOT
from src.run import load_cache

PART_B_FIGURES = [
    "09_b_roc_curves.png",
    "10_b_accuracy_single_vs_majority.png",
    "11_b_agreement_histogram.png",
]


class TestPartBOutputs(unittest.TestCase):
    def test_rewordings_and_part_b_results(self) -> None:
        b_metrics_path = PROJECT_ROOT / "results" / "b_metrics.json"
        if not b_metrics_path.exists():
            self.skipTest("Part B results not generated yet")

        rew_df = load_rewordings(PROJECT_ROOT / "data" / "rewordings.csv")
        self.assertEqual(len(rew_df), 600)
        self.assertEqual(rew_df["question_id"].nunique(), 300)
        self.assertTrue(rew_df["numbers_preserved"].all())
        for row in rew_df.itertuples(index=False):
            self.assertTrue(
                verify_numbers_preserved(row.original_question_text, row.reworded_text)
            )

        cache = load_cache(PROJECT_ROOT / "results" / "cache.jsonl")
        conf_cache = load_cache(PROJECT_ROOT / "results" / "b_confidence_cache.jsonl")
        self.assertGreaterEqual(len(cache), 1140)
        self.assertEqual(len(conf_cache), 300)

        per_q = pd.read_csv(PROJECT_ROOT / "results" / "b_per_question.csv", keep_default_na=False)
        self.assertEqual(len(per_q), 300)
        self.assertEqual(int((~per_q["is_distracted"]).sum()), 60)
        self.assertEqual(int(per_q["is_distracted"].sum()), 240)
        self.assertTrue((per_q["confidence"] >= 0.0).all() and (per_q["confidence"] <= 1.0).all())
        self.assertTrue((per_q["agreement"] >= 0.0).all() and (per_q["agreement"] <= 1.0).all())

        with b_metrics_path.open("r", encoding="utf-8") as f:
            bm = json.load(f)

        self.assertEqual(bm["overall"]["n"], 300)
        self.assertEqual(bm["original"]["n"], 60)
        self.assertEqual(bm["distracted"]["n"], 240)
        self.assertEqual(
            bm["original"]["single_correct"] + bm["distracted"]["single_correct"],
            bm["overall"]["single_correct"],
        )

        for fname in PART_B_FIGURES:
            fpath = PROJECT_ROOT / "figures" / fname
            self.assertTrue(fpath.exists(), f"Missing {fpath}")
            with Image.open(fpath) as im:
                self.assertAlmostEqual(im.info["dpi"][0], 300.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
