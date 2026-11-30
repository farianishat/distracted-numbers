"""Unit and verification tests for Part C split conformal flagger and attacks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.conformal import (
    _build_strata,
    compute_nonconformity_scores,
    conformal_threshold,
    evaluate_test_set,
    generate_part_c_figures,
    run_conformal_experiment,
    targeted_flip_labels,
)
from src.config import PROJECT_ROOT


class TestConformal(unittest.TestCase):
    def test_nonconformity_fallback_to_agreement(self) -> None:
        df = pd.DataFrame(
            [
                {"confidence": 0.9, "agreement": 1.0},
                {"confidence": np.nan, "agreement": 2.0 / 3.0},
                {"confidence": None, "agreement": 1.0 / 3.0},
            ]
        )
        scores = compute_nonconformity_scores(df)
        self.assertAlmostEqual(scores[0], 0.1)
        self.assertAlmostEqual(scores[1], 1.0 / 3.0)
        self.assertAlmostEqual(scores[2], 2.0 / 3.0)

    def test_conformal_threshold_and_targeted_attack(self) -> None:
        scores = np.array([0.01, 0.02, 0.05, 0.08, 0.10, 0.40, 0.60, 0.80, 0.90, 0.95])
        correct = np.array([True, True, True, True, True, True, False, False, False, False])
        thr = conformal_threshold(scores, correct, alpha=0.2)
        self.assertGreaterEqual((scores[correct] <= thr).mean(), 0.8)

        attacked = targeted_flip_labels(scores, correct, alpha=0.2, n_flips=2)
        self.assertEqual(int(np.sum(attacked != correct)), 2)
        thr_attacked = conformal_threshold(scores, attacked, alpha=0.2)
        self.assertGreater(thr_attacked, thr)

        ev = evaluate_test_set(scores, correct, thr)
        self.assertGreater(ev["wrong_caught"], ev["correct_wrongly_flagged"])

    def test_synthetic_conformal_pipeline_and_figures(self) -> None:
        rng = np.random.default_rng(7)
        rows = []
        for i in range(60):
            corr = i < 40
            conf = float(rng.uniform(0.85, 0.99)) if corr else float(rng.uniform(0.3, 0.88))
            rows.append(
                {
                    "question_id": f"q{i}_orig",
                    "is_distracted": i >= 15,
                    "single_correct": corr,
                    "confidence": conf,
                    "agreement": 1.0 if corr else 0.33,
                }
            )
        df = pd.DataFrame(rows)
        c_df = run_conformal_experiment(df, base_seed=42, n_seeds=5)
        self.assertEqual(len(c_df), 14)

        with tempfile.TemporaryDirectory() as tmpdir:
            figs = generate_part_c_figures(c_df, Path(tmpdir))
            self.assertEqual(len(figs), 2)
            for fp in figs:
                with Image.open(fp) as im:
                    self.assertAlmostEqual(im.info["dpi"][0], 300.0, delta=1.0)

    def test_five_condition_stratification(self) -> None:
        per_q_path = PROJECT_ROOT / "results" / "b_per_question.csv"
        if not per_q_path.exists():
            self.skipTest("results/b_per_question.csv not generated yet")
        from sklearn.model_selection import StratifiedShuffleSplit

        df = pd.read_csv(per_q_path, keep_default_na=False)
        strata = _build_strata(df)
        self.assertEqual(len(np.unique(strata)), 5)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
        cal_idx, test_idx = next(splitter.split(df, strata))
        _, cal_counts = np.unique(strata[cal_idx], return_counts=True)
        _, test_counts = np.unique(strata[test_idx], return_counts=True)
        self.assertTrue(np.array_equal(cal_counts, np.array([30, 30, 30, 30, 30])))
        self.assertTrue(np.array_equal(test_counts, np.array([30, 30, 30, 30, 30])))

    def test_real_c_metrics_and_figures_if_present(self) -> None:
        c_path = PROJECT_ROOT / "results" / "c_metrics.csv"
        if not c_path.exists():
            self.skipTest("results/c_metrics.csv not generated yet")

        c_df = pd.read_csv(c_path)
        self.assertEqual(len(c_df), 14)
        self.assertTrue((c_df["n_seeds"] == 20).all())
        for rate_col in ("threshold", "flag_rate", "wrong_caught", "correct_wrongly_flagged"):
            self.assertTrue((c_df[f"{rate_col}_ci_low"] >= 0.0).all())
            self.assertTrue((c_df[f"{rate_col}_ci_high"] <= 1.0).all())
        for alpha in (0.1, 0.2):
            clean = c_df[(c_df["alpha"] == alpha) & (c_df["attack_type"] == "clean")].iloc[0]
            self.assertAlmostEqual(clean["threshold_shift_mean"], 0.0)
            targ20 = c_df[
                (c_df["alpha"] == alpha)
                & (c_df["attack_type"] == "targeted")
                & (c_df["corruption_rate"] == 0.20)
            ].iloc[0]
            rand20 = c_df[
                (c_df["alpha"] == alpha)
                & (c_df["attack_type"] == "random")
                & (c_df["corruption_rate"] == 0.20)
            ].iloc[0]
            self.assertGreater(
                abs(targ20["threshold_shift_mean"]), abs(rand20["threshold_shift_mean"])
            )

        for fname in (
            "12_c_wrong_caught_vs_corruption.png",
            "13_c_threshold_shift_vs_corruption.png",
        ):
            fp = PROJECT_ROOT / "figures" / fname
            self.assertTrue(fp.exists())
            with Image.open(fp) as im:
                self.assertAlmostEqual(im.info["dpi"][0], 300.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
