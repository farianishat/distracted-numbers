"""Unit and artifact tests for the second-model replication and comparison pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from PIL import Image

from src.compare_models import (
    build_model_comparison,
    build_secondary_config,
    plot_model_comparison_accuracy_and_direction,
    plot_model_comparison_by_type,
    run_secondary_model,
)
from src.config import PROJECT_ROOT
from src.data import load_sample
from src.metrics import evaluate_all
from tests.test_run_cache import DummyRunner


def _synthetic_sample_df() -> pd.DataFrame:
    """Create a minimal 1-base-question (5-row) DataFrame matching GSM-IC schema."""
    rows = [
        {
            "question_id": "q00_orig",
            "base_id": "q00",
            "is_distracted": False,
            "question_text": "Orig 0",
            "original_question": "Orig 0",
            "new_question": "",
            "answer": "42",
            "number_label": "original",
            "sentence_label": "original",
            "role_label": "original",
            "number": "",
            "n_steps": 2,
        }
    ]
    for num_lbl, dnum in [("in_range", "10"), ("out_range", "500")]:
        for sent_lbl in ("in_topic", "out_topic"):
            rows.append(
                {
                    "question_id": f"q00_{num_lbl}_{sent_lbl}",
                    "base_id": "q00",
                    "is_distracted": True,
                    "question_text": f"Dist {num_lbl} {sent_lbl}",
                    "original_question": "Orig 0",
                    "new_question": f"Dist {num_lbl} {sent_lbl}",
                    "answer": "42",
                    "number_label": num_lbl,
                    "sentence_label": sent_lbl,
                    "role_label": "overlapped",
                    "number": dnum,
                    "n_steps": 2,
                }
            )
    return pd.DataFrame(rows)


class TestCompareModels(unittest.TestCase):
    def test_build_secondary_config_isolates_paths(self) -> None:
        base_cfg = {
            "seed": 42,
            "model": {"name": "Qwen/Qwen2.5-0.5B-Instruct", "batch_size": 6},
            "paths": {"sample_csv": "data/sample.csv", "metrics_json": "results/metrics.json"},
        }
        sec_cfg = build_secondary_config(
            base_cfg, model_name="ibm-granite/granite-4.0-350m", slug="granite_4_350m", batch_size=10
        )
        self.assertEqual(sec_cfg["model"]["name"], "ibm-granite/granite-4.0-350m")
        self.assertEqual(sec_cfg["model"]["batch_size"], 10)
        self.assertIn("granite_4_350m", sec_cfg["paths"]["cache_jsonl"])
        self.assertIn("granite_4_350m", sec_cfg["paths"]["metrics_json"])
        self.assertEqual(base_cfg["model"]["name"], "Qwen/Qwen2.5-0.5B-Instruct")

    def test_run_comparison_and_plots_end_to_end_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sample_csv = tmp / "sample.csv"
            _synthetic_sample_df().to_csv(sample_csv, index=False)

            primary_dir = tmp / "primary"
            primary_dir.mkdir()
            base_cfg = {
                "seed": 42,
                "model": {"name": "Qwen/Qwen2.5-0.5B-Instruct", "batch_size": 2, "dtype": "float32", "max_new_tokens": 256},
                "evaluation": {"n_bootstrap": 50, "ci_level": 0.95},
                "prompt": {
                    "system_message": "sys",
                    "instruction": "inst",
                    "mitigation_instruction": "ignore",
                },
                "paths": {
                    "sample_csv": str(sample_csv),
                    "cache_jsonl": str(primary_dir / "cache.jsonl"),
                    "raw_baseline_jsonl": str(primary_dir / "raw_baseline.jsonl"),
                    "raw_distracted_jsonl": str(primary_dir / "raw_distracted.jsonl"),
                    "raw_mitigated_jsonl": str(primary_dir / "raw_mitigated.jsonl"),
                    "metrics_json": str(primary_dir / "metrics.json"),
                    "by_type_csv": str(primary_dir / "by_type.csv"),
                    "errors_csv": str(primary_dir / "errors.csv"),
                },
            }

            # Synthetic primary baseline (1/1) and distracted (2/4, 2 too_low with one exact distractor).
            with (primary_dir / "raw_baseline.jsonl").open("w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "condition": "baseline",
                            "question_id": "q00_orig",
                            "base_id": "q00",
                            "is_distracted": False,
                            "number_label": "original",
                            "sentence_label": "original",
                            "role_label": "original",
                            "distractor_number": "",
                            "ground_truth": "42",
                            "predicted_raw": "42",
                            "predicted_value": 42.0,
                            "parse_source": "hash_marker",
                            "has_hash_marker": True,
                            "parse_failed": False,
                            "is_correct": True,
                            "output_tokens": 10,
                        }
                    )
                    + "\n"
                )
            with (primary_dir / "raw_distracted.jsonl").open("w", encoding="utf-8") as f:
                for qid, slbl, nlbl, ok, dnum, pred in [
                    ("q00_in_range_in_topic", "in_topic", "in_range", False, "10", 10.0),
                    ("q00_in_range_out_topic", "out_topic", "in_range", True, "10", 42.0),
                    ("q00_out_range_in_topic", "in_topic", "out_range", False, "500", 20.0),
                    ("q00_out_range_out_topic", "out_topic", "out_range", True, "500", 42.0),
                ]:
                    f.write(
                        json.dumps(
                            {
                                "condition": "distracted",
                                "question_id": qid,
                                "base_id": "q00",
                                "is_distracted": True,
                                "number_label": nlbl,
                                "sentence_label": slbl,
                                "role_label": "overlapped",
                                "distractor_number": dnum,
                                "ground_truth": "42",
                                "predicted_raw": str(int(pred)),
                                "predicted_value": pred,
                                "parse_source": "hash_marker",
                                "has_hash_marker": True,
                                "parse_failed": False,
                                "is_correct": ok,
                                "output_tokens": 12,
                            }
                        )
                        + "\n"
                    )
            evaluate_all(base_cfg)

            # Run through run_secondary_model directly into tmp results_root.
            dummy = DummyRunner()
            sec_cfg, _ = run_secondary_model(
                base_config=base_cfg,
                model_name="ibm-granite/granite-4.0-350m",
                slug="granite_4_350m",
                batch_size=2,
                conditions=("baseline", "distracted", "mitigated"),
                runner=dummy,
                results_root=tmp,
            )

            comp_json = tmp / "model_comparison.json"
            comp_csv = tmp / "model_comparison.csv"
            comparison = build_model_comparison(
                primary_metrics_path=Path(base_cfg["paths"]["metrics_json"]),
                primary_by_type_path=Path(base_cfg["paths"]["by_type_csv"]),
                secondary_metrics_path=Path(sec_cfg["paths"]["metrics_json"]),
                secondary_by_type_path=Path(sec_cfg["paths"]["by_type_csv"]),
                output_json_path=comp_json,
                output_csv_path=comp_csv,
                primary_raw_distracted_path=Path(base_cfg["paths"]["raw_distracted_jsonl"]),
                secondary_raw_distracted_path=Path(sec_cfg["paths"]["raw_distracted_jsonl"]),
            )
            self.assertEqual(len(comparison["models"]), 2)
            primary_m = comparison["models"][0]
            self.assertEqual(primary_m["label"], "Qwen2.5-0.5B")
            self.assertAlmostEqual(primary_m["errors"]["distracted_wrong"]["share_too_low"], 1.0)
            self.assertAlmostEqual(
                primary_m["errors"]["distracted_wrong"]["share_uses_distractor"], 0.5
            )
            self.assertAlmostEqual(primary_m["dimensions"]["in_topic"], 0.0)
            self.assertAlmostEqual(primary_m["dimensions"]["out_topic"], 1.0)
            self.assertIsNotNone(comparison["concordance_distracted"])
            self.assertEqual(comparison["concordance_distracted"]["n_shared"], 4)
            self.assertEqual(len(pd.read_csv(comp_csv)), 2)

            fig1 = tmp / "14.png"
            fig2 = tmp / "15.png"
            plot_model_comparison_accuracy_and_direction(comparison, fig1, dpi=300)
            plot_model_comparison_by_type(comparison, fig2, dpi=300)
            for fpath in (fig1, fig2):
                self.assertTrue(fpath.exists())
                with Image.open(fpath) as img:
                    self.assertAlmostEqual(img.info["dpi"][0], 300.0, delta=1.0)


class TestCompareModelArtifacts(unittest.TestCase):
    def test_saved_secondary_model_outputs_and_figures(self) -> None:
        sec_metrics_path = PROJECT_ROOT / "results" / "granite_4_350m" / "metrics.json"
        if not sec_metrics_path.exists():
            self.skipTest("Secondary model results not generated yet")

        df = load_sample(PROJECT_ROOT / "data" / "sample.csv")
        expected_ids = {
            "baseline": set(df[~df["is_distracted"]]["question_id"]),
            "distracted": set(df[df["is_distracted"]]["question_id"]),
            "mitigated": set(df[df["is_distracted"]]["question_id"]),
        }
        sec_dir = PROJECT_ROOT / "results" / "granite_4_350m"
        for cond, exp_ids in expected_ids.items():
            raw_path = sec_dir / f"raw_{cond}.jsonl"
            if not raw_path.exists():
                continue
            with raw_path.open("r", encoding="utf-8") as f:
                recs = [json.loads(line) for line in f if line.strip()]
            self.assertEqual({r["question_id"] for r in recs}, exp_ids)

        comp_json = PROJECT_ROOT / "results" / "model_comparison.json"
        comp_csv = PROJECT_ROOT / "results" / "model_comparison.csv"
        self.assertTrue(comp_json.exists())
        self.assertTrue(comp_csv.exists())
        self.assertEqual(len(pd.read_csv(comp_csv)), 2)

        for fname in (
            "14_model_comparison_accuracy_and_direction.png",
            "15_model_comparison_by_type.png",
        ):
            fpath = PROJECT_ROOT / "figures" / fname
            self.assertTrue(fpath.exists(), f"Missing comparison figure {fpath}")
            with Image.open(fpath) as img:
                self.assertAlmostEqual(img.info["dpi"][0], 300.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
