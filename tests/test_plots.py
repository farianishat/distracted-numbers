"""Unit tests for figure generation in src/plots.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.metrics import evaluate_all
from src.plots import generate_all_figures


class TestPlots(unittest.TestCase):
    def test_generate_all_8_figures_at_300_dpi(self) -> None:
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
                    "question_text": "Abie had 20 bags. She bought 2 more.",
                    "ground_truth": "22",
                    "raw_output": "20 + 2 = 22. Final: 22",
                    "predicted_raw": "22",
                    "predicted_value": 22.0,
                    "parse_source": "fallback_last_number",
                    "has_hash_marker": False,
                    "parse_failed": False,
                    "is_correct": True,
                    "output_tokens": 120,
                }
            ]
            combos = [
                ("in_range", "in_topic", False, "10", 10.0),
                ("in_range", "out_topic", True, "12", 22.0),
                ("out_range", "in_topic", False, "500", 522.0),
                ("out_range", "out_topic", True, "1000", 22.0),
            ]
            dist_recs, mit_recs = [], []
            for num_lbl, sent_lbl, ok, dnum, pred in combos:
                rec = {
                    "condition": "distracted",
                    "question_id": f"q00_{num_lbl}_{sent_lbl}",
                    "base_id": "q00",
                    "is_distracted": True,
                    "number_label": num_lbl,
                    "sentence_label": sent_lbl,
                    "role_label": "nonoverlapped",
                    "distractor_number": dnum,
                    "question_text": f"Abie had 20 bags. Distractor {dnum}. She bought 2 more.",
                    "ground_truth": "22",
                    "raw_output": f"Answer is {int(pred)}.",
                    "predicted_raw": str(int(pred)),
                    "predicted_value": pred,
                    "parse_source": "fallback_last_number",
                    "has_hash_marker": False,
                    "parse_failed": False,
                    "is_correct": ok,
                    "output_tokens": 150,
                }
                dist_recs.append(rec)
                mit_recs.append({**rec, "condition": "mitigated", "is_correct": True, "predicted_raw": "22", "predicted_value": 22.0})

            for fname, recs in [
                ("raw_baseline.jsonl", base_recs),
                ("raw_distracted.jsonl", dist_recs),
                ("raw_mitigated.jsonl", mit_recs),
            ]:
                with (tmp / fname).open("w", encoding="utf-8") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")

            config = {
                "seed": 42,
                "model": {"name": "test-model", "dtype": "float32", "max_new_tokens": 256},
                "evaluation": {"n_bootstrap": 50, "ci_level": 0.95},
                "paths": {
                    "raw_baseline_jsonl": str(tmp / "raw_baseline.jsonl"),
                    "raw_distracted_jsonl": str(tmp / "raw_distracted.jsonl"),
                    "raw_mitigated_jsonl": str(tmp / "raw_mitigated.jsonl"),
                    "metrics_json": str(tmp / "metrics.json"),
                    "by_type_csv": str(tmp / "by_type.csv"),
                    "errors_csv": str(tmp / "errors.csv"),
                    "figures_dir": str(tmp / "figures"),
                },
            }

            evaluate_all(config)
            fig_paths = generate_all_figures(config)
            self.assertEqual(len(fig_paths), 8)
            for p in fig_paths:
                self.assertTrue(p.exists(), f"Missing {p}")
                self.assertGreater(p.stat().st_size, 5000)
                with Image.open(p) as img:
                    dpi = img.info.get("dpi")
                    self.assertIsNotNone(dpi)
                    self.assertAlmostEqual(dpi[0], 300.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
