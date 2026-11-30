"""Final end-to-end verification tests for Phase 3 outputs, figures, notebook, and README."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import nbformat
import pandas as pd
import yaml
from PIL import Image

from src.config import PROJECT_ROOT
from src.data import load_sample
from src.parse import answers_match, parse_answer
from src.run import load_cache

EXPECTED_FIGURES = [
    "01_accuracy_original_vs_distracted.png",
    "02_drop_by_distractor_type.png",
    "03_error_direction.png",
    "04_paired_flip_chart.png",
    "05_mitigation_test.png",
    "06_predicted_vs_true.png",
    "07_answer_length.png",
    "08_example_card.png",
]


class TestPhase3Outputs(unittest.TestCase):
    def test_all_three_conditions_metrics_and_cache(self) -> None:
        mit_path = PROJECT_ROOT / "results" / "raw_mitigated.jsonl"
        if not mit_path.exists():
            self.skipTest("Phase 3 mitigated outputs not generated yet")

        df = load_sample(PROJECT_ROOT / "data" / "sample.csv")
        cache = load_cache(PROJECT_ROOT / "results" / "cache.jsonl")
        self.assertGreaterEqual(len(cache), 540)

        for cond, expected_len in [("baseline", 60), ("distracted", 240), ("mitigated", 240)]:
            raw_path = PROJECT_ROOT / "results" / f"raw_{cond}.jsonl"
            self.assertTrue(raw_path.exists(), f"Missing {raw_path}")
            with raw_path.open("r", encoding="utf-8") as f:
                recs = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(recs), expected_len)

            sub_df = df[~df["is_distracted"]] if cond == "baseline" else df[df["is_distracted"]]
            expected_ans = dict(zip(sub_df["question_id"], sub_df["answer"]))
            for r in recs:
                qid = r["question_id"]
                self.assertIn((cond, qid), cache)
                reparsed = parse_answer(r["raw_output"])
                self.assertEqual(r["predicted_value"], reparsed["predicted_value"])
                self.assertEqual(
                    r["is_correct"],
                    answers_match(reparsed["predicted_value"], expected_ans[qid]),
                )

        with (PROJECT_ROOT / "results" / "metrics.json").open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        for cond in ("baseline", "distracted", "mitigated"):
            self.assertIn(cond, metrics["conditions"])
        for comp in ("distracted_vs_baseline", "mitigated_vs_baseline", "mitigated_vs_distracted"):
            p = metrics["paired"][comp]
            self.assertEqual(
                p["stayed_right"] + p["right_to_wrong"] + p["wrong_to_right"] + p["stayed_wrong"],
                240,
            )

        by_type = pd.read_csv(PROJECT_ROOT / "results" / "by_type.csv")
        self.assertEqual(len(by_type), 16)

        errors_df = pd.read_csv(PROJECT_ROOT / "results" / "errors.csv", keep_default_na=False)
        expected_wrong = (
            metrics["errors"]["baseline_wrong"]["n_wrong"]
            + metrics["errors"]["distracted_wrong"]["n_wrong"]
            + metrics["errors"]["mitigated_wrong"]["n_wrong"]
        )
        self.assertEqual(len(errors_df), expected_wrong)

    def test_all_8_figures_exist_at_300_dpi(self) -> None:
        fig_dir = PROJECT_ROOT / "figures"
        if not fig_dir.exists():
            self.skipTest("figures/ directory not generated yet")
        for fname in EXPECTED_FIGURES:
            fpath = fig_dir / fname
            self.assertTrue(fpath.exists(), f"Missing figure {fpath}")
            with Image.open(fpath) as img:
                dpi = img.info.get("dpi")
                self.assertIsNotNone(dpi, f"Missing DPI metadata on {fname}")
                self.assertAlmostEqual(dpi[0], 300.0, delta=1.0)

    def test_notebook_executed_cleanly(self) -> None:
        nb_path = PROJECT_ROOT / "notebooks" / "analysis.ipynb"
        if not nb_path.exists():
            self.skipTest("notebooks/analysis.ipynb not created yet")
        nb = nbformat.read(nb_path, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        self.assertGreater(len(code_cells), 0)
        for idx, cell in enumerate(code_cells):
            self.assertTrue(cell.outputs, f"Code cell {idx} has no saved outputs")
            for out in cell.outputs:
                self.assertNotEqual(out.get("output_type"), "error", f"Error in cell {idx}")

    def test_readme_rules(self) -> None:
        readme_path = PROJECT_ROOT / "README.md"
        if not readme_path.exists():
            self.skipTest("README.md not written yet")
        text = readme_path.read_text(encoding="utf-8")

        self.assertNotRegex(text, r"\[cite:\s*\d+\]")
        self.assertNotRegex(text, r"\b(day|days|week|weeks|hour|hours|minute|minutes|timeline|time spent)\b")
        self.assertIn("## Limitations", text)

        yaml_match = re.search(r"```yaml\n(.*?)\n```", text, flags=re.DOTALL)
        self.assertIsNotNone(yaml_match, "README missing config.yaml block")
        readme_cfg = yaml.safe_load(yaml_match.group(1))
        with (PROJECT_ROOT / "config.yaml").open("r", encoding="utf-8") as f:
            actual_cfg = yaml.safe_load(f)
        self.assertEqual(readme_cfg, actual_cfg)

        for fname in EXPECTED_FIGURES:
            self.assertTrue((PROJECT_ROOT / "figures" / fname).exists())


if __name__ == "__main__":
    unittest.main()
