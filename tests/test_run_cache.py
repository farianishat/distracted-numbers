"""Unit tests for JSONL caching and stop/resume behavior in src/run.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.run import load_cache, run_condition


class DummyRunner:
    """Deterministic fake runner to test caching and resume logic without loading weights."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def generate(
        self,
        question: str,
        instruction: str,
        system_message: str,
        extra_instruction: str | None = None,
    ) -> dict:
        self.calls.append((question, extra_instruction))
        return {
            "prompt_text": question,
            "raw_output": "Step 1.\n#### 42",
            "prompt_tokens": 10,
            "output_tokens": 5,
            "latency_sec": 0.01,
        }

    def generate_batch(
        self,
        questions: list[str],
        instruction: str,
        system_message: str,
        extra_instruction: str | None = None,
    ) -> list[dict]:
        return [
            self.generate(q, instruction, system_message, extra_instruction)
            for q in questions
        ]


class TestRunCache(unittest.TestCase):
    def setUp(self) -> None:
        self.df = pd.DataFrame(
            [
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
                },
                {
                    "question_id": "q01_orig",
                    "base_id": "q01",
                    "is_distracted": False,
                    "question_text": "Orig 1",
                    "original_question": "Orig 1",
                    "new_question": "",
                    "answer": "99",
                    "number_label": "original",
                    "sentence_label": "original",
                    "role_label": "original",
                    "number": "",
                    "n_steps": 2,
                },
                {
                    "question_id": "q00_in_range_in_topic",
                    "base_id": "q00",
                    "is_distracted": True,
                    "question_text": "Dist 0",
                    "original_question": "Orig 0",
                    "new_question": "Dist 0",
                    "answer": "42",
                    "number_label": "in_range",
                    "sentence_label": "in_topic",
                    "role_label": "overlapped",
                    "number": "5",
                    "n_steps": 2,
                },
            ]
        )

    def test_cache_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            config = {
                "model": {"batch_size": 2},
                "prompt": {
                    "system_message": "sys",
                    "instruction": "inst",
                    "mitigation_instruction": "ignore",
                },
                "paths": {
                    "cache_jsonl": str(tmp / "cache.jsonl"),
                    "raw_baseline_jsonl": str(tmp / "raw_baseline.jsonl"),
                    "raw_distracted_jsonl": str(tmp / "raw_distracted.jsonl"),
                    "raw_mitigated_jsonl": str(tmp / "raw_mitigated.jsonl"),
                },
            }

            runner = DummyRunner()
            recs1, _ = run_condition("baseline", config, self.df, runner=runner, limit=1)
            self.assertEqual(len(recs1), 1)
            self.assertEqual(len(runner.calls), 1)
            self.assertTrue(recs1[0]["is_correct"])

            # Resume full baseline: q00_orig comes from cache, only q01_orig calls runner.
            recs2, _ = run_condition("baseline", config, self.df, runner=runner)
            self.assertEqual(len(recs2), 2)
            self.assertEqual(len(runner.calls), 2)
            self.assertFalse(recs2[1]["is_correct"])

            # Run distracted + mitigated separately; verify condition keys don't collide.
            dist_recs, _ = run_condition("distracted", config, self.df, runner=runner)
            mit_recs, _ = run_condition("mitigated", config, self.df, runner=runner)
            self.assertEqual(len(dist_recs), 1)
            self.assertEqual(len(mit_recs), 1)
            self.assertEqual(len(runner.calls), 4)
            self.assertIsNone(runner.calls[2][1])
            self.assertEqual(runner.calls[3][1], "ignore")

            cache = load_cache(tmp / "cache.jsonl")
            self.assertEqual(len(cache), 4)
            self.assertIn(("baseline", "q00_orig"), cache)
            self.assertIn(("mitigated", "q00_in_range_in_topic"), cache)


if __name__ == "__main__":
    unittest.main()
