"""Experiment runner with JSONL caching and stop/resume support."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.config import load_config, resolve_path, set_seed
from src.data import load_sample, prepare_dataset
from src.model import LocalLLMRunner
from src.parse import answers_match, parse_answer

VALID_CONDITIONS = ("baseline", "distracted", "mitigated")


def load_cache(cache_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load cached records keyed by (condition, question_id)."""
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    if not cache_path.exists():
        return cache

    with cache_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupted JSONL line {line_no} in {cache_path}") from exc
            key = (str(rec["condition"]), str(rec["question_id"]))
            cache[key] = rec
    return cache


def append_cache_record(cache_path: Path, record: dict[str, Any]) -> None:
    """Append one JSON record to the cache file and flush immediately to disk."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write a list of records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def select_rows_for_condition(df: pd.DataFrame, condition: str) -> pd.DataFrame:
    """Return the subset of sample rows belonging to an experimental condition."""
    if condition == "baseline":
        return df[~df["is_distracted"]].copy()
    if condition in ("distracted", "mitigated"):
        return df[df["is_distracted"]].copy()
    raise ValueError(f"Unknown condition '{condition}'. Expected one of {VALID_CONDITIONS}")


def _build_record(condition: str, row: Any, gen: dict[str, Any]) -> dict[str, Any]:
    parsed = parse_answer(gen["raw_output"])
    is_correct = answers_match(parsed["predicted_value"], row.answer)
    return {
        "condition": condition,
        "question_id": row.question_id,
        "base_id": row.base_id,
        "is_distracted": bool(row.is_distracted),
        "number_label": row.number_label,
        "sentence_label": row.sentence_label,
        "role_label": row.role_label,
        "distractor_number": row.number,
        "question_text": row.question_text,
        "ground_truth": row.answer,
        "raw_output": gen["raw_output"],
        "prompt_tokens": gen["prompt_tokens"],
        "output_tokens": gen["output_tokens"],
        "latency_sec": gen["latency_sec"],
        "predicted_raw": parsed["predicted_raw"],
        "predicted_value": parsed["predicted_value"],
        "parse_source": parsed["parse_source"],
        "has_hash_marker": parsed["has_hash_marker"],
        "parse_failed": parsed["parse_failed"],
        "is_correct": bool(is_correct),
    }


def run_condition(
    condition: str,
    config: dict[str, Any],
    df: pd.DataFrame,
    runner: LocalLLMRunner | None = None,
    limit: int | None = None,
    output_override: Path | None = None,
) -> tuple[list[dict[str, Any]], LocalLLMRunner | None]:
    """Run (or load from cache) all questions for one condition and write its raw JSONL."""
    cache_path = resolve_path(config["paths"]["cache_jsonl"])
    cache = load_cache(cache_path)

    subset = select_rows_for_condition(df, condition)
    if limit is not None:
        subset = subset.iloc[:limit].copy()

    rows = list(subset.itertuples(index=False))
    uncached_rows = [r for r in rows if (condition, r.question_id) not in cache]
    cache_hits = len(rows) - len(uncached_rows)

    prompt_cfg = config["prompt"]
    instruction = prompt_cfg["instruction"]
    system_message = prompt_cfg["system_message"]
    extra_instruction = (
        prompt_cfg["mitigation_instruction"] if condition == "mitigated" else None
    )
    batch_size = max(1, int(config.get("model", {}).get("batch_size", 1)))

    if uncached_rows:
        if runner is None:
            runner = LocalLLMRunner(config)

        # Sort uncached rows by question length so batched prompts incur minimal padding.
        sorted_uncached = sorted(uncached_rows, key=lambda r: len(r.question_text))
        pbar = tqdm(total=len(sorted_uncached), desc=f"run:{condition}")
        for start in range(0, len(sorted_uncached), batch_size):
            batch_rows = sorted_uncached[start : start + batch_size]
            questions = [r.question_text for r in batch_rows]
            if hasattr(runner, "generate_batch"):
                generations = runner.generate_batch(
                    questions=questions,
                    instruction=instruction,
                    system_message=system_message,
                    extra_instruction=extra_instruction,
                )
            else:
                generations = [
                    runner.generate(
                        question=q,
                        instruction=instruction,
                        system_message=system_message,
                        extra_instruction=extra_instruction,
                    )
                    for q in questions
                ]

            for row, gen in zip(batch_rows, generations):
                rec = _build_record(condition, row, gen)
                append_cache_record(cache_path, rec)
                cache[(condition, row.question_id)] = rec
            pbar.update(len(batch_rows))
        pbar.close()

    records = [dict(cache[(condition, row.question_id)]) for row in rows]
    raw_output_path = output_override or resolve_path(config["paths"][f"raw_{condition}_jsonl"])
    write_jsonl(raw_output_path, records)

    n_total = len(records)
    n_correct = sum(1 for r in records if r["is_correct"])
    n_parse_failed = sum(1 for r in records if r["parse_failed"])
    n_fallback = sum(1 for r in records if r["parse_source"] == "fallback_last_number")
    acc = (n_correct / n_total) if n_total else 0.0
    print(
        f"[{condition}] total={n_total} cached={cache_hits} "
        f"correct={n_correct}/{n_total} ({acc:.1%}) "
        f"fallback={n_fallback} parse_failed={n_parse_failed} -> {raw_output_path}"
    )
    return records, runner


def main() -> None:
    """CLI entry point to run cached LLM inference across experimental conditions."""
    parser = argparse.ArgumentParser(description="Run cached LLM experiments.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML.")
    parser.add_argument(
        "--condition",
        choices=[*VALID_CONDITIONS, "all"],
        default="baseline",
        help="Which experimental condition to run.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of rows to run (e.g., 20 for parser check).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional override path for raw JSONL output.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config["seed"]))

    sample_path = resolve_path(config["paths"]["sample_csv"])
    if sample_path.exists():
        df = load_sample(sample_path)
    else:
        df = prepare_dataset(config)

    conditions = list(VALID_CONDITIONS) if args.condition == "all" else [args.condition]
    runner: LocalLLMRunner | None = None
    output_override = Path(args.output) if args.output else None

    for cond in conditions:
        _, runner = run_condition(
            condition=cond,
            config=config,
            df=df,
            runner=runner,
            limit=args.limit,
            output_override=output_override if len(conditions) == 1 else None,
        )


if __name__ == "__main__":
    main()
