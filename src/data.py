"""Dataset download, stratified sampling, and loading for GSM-IC 2-step problems."""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path, set_seed

SAMPLE_COLUMNS = [
    "question_id",
    "base_id",
    "is_distracted",
    "question_text",
    "original_question",
    "new_question",
    "answer",
    "number_label",
    "sentence_label",
    "role_label",
    "number",
    "n_steps",
]


def ensure_gsm_ic(raw_path: Path, url: str) -> list[dict[str, Any]]:
    """Load GSM-IC_2step.json from disk, downloading it if not present."""
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        urllib.request.urlretrieve(url, raw_path)
    with raw_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sample_gsm_ic(
    raw_records: list[dict[str, Any]],
    seed: int,
    n_base: int = 60,
    number_labels: tuple[str, ...] = ("in_range", "out_range"),
    sentence_labels: tuple[str, ...] = ("in_topic", "out_topic"),
) -> pd.DataFrame:
    """Sample all unique base problems plus one stratified variant per distractor cell."""
    rng = np.random.default_rng(seed)

    grouped: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    answers_by_orig: dict[str, set[str]] = defaultdict(set)

    for rec in raw_records:
        orig_q = rec["original_question"]
        answers_by_orig[orig_q].add(str(rec["answer"]))
        key = (rec["number_label"], rec["sentence_label"])
        grouped[orig_q][key].append(rec)

    unique_originals = sorted(grouped.keys())
    if len(unique_originals) != n_base:
        raise ValueError(f"Expected {n_base} unique original questions, found {len(unique_originals)}")

    rows: list[dict[str, Any]] = []
    combos = list(product(number_labels, sentence_labels))

    for idx, orig_q in enumerate(unique_originals):
        base_id = f"q{idx:02d}"
        if len(answers_by_orig[orig_q]) != 1:
            raise ValueError(f"Multiple ground-truth answers for base question {base_id}")
        answer_str = next(iter(answers_by_orig[orig_q]))

        first_rec = next(iter(grouped[orig_q].values()))[0]
        rows.append(
            {
                "question_id": f"{base_id}_orig",
                "base_id": base_id,
                "is_distracted": False,
                "question_text": orig_q,
                "original_question": orig_q,
                "new_question": "",
                "answer": answer_str,
                "number_label": "original",
                "sentence_label": "original",
                "role_label": "original",
                "number": "",
                "n_steps": int(first_rec["n_steps"]),
            }
        )

        for num_label, sent_label in combos:
            candidates = grouped[orig_q].get((num_label, sent_label), [])
            if not candidates:
                raise ValueError(
                    f"Missing ({num_label}, {sent_label}) variant for base question {base_id}"
                )
            sorted_candidates = sorted(
                candidates,
                key=lambda r: (
                    str(r["new_question"]),
                    str(r["role_label"]),
                    str(r["number"]),
                ),
            )
            chosen_idx = int(rng.integers(0, len(sorted_candidates)))
            chosen = sorted_candidates[chosen_idx]
            rows.append(
                {
                    "question_id": f"{base_id}_{num_label}_{sent_label}",
                    "base_id": base_id,
                    "is_distracted": True,
                    "question_text": chosen["new_question"],
                    "original_question": chosen["original_question"],
                    "new_question": chosen["new_question"],
                    "answer": str(chosen["answer"]),
                    "number_label": num_label,
                    "sentence_label": sent_label,
                    "role_label": str(chosen["role_label"]),
                    "number": str(chosen["number"]),
                    "n_steps": int(chosen["n_steps"]),
                }
            )

    return pd.DataFrame(rows, columns=SAMPLE_COLUMNS)


def save_sample(df: pd.DataFrame, output_path: Path) -> None:
    """Write sampled dataset CSV cleanly."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def load_sample(sample_path: Path) -> pd.DataFrame:
    """Load sampled dataset CSV preserving string fields and empty strings."""
    df = pd.read_csv(
        sample_path,
        dtype={
            "question_id": str,
            "base_id": str,
            "question_text": str,
            "original_question": str,
            "new_question": str,
            "answer": str,
            "number_label": str,
            "sentence_label": str,
            "role_label": str,
            "number": str,
        },
        keep_default_na=False,
    )
    df["is_distracted"] = df["is_distracted"].astype(bool)
    df["n_steps"] = df["n_steps"].astype(int)
    return df


def prepare_dataset(config: dict[str, Any]) -> pd.DataFrame:
    """Ensure raw data exists, build stratified sample, save it, and return DataFrame."""
    set_seed(int(config["seed"]))
    raw_path = resolve_path(config["paths"]["raw_data"])
    sample_path = resolve_path(config["paths"]["sample_csv"])
    raw_records = ensure_gsm_ic(raw_path, config["data"]["gsm_ic_url"])
    df = sample_gsm_ic(
        raw_records=raw_records,
        seed=int(config["seed"]),
        n_base=int(config["data"]["n_base_questions"]),
        number_labels=tuple(config["data"]["number_labels"]),
        sentence_labels=tuple(config["data"]["sentence_labels"]),
    )
    save_sample(df, sample_path)
    return df


def main() -> None:
    """CLI entry point to download GSM-IC and write the stratified sample CSV."""
    parser = argparse.ArgumentParser(description="Prepare stratified GSM-IC sample.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    args = parser.parse_args()

    config = load_config(args.config)
    df = prepare_dataset(config)
    sample_path = resolve_path(config["paths"]["sample_csv"])
    n_orig = int((~df["is_distracted"]).sum())
    n_dist = int(df["is_distracted"].sum())
    print(f"Saved {len(df)} rows ({n_orig} original, {n_dist} distracted) to {sample_path}")


if __name__ == "__main__":
    main()
