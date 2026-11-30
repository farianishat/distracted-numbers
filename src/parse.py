"""Numeric answer parsing and comparison utilities."""

from __future__ import annotations

import math
import re
from typing import Any

NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
)


def normalize_number_str(num_str: str) -> float | None:
    """Convert a numeric string (possibly with thousands commas) into a finite float."""
    cleaned = num_str.replace(",", "").strip()
    if not cleaned:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def extract_numbers(text: str) -> list[str]:
    """Return all numeric token substrings found in text in appearance order."""
    if not text:
        return []
    return NUMBER_PATTERN.findall(text)


def parse_answer_with_span(text: str) -> dict[str, Any]:
    """Parse final numeric answer and return character span [start_char, end_char) in text."""
    has_hash_marker = "####" in text
    if has_hash_marker:
        marker_matches = list(re.finditer(r"####", text))
        for idx in range(len(marker_matches) - 1, -1, -1):
            seg_start = marker_matches[idx].end()
            seg_end = (
                marker_matches[idx + 1].start() if idx + 1 < len(marker_matches) else len(text)
            )
            seg_matches = list(NUMBER_PATTERN.finditer(text, seg_start, seg_end))
            if seg_matches:
                m = seg_matches[-1]
                value = normalize_number_str(m.group(0))
                if value is not None:
                    return {
                        "predicted_raw": m.group(0),
                        "predicted_value": value,
                        "parse_source": "hash_marker",
                        "has_hash_marker": True,
                        "parse_failed": False,
                        "start_char": m.start(),
                        "end_char": m.end(),
                    }

    fallback_matches = list(NUMBER_PATTERN.finditer(text)) if text else []
    if fallback_matches:
        m = fallback_matches[-1]
        value = normalize_number_str(m.group(0))
        if value is not None:
            return {
                "predicted_raw": m.group(0),
                "predicted_value": value,
                "parse_source": "fallback_last_number",
                "has_hash_marker": has_hash_marker,
                "parse_failed": False,
                "start_char": m.start(),
                "end_char": m.end(),
            }

    return {
        "predicted_raw": None,
        "predicted_value": None,
        "parse_source": "unparsed",
        "has_hash_marker": has_hash_marker,
        "parse_failed": True,
        "start_char": None,
        "end_char": None,
    }


def parse_answer(text: str) -> dict[str, Any]:
    """Parse the final numeric answer after '####', falling back to the last number in text."""
    res = parse_answer_with_span(text)
    return {
        "predicted_raw": res["predicted_raw"],
        "predicted_value": res["predicted_value"],
        "parse_source": res["parse_source"],
        "has_hash_marker": res["has_hash_marker"],
        "parse_failed": res["parse_failed"],
    }


def answers_match(
    predicted_value: float | None,
    ground_truth: str | float | int,
    tol: float = 1e-6,
) -> bool:
    """Return True iff predicted_value matches ground_truth within numeric tolerance."""
    if predicted_value is None or not math.isfinite(predicted_value):
        return False
    true_value = normalize_number_str(str(ground_truth))
    if true_value is None:
        return False
    return abs(predicted_value - true_value) <= tol
