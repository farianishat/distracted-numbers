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


def parse_answer(text: str) -> dict[str, Any]:
    """Parse the final numeric answer after '####', falling back to the last number in text."""
    has_hash_marker = "####" in text
    if has_hash_marker:
        segments = text.split("####")
        for segment in reversed(segments[1:]):
            matches = extract_numbers(segment)
            if matches:
                raw_token = matches[-1]
                value = normalize_number_str(raw_token)
                if value is not None:
                    return {
                        "predicted_raw": raw_token,
                        "predicted_value": value,
                        "parse_source": "hash_marker",
                        "has_hash_marker": True,
                        "parse_failed": False,
                    }

    fallback_matches = extract_numbers(text)
    if fallback_matches:
        raw_token = fallback_matches[-1]
        value = normalize_number_str(raw_token)
        if value is not None:
            return {
                "predicted_raw": raw_token,
                "predicted_value": value,
                "parse_source": "fallback_last_number",
                "has_hash_marker": has_hash_marker,
                "parse_failed": False,
            }

    return {
        "predicted_raw": None,
        "predicted_value": None,
        "parse_source": "unparsed",
        "has_hash_marker": has_hash_marker,
        "parse_failed": True,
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
