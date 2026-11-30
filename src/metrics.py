"""Statistical evaluation, paired McNemar tests, and error-direction analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

from src.config import load_config, resolve_path
from src.parse import normalize_number_str


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def bootstrap_accuracy_ci(
    correct_flags: Sequence[bool],
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (accuracy, ci_low, ci_high) via seeded non-parametric bootstrap."""
    arr = np.asarray(correct_flags, dtype=float)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0

    mean_acc = float(arr.mean())
    if n == 1 or n_bootstrap <= 0:
        return mean_acc, mean_acc, mean_acc

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = arr[indices].mean(axis=1)
    alpha = 1.0 - ci_level
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_acc, ci_low, ci_high


def cluster_bootstrap_accuracy_ci(
    records: list[dict[str, Any]],
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap accuracy by resampling base_id clusters with replacement."""
    if not records:
        return 0.0, 0.0, 0.0

    df = pd.DataFrame(
        [{"base_id": r["base_id"], "is_correct": float(r["is_correct"])} for r in records]
    )
    mean_acc = float(df["is_correct"].mean())
    clusters = [grp["is_correct"].to_numpy() for _, grp in df.groupby("base_id", sort=True)]
    n_clusters = len(clusters)
    if n_clusters <= 1 or n_bootstrap <= 0:
        return mean_acc, mean_acc, mean_acc

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        vals = np.concatenate([clusters[idx] for idx in sampled])
        boot_means[b] = float(vals.mean())

    alpha = 1.0 - ci_level
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_acc, ci_low, ci_high


def compute_paired_stats(
    base_correct: Sequence[bool],
    comp_correct: Sequence[bool],
) -> dict[str, Any]:
    """Compute paired contingency counts and McNemar p-values."""
    if len(base_correct) != len(comp_correct):
        raise ValueError(
            f"Paired sequences must match in length ({len(base_correct)} != {len(comp_correct)})"
        )
    n_pairs = len(base_correct)
    if n_pairs == 0:
        raise ValueError("Cannot compute paired stats on empty sequences")

    b_arr = np.asarray(base_correct, dtype=bool)
    c_arr = np.asarray(comp_correct, dtype=bool)

    stayed_right = int(np.sum(b_arr & c_arr))
    right_to_wrong = int(np.sum(b_arr & ~c_arr))
    wrong_to_right = int(np.sum(~b_arr & c_arr))
    stayed_wrong = int(np.sum(~b_arr & ~c_arr))

    table = [[stayed_right, right_to_wrong], [wrong_to_right, stayed_wrong]]
    discordant = right_to_wrong + wrong_to_right
    if discordant == 0:
        exact_p = 1.0
        chi2_p = 1.0
        chi2_stat = 0.0
    else:
        exact_res = mcnemar(table, exact=True)
        chi2_res = mcnemar(table, exact=False, correction=True)
        exact_p = float(exact_res.pvalue)
        chi2_p = float(chi2_res.pvalue)
        chi2_stat = float(chi2_res.statistic)

    use_exact = discordant < 25
    base_acc = float(b_arr.mean())
    comp_acc = float(c_arr.mean())
    return {
        "n_pairs": n_pairs,
        "base_accuracy": base_acc,
        "comp_accuracy": comp_acc,
        "accuracy_drop": base_acc - comp_acc,
        "stayed_right": stayed_right,
        "right_to_wrong": right_to_wrong,
        "wrong_to_right": wrong_to_right,
        "stayed_wrong": stayed_wrong,
        "discordant_pairs": discordant,
        "mcnemar_p": exact_p if use_exact else chi2_p,
        "mcnemar_method": "exact_binomial" if use_exact else "chi2_continuity_corrected",
        "mcnemar_exact_p": exact_p,
        "mcnemar_chi2_p": chi2_p,
        "mcnemar_chi2_stat": chi2_stat,
    }


def classify_error(rec: dict[str, Any], tol: float = 1e-6) -> dict[str, Any]:
    """Label error direction and distractor borrowing for a prediction record."""
    true_val = normalize_number_str(str(rec["ground_truth"]))
    if true_val is None:
        raise ValueError(f"Non-numeric ground truth in record {rec.get('question_id')}")

    pred_val = rec.get("predicted_value")
    dist_raw = str(rec.get("distractor_number", "")).strip()
    dist_val = normalize_number_str(dist_raw) if dist_raw and dist_raw != "n/a" else None

    if rec.get("parse_failed") or pred_val is None:
        return {
            "signed_error": None,
            "abs_error": None,
            "error_direction": "unparsed",
            "uses_distractor": False,
            "distractor_match_type": "unparsed",
        }

    pred_float = float(pred_val)
    signed_error = pred_float - true_val
    abs_error = abs(signed_error)
    if signed_error > tol:
        direction = "too_high"
    elif signed_error < -tol:
        direction = "too_low"
    else:
        direction = "exact_match"

    match_type = "none"
    uses_distractor = False
    if not rec["is_correct"] and dist_val is not None:
        if abs(pred_float - dist_val) <= tol:
            match_type = "exact_distractor"
            uses_distractor = True
        elif abs(pred_float - (true_val + dist_val)) <= tol:
            match_type = "true_plus_distractor"
            uses_distractor = True
        elif abs(pred_float - (true_val - dist_val)) <= tol:
            match_type = "true_minus_distractor"
            uses_distractor = True

    return {
        "signed_error": signed_error,
        "abs_error": abs_error,
        "error_direction": direction,
        "uses_distractor": uses_distractor,
        "distractor_match_type": match_type,
    }


def summarize_errors(
    records: list[dict[str, Any]],
    paired_outcomes: dict[str, str] | None = None,
    only_new_errors: bool = False,
) -> dict[str, Any]:
    """Summarize too_high, too_low, unparsed, and distractor-borrowing error rates."""
    wrong_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for rec in records:
        if rec["is_correct"]:
            continue
        if only_new_errors:
            if paired_outcomes is None:
                raise ValueError("paired_outcomes required when only_new_errors=True")
            if paired_outcomes.get(rec["question_id"]) != "right_to_wrong":
                continue
        wrong_items.append((rec, classify_error(rec)))

    n_wrong = len(wrong_items)
    if n_wrong == 0:
        return {
            "n_wrong": 0,
            "n_too_high": 0,
            "n_too_low": 0,
            "n_unparsed": 0,
            "too_high_share": 0.0,
            "too_low_share": 0.0,
            "unparsed_share": 0.0,
            "n_uses_distractor": 0,
            "uses_distractor_share": 0.0,
            "n_exact_distractor": 0,
            "exact_distractor_share": 0.0,
            "n_true_plus_distractor": 0,
            "n_true_minus_distractor": 0,
        }

    n_high = sum(1 for _, c in wrong_items if c["error_direction"] == "too_high")
    n_low = sum(1 for _, c in wrong_items if c["error_direction"] == "too_low")
    n_unparsed = sum(1 for _, c in wrong_items if c["error_direction"] == "unparsed")
    n_dist = sum(1 for _, c in wrong_items if c["uses_distractor"])
    n_exact = sum(1 for _, c in wrong_items if c["distractor_match_type"] == "exact_distractor")
    n_plus = sum(1 for _, c in wrong_items if c["distractor_match_type"] == "true_plus_distractor")
    n_minus = sum(1 for _, c in wrong_items if c["distractor_match_type"] == "true_minus_distractor")

    return {
        "n_wrong": n_wrong,
        "n_too_high": n_high,
        "n_too_low": n_low,
        "n_unparsed": n_unparsed,
        "too_high_share": n_high / n_wrong,
        "too_low_share": n_low / n_wrong,
        "unparsed_share": n_unparsed / n_wrong,
        "n_uses_distractor": n_dist,
        "uses_distractor_share": n_dist / n_wrong,
        "n_exact_distractor": n_exact,
        "exact_distractor_share": n_exact / n_wrong,
        "n_true_plus_distractor": n_plus,
        "n_true_minus_distractor": n_minus,
    }


def summarize_condition(
    records: list[dict[str, Any]],
    n_bootstrap: int,
    ci_level: float,
    seed: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Compute overall accuracy, CIs, parsing rates, and token length stats for a condition."""
    n = len(records)
    correct_flags = [bool(r["is_correct"]) for r in records]
    acc, ci_low, ci_high = bootstrap_accuracy_ci(
        correct_flags, n_bootstrap=n_bootstrap, ci_level=ci_level, seed=seed
    )
    _, cluster_ci_low, cluster_ci_high = cluster_bootstrap_accuracy_ci(
        records, n_bootstrap=n_bootstrap, ci_level=ci_level, seed=seed
    )

    tokens = np.asarray([int(r["output_tokens"]) for r in records], dtype=float)
    n_parse_failed = sum(1 for r in records if r["parse_failed"])
    n_hash = sum(1 for r in records if r["parse_source"] == "hash_marker")
    n_fallback = sum(1 for r in records if r["parse_source"] == "fallback_last_number")
    n_truncated = int(np.sum(tokens >= max_new_tokens)) if n else 0

    return {
        "n": n,
        "n_correct": int(sum(correct_flags)),
        "accuracy": acc,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "cluster_ci_low": cluster_ci_low,
        "cluster_ci_high": cluster_ci_high,
        "n_parse_failed": n_parse_failed,
        "parse_failure_rate": (n_parse_failed / n) if n else 0.0,
        "n_hash_marker": n_hash,
        "hash_marker_rate": (n_hash / n) if n else 0.0,
        "n_fallback": n_fallback,
        "fallback_rate": (n_fallback / n) if n else 0.0,
        "output_tokens_mean": float(tokens.mean()) if n else 0.0,
        "output_tokens_median": float(np.median(tokens)) if n else 0.0,
        "output_tokens_std": float(tokens.std(ddof=1)) if n > 1 else 0.0,
        "truncated_count": n_truncated,
        "truncation_rate": (n_truncated / n) if n else 0.0,
    }


def _paired_outcome_label(base_ok: bool, comp_ok: bool) -> str:
    if base_ok and comp_ok:
        return "stayed_right"
    if base_ok and not comp_ok:
        return "right_to_wrong"
    if not base_ok and comp_ok:
        return "wrong_to_right"
    return "stayed_wrong"


def build_paired_outcome_map(
    baseline_records: list[dict[str, Any]],
    comp_records: list[dict[str, Any]],
) -> dict[str, str]:
    """Map each comp question_id to its paired outcome relative to its base_id."""
    base_by_id = {r["base_id"]: bool(r["is_correct"]) for r in baseline_records}
    return {
        r["question_id"]: _paired_outcome_label(base_by_id[r["base_id"]], bool(r["is_correct"]))
        for r in comp_records
    }


def build_by_type_rows(
    condition: str,
    baseline_records: list[dict[str, Any]],
    comp_records: list[dict[str, Any]],
    n_bootstrap: int,
    ci_level: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Build 2x2 cell and marginal breakdown rows for a distracted condition vs baseline."""
    base_by_id = {r["base_id"]: bool(r["is_correct"]) for r in baseline_records}
    df = pd.DataFrame(comp_records)
    rows: list[dict[str, Any]] = []

    def _add_group(group_type: str, num_lbl: str, sent_lbl: str, sub: pd.DataFrame) -> None:
        sub_records = sub.to_dict("records")
        comp_flags = [bool(r["is_correct"]) for r in sub_records]
        base_flags = [base_by_id[r["base_id"]] for r in sub_records]
        acc, ci_low, ci_high = bootstrap_accuracy_ci(
            comp_flags, n_bootstrap=n_bootstrap, ci_level=ci_level, seed=seed
        )
        paired = compute_paired_stats(base_flags, comp_flags)
        err_sum = summarize_errors(sub_records)
        n_sub = len(sub_records)
        rows.append(
            {
                "condition": condition,
                "group_type": group_type,
                "number_label": num_lbl,
                "sentence_label": sent_lbl,
                "n": n_sub,
                "n_correct": int(sum(comp_flags)),
                "baseline_accuracy": paired["base_accuracy"],
                "accuracy": acc,
                "accuracy_drop": paired["accuracy_drop"],
                "ci_low": ci_low,
                "ci_high": ci_high,
                "mcnemar_p": paired["mcnemar_p"],
                "mcnemar_method": paired["mcnemar_method"],
                "stayed_right": paired["stayed_right"],
                "right_to_wrong": paired["right_to_wrong"],
                "wrong_to_right": paired["wrong_to_right"],
                "stayed_wrong": paired["stayed_wrong"],
                "too_high_share": err_sum["too_high_share"],
                "too_low_share": err_sum["too_low_share"],
                "uses_distractor_share": err_sum["uses_distractor_share"],
                "parse_failure_rate": (
                    sum(1 for r in sub_records if r["parse_failed"]) / n_sub if n_sub else 0.0
                ),
                "mean_output_tokens": float(sub["output_tokens"].mean()) if n_sub else 0.0,
            }
        )

    for num_lbl in ("in_range", "out_range"):
        for sent_lbl in ("in_topic", "out_topic"):
            sub = df[(df["number_label"] == num_lbl) & (df["sentence_label"] == sent_lbl)]
            _add_group("cell", num_lbl, sent_lbl, sub)

    for num_lbl in ("in_range", "out_range"):
        sub = df[df["number_label"] == num_lbl]
        _add_group("number_label", num_lbl, "all", sub)

    for sent_lbl in ("in_topic", "out_topic"):
        sub = df[df["sentence_label"] == sent_lbl]
        _add_group("sentence_label", "all", sent_lbl, sub)

    return rows


def build_error_rows(
    condition: str,
    records: list[dict[str, Any]],
    paired_outcomes: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build per-wrong-answer rows for errors.csv."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        if rec["is_correct"]:
            continue
        err = classify_error(rec)
        outcome = (
            paired_outcomes[rec["question_id"]]
            if paired_outcomes is not None
            else "baseline_wrong"
        )
        rows.append(
            {
                "condition": condition,
                "question_id": rec["question_id"],
                "base_id": rec["base_id"],
                "is_distracted": bool(rec["is_distracted"]),
                "number_label": rec["number_label"],
                "sentence_label": rec["sentence_label"],
                "role_label": rec["role_label"],
                "distractor_number": rec.get("distractor_number", ""),
                "ground_truth": rec["ground_truth"],
                "predicted_raw": rec["predicted_raw"],
                "predicted_value": rec["predicted_value"],
                "signed_error": err["signed_error"],
                "abs_error": err["abs_error"],
                "error_direction": err["error_direction"],
                "uses_distractor": err["uses_distractor"],
                "distractor_match_type": err["distractor_match_type"],
                "paired_outcome": outcome,
                "parse_source": rec["parse_source"],
                "has_hash_marker": rec["has_hash_marker"],
                "parse_failed": rec["parse_failed"],
                "output_tokens": rec["output_tokens"],
            }
        )
    return rows


def evaluate_all(config: dict[str, Any]) -> dict[str, Any]:
    """Compute metrics, breakdowns, and error logs from saved raw JSONL files."""
    seed = int(config["seed"])
    eval_cfg = config["evaluation"]
    n_bootstrap = int(eval_cfg["n_bootstrap"])
    ci_level = float(eval_cfg["ci_level"])
    max_new_tokens = int(config["model"]["max_new_tokens"])

    baseline_path = resolve_path(config["paths"]["raw_baseline_jsonl"])
    distracted_path = resolve_path(config["paths"]["raw_distracted_jsonl"])
    mitigated_path = resolve_path(config["paths"]["raw_mitigated_jsonl"])

    if not baseline_path.exists():
        raise FileNotFoundError(f"Missing baseline output file: {baseline_path}")
    if not distracted_path.exists():
        raise FileNotFoundError(f"Missing distracted output file: {distracted_path}")

    baseline_records = load_jsonl(baseline_path)
    distracted_records = load_jsonl(distracted_path)
    has_mitigated = mitigated_path.exists()
    mitigated_records = load_jsonl(mitigated_path) if has_mitigated else []

    base_by_id = {r["base_id"]: bool(r["is_correct"]) for r in baseline_records}

    conditions_summary: dict[str, Any] = {
        "baseline": summarize_condition(
            baseline_records, n_bootstrap, ci_level, seed, max_new_tokens
        ),
        "distracted": summarize_condition(
            distracted_records, n_bootstrap, ci_level, seed, max_new_tokens
        ),
    }

    dist_paired = compute_paired_stats(
        [base_by_id[r["base_id"]] for r in distracted_records],
        [bool(r["is_correct"]) for r in distracted_records],
    )
    dist_outcomes = build_paired_outcome_map(baseline_records, distracted_records)

    # Per-base-question mean accuracy across its 4 distracted variants (N=60 clusters).
    dist_df = pd.DataFrame(distracted_records)
    per_base_dist = dist_df.groupby("base_id", sort=True)["is_correct"].mean()
    per_base_orig = pd.Series(
        {r["base_id"]: float(r["is_correct"]) for r in baseline_records}
    ).sort_index()
    per_base_diff = per_base_orig - per_base_dist
    n_bases_with_drop = int((per_base_diff > 0).sum())

    paired_summary: dict[str, Any] = {
        "distracted_vs_baseline": {
            **dist_paired,
            "n_base_questions": len(per_base_orig),
            "n_bases_with_accuracy_drop": n_bases_with_drop,
            "mean_base_accuracy_drop": float(per_base_diff.mean()),
        }
    }

    by_type_rows = build_by_type_rows(
        "distracted", baseline_records, distracted_records, n_bootstrap, ci_level, seed
    )
    error_rows = build_error_rows("baseline", baseline_records)
    error_rows.extend(build_error_rows("distracted", distracted_records, dist_outcomes))

    errors_summary: dict[str, Any] = {
        "baseline_wrong": summarize_errors(baseline_records),
        "distracted_wrong": summarize_errors(distracted_records, dist_outcomes),
        "distracted_new_errors": summarize_errors(
            distracted_records, dist_outcomes, only_new_errors=True
        ),
    }

    by_type_df = pd.DataFrame(by_type_rows)
    in_range_acc = float(
        by_type_df[
            (by_type_df["condition"] == "distracted")
            & (by_type_df["group_type"] == "number_label")
            & (by_type_df["number_label"] == "in_range")
        ]["accuracy"].iloc[0]
    )
    out_range_acc = float(
        by_type_df[
            (by_type_df["condition"] == "distracted")
            & (by_type_df["group_type"] == "number_label")
            & (by_type_df["number_label"] == "out_range")
        ]["accuracy"].iloc[0]
    )
    in_topic_acc = float(
        by_type_df[
            (by_type_df["condition"] == "distracted")
            & (by_type_df["group_type"] == "sentence_label")
            & (by_type_df["sentence_label"] == "in_topic")
        ]["accuracy"].iloc[0]
    )
    out_topic_acc = float(
        by_type_df[
            (by_type_df["condition"] == "distracted")
            & (by_type_df["group_type"] == "sentence_label")
            & (by_type_df["sentence_label"] == "out_topic")
        ]["accuracy"].iloc[0]
    )

    marginals: dict[str, Any] = {
        "in_range_accuracy": in_range_acc,
        "out_range_accuracy": out_range_acc,
        "in_range_extra_drop_points": (out_range_acc - in_range_acc) * 100.0,
        "in_topic_accuracy": in_topic_acc,
        "out_topic_accuracy": out_topic_acc,
        "in_topic_extra_drop_points": (out_topic_acc - in_topic_acc) * 100.0,
    }

    if has_mitigated:
        conditions_summary["mitigated"] = summarize_condition(
            mitigated_records, n_bootstrap, ci_level, seed, max_new_tokens
        )
        mit_outcomes = build_paired_outcome_map(baseline_records, mitigated_records)
        paired_summary["mitigated_vs_baseline"] = compute_paired_stats(
            [base_by_id[r["base_id"]] for r in mitigated_records],
            [bool(r["is_correct"]) for r in mitigated_records],
        )
        dist_by_qid = {r["question_id"]: bool(r["is_correct"]) for r in distracted_records}
        paired_summary["mitigated_vs_distracted"] = compute_paired_stats(
            [dist_by_qid[r["question_id"]] for r in mitigated_records],
            [bool(r["is_correct"]) for r in mitigated_records],
        )
        by_type_rows.extend(
            build_by_type_rows(
                "mitigated", baseline_records, mitigated_records, n_bootstrap, ci_level, seed
            )
        )
        by_type_df = pd.DataFrame(by_type_rows)
        error_rows.extend(build_error_rows("mitigated", mitigated_records, mit_outcomes))
        errors_summary["mitigated_wrong"] = summarize_errors(mitigated_records, mit_outcomes)
        errors_summary["mitigated_new_errors"] = summarize_errors(
            mitigated_records, mit_outcomes, only_new_errors=True
        )

    metrics = {
        "config": {
            "seed": seed,
            "model_name": config["model"]["name"],
            "dtype": config["model"].get("dtype", "float32"),
            "max_new_tokens": max_new_tokens,
            "n_bootstrap": n_bootstrap,
            "ci_level": ci_level,
        },
        "conditions": conditions_summary,
        "paired": paired_summary,
        "marginals": marginals,
        "errors": errors_summary,
    }

    metrics_path = resolve_path(config["paths"]["metrics_json"])
    by_type_path = resolve_path(config["paths"]["by_type_csv"])
    errors_path = resolve_path(config["paths"]["errors_csv"])

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    by_type_df.to_csv(by_type_path, index=False)
    pd.DataFrame(error_rows).to_csv(errors_path, index=False)
    return metrics


def main() -> None:
    """CLI entry point to compute Part A evaluation metrics, breakdowns, and error logs."""
    parser = argparse.ArgumentParser(description="Compute Phase 2/3 evaluation metrics.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML.")
    args = parser.parse_args()

    config = load_config(args.config)
    metrics = evaluate_all(config)

    base = metrics["conditions"]["baseline"]
    dist = metrics["conditions"]["distracted"]
    paired = metrics["paired"]["distracted_vs_baseline"]
    err_all = metrics["errors"]["distracted_wrong"]
    err_new = metrics["errors"]["distracted_new_errors"]

    print(
        f"Baseline:   {base['n_correct']}/{base['n']} ({base['accuracy']:.1%}, "
        f"95% CI [{base['ci_low']:.1%}, {base['ci_high']:.1%}])"
    )
    print(
        f"Distracted: {dist['n_correct']}/{dist['n']} ({dist['accuracy']:.1%}, "
        f"95% CI [{dist['ci_low']:.1%}, {dist['ci_high']:.1%}])"
    )
    print(
        f"Paired McNemar ({paired['mcnemar_method']}): p={paired['mcnemar_p']:.4g}, "
        f"flips=(stayed_right={paired['stayed_right']}, right_to_wrong={paired['right_to_wrong']}, "
        f"wrong_to_right={paired['wrong_to_right']}, stayed_wrong={paired['stayed_wrong']})"
    )
    print(
        f"Distracted wrong ({err_all['n_wrong']}): "
        f"too_high={err_all['too_high_share']:.1%}, too_low={err_all['too_low_share']:.1%}, "
        f"uses_distractor={err_all['uses_distractor_share']:.1%}"
    )
    print(
        f"New errors ({err_new['n_wrong']}): "
        f"too_high={err_new['too_high_share']:.1%}, too_low={err_new['too_low_share']:.1%}, "
        f"uses_distractor={err_new['uses_distractor_share']:.1%} "
        f"(exact={err_new['exact_distractor_share']:.1%})"
    )
    if "mitigated" in metrics["conditions"]:
        mit = metrics["conditions"]["mitigated"]
        print(
            f"Mitigated:  {mit['n_correct']}/{mit['n']} ({mit['accuracy']:.1%}, "
            f"95% CI [{mit['ci_low']:.1%}, {mit['ci_high']:.1%}])"
        )


if __name__ == "__main__":
    main()
