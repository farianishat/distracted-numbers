"""Run a second open-weights model on the GSM-IC sample and compare results."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config, resolve_path, set_seed
from src.data import load_sample
from src.metrics import evaluate_all, load_jsonl
from src.run import run_condition

DEFAULT_SECONDARY_MODEL = "ibm-granite/granite-4.0-350m"
DEFAULT_SECONDARY_SLUG = "granite_4_350m"
DEFAULT_SECONDARY_LABEL = "Granite-4.0-350M"
DEFAULT_PRIMARY_LABEL = "Qwen2.5-0.5B"
DEFAULT_SECONDARY_BATCH_SIZE = 10

CELL_ORDER = [
    ("in_topic", "in_range", "In-Topic\nIn-Range"),
    ("in_topic", "out_range", "In-Topic\nOut-Range"),
    ("out_topic", "in_range", "Out-Topic\nIn-Range"),
    ("out_topic", "out_range", "Out-Topic\nOut-Range"),
]


def _display_model_name(model_name: str) -> str:
    """Return a concise readable label from a Hugging Face model ID."""
    lower = model_name.lower()
    if "qwen2.5-0.5b" in lower:
        return DEFAULT_PRIMARY_LABEL
    if "granite-4.0-350m" in lower:
        return DEFAULT_SECONDARY_LABEL
    return model_name.split("/")[-1]


def build_secondary_config(
    base_config: dict[str, Any],
    model_name: str = DEFAULT_SECONDARY_MODEL,
    slug: str = DEFAULT_SECONDARY_SLUG,
    batch_size: int | None = DEFAULT_SECONDARY_BATCH_SIZE,
    results_root: Path | None = None,
) -> dict[str, Any]:
    """Return an isolated config copy pointing outputs to ``results/<slug>/``."""
    cfg = copy.deepcopy(base_config)
    model_cfg = dict(cfg.get("model", {}))
    model_cfg["name"] = model_name
    if batch_size is not None:
        model_cfg["batch_size"] = int(batch_size)
    cfg["model"] = model_cfg

    out_dir = (results_root if results_root is not None else PROJECT_ROOT / "results") / slug
    paths_cfg = dict(cfg.get("paths", {}))
    paths_cfg.update(
        {
            "cache_jsonl": str(out_dir / "cache.jsonl"),
            "raw_baseline_jsonl": str(out_dir / "raw_baseline.jsonl"),
            "raw_distracted_jsonl": str(out_dir / "raw_distracted.jsonl"),
            "raw_mitigated_jsonl": str(out_dir / "raw_mitigated.jsonl"),
            "metrics_json": str(out_dir / "metrics.json"),
            "by_type_csv": str(out_dir / "by_type.csv"),
            "errors_csv": str(out_dir / "errors.csv"),
        }
    )
    cfg["paths"] = paths_cfg
    return cfg


def run_secondary_model(
    base_config: dict[str, Any],
    model_name: str = DEFAULT_SECONDARY_MODEL,
    slug: str = DEFAULT_SECONDARY_SLUG,
    batch_size: int | None = DEFAULT_SECONDARY_BATCH_SIZE,
    conditions: tuple[str, ...] = ("baseline", "distracted", "mitigated"),
    limit: int | None = None,
    runner: Any = None,
    eval_only: bool = False,
    results_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run generation (with JSONL caching) and Part A evaluation for the second model."""
    set_seed(int(base_config.get("seed", 42)))
    sec_cfg = build_secondary_config(
        base_config=base_config,
        model_name=model_name,
        slug=slug,
        batch_size=batch_size,
        results_root=results_root,
    )

    if not eval_only:
        df = load_sample(resolve_path(sec_cfg["paths"]["sample_csv"]))
        active_runner = runner
        for cond in conditions:
            _, active_runner = run_condition(
                condition=cond,
                config=sec_cfg,
                df=df,
                runner=active_runner,
                limit=limit,
            )

    metrics = evaluate_all(sec_cfg)
    return sec_cfg, metrics


def _extract_model_id(metrics: dict[str, Any], fallback: str) -> str:
    """Resolve the model name from metrics config or top-level metadata."""
    cfg_block = metrics.get("config")
    if isinstance(cfg_block, dict) and cfg_block.get("model_name"):
        return str(cfg_block["model_name"])
    return str(metrics.get("model", fallback))


def _error_share_dict(err_block: dict[str, Any]) -> dict[str, Any]:
    """Extract error counts and shares from a metrics error summary block."""
    n_wrong = int(err_block.get("n_wrong", 0))
    n_exact = int(err_block.get("n_exact_distractor", 0))
    exact_share = err_block.get("exact_distractor_share")
    if exact_share is None:
        exact_share = (float(n_exact) / n_wrong) if n_wrong > 0 else 0.0
    return {
        "n_wrong": n_wrong,
        "n_too_high": int(err_block.get("n_too_high", 0)),
        "n_too_low": int(err_block.get("n_too_low", 0)),
        "n_unparsed": int(err_block.get("n_unparsed", 0)),
        "n_uses_distractor": int(err_block.get("n_uses_distractor", 0)),
        "n_exact_distractor": n_exact,
        "share_too_high": float(err_block.get("too_high_share", 0.0)),
        "share_too_low": float(err_block.get("too_low_share", 0.0)),
        "share_unparsed": float(err_block.get("unparsed_share", 0.0)),
        "share_uses_distractor": float(err_block.get("uses_distractor_share", 0.0)),
        "share_exact_distractor": float(exact_share),
    }


def _extract_model_summary(
    label: str,
    metrics: dict[str, Any],
    by_type_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build a structured comparison entry for one evaluated model."""
    conds = metrics["conditions"]
    paired = metrics.get("paired", {})
    errors = metrics.get("errors", {})

    base = conds["baseline"]
    dist = conds["distracted"]
    mit = conds.get("mitigated")

    if "group_type" in by_type_df.columns:
        dist_bt = by_type_df[
            (by_type_df["condition"] == "distracted") & (by_type_df["group_type"] == "cell")
        ]
    else:
        dist_bt = by_type_df[by_type_df["condition"] == "distracted"]

    marginals = metrics.get("marginals", {})
    topic_means = (
        dist_bt.groupby("sentence_label")["accuracy"].mean().to_dict()
        if not dist_bt.empty
        else {}
    )
    range_means = (
        dist_bt.groupby("number_label")["accuracy"].mean().to_dict()
        if not dist_bt.empty
        else {}
    )
    cell_stats: dict[str, dict[str, float]] = {}
    for _, row in dist_bt.iterrows():
        key = f"{row['sentence_label']}__{row['number_label']}"
        cell_stats[key] = {
            "accuracy": float(row["accuracy"]),
            "ci_low": float(row["ci_low"]),
            "ci_high": float(row["ci_high"]),
            "n": int(row["n"]),
        }

    dist_paired = paired.get("distracted_vs_baseline", {})
    mit_dist_paired = paired.get("mitigated_vs_distracted", {})

    return {
        "label": label,
        "model_name": _extract_model_id(metrics, label),
        "conditions": {
            "baseline": {
                "n": int(base["n"]),
                "n_correct": int(base["n_correct"]),
                "accuracy": float(base["accuracy"]),
                "ci_low": float(base["ci_low"]),
                "ci_high": float(base["ci_high"]),
            },
            "distracted": {
                "n": int(dist["n"]),
                "n_correct": int(dist["n_correct"]),
                "accuracy": float(dist["accuracy"]),
                "ci_low": float(dist.get("cluster_ci_low", dist["ci_low"])),
                "ci_high": float(dist.get("cluster_ci_high", dist["ci_high"])),
                "drop_vs_baseline": float(dist["accuracy"] - base["accuracy"]),
                "mcnemar_p_vs_baseline": float(dist_paired.get("mcnemar_p", 1.0)),
                "stayed_right": int(dist_paired.get("stayed_right", 0)),
                "right_to_wrong": int(dist_paired.get("right_to_wrong", 0)),
                "wrong_to_right": int(dist_paired.get("wrong_to_right", 0)),
                "stayed_wrong": int(dist_paired.get("stayed_wrong", 0)),
            },
            "mitigated": (
                {
                    "n": int(mit["n"]),
                    "n_correct": int(mit["n_correct"]),
                    "accuracy": float(mit["accuracy"]),
                    "ci_low": float(mit.get("cluster_ci_low", mit["ci_low"])),
                    "ci_high": float(mit.get("cluster_ci_high", mit["ci_high"])),
                    "delta_vs_distracted": float(mit["accuracy"] - dist["accuracy"]),
                    "mcnemar_p_vs_distracted": float(mit_dist_paired.get("mcnemar_p", 1.0)),
                }
                if mit is not None
                else None
            ),
        },
        "dimensions": {
            "in_topic": float(marginals.get("in_topic_accuracy", topic_means.get("in_topic", np.nan))),
            "out_topic": float(marginals.get("out_topic_accuracy", topic_means.get("out_topic", np.nan))),
            "in_range": float(marginals.get("in_range_accuracy", range_means.get("in_range", np.nan))),
            "out_range": float(marginals.get("out_range_accuracy", range_means.get("out_range", np.nan))),
        },
        "cells": cell_stats,
        "errors": {
            "distracted_wrong": _error_share_dict(errors.get("distracted_wrong", {})),
            "distracted_new_errors": _error_share_dict(
                errors.get("distracted_new_errors", {})
            ),
        },
    }


def _compute_cross_model_concordance(
    primary_raw_path: Path | None,
    secondary_raw_path: Path | None,
) -> dict[str, Any] | None:
    """Compute item-level correctness agreement between two distracted runs."""
    if primary_raw_path is None or secondary_raw_path is None:
        return None
    if not primary_raw_path.exists() or not secondary_raw_path.exists():
        return None

    p_map = {r["question_id"]: bool(r["is_correct"]) for r in load_jsonl(primary_raw_path)}
    s_map = {r["question_id"]: bool(r["is_correct"]) for r in load_jsonl(secondary_raw_path)}
    shared_ids = sorted(set(p_map) & set(s_map))
    if not shared_ids:
        return None

    both_right = sum(1 for qid in shared_ids if p_map[qid] and s_map[qid])
    primary_only = sum(1 for qid in shared_ids if p_map[qid] and not s_map[qid])
    secondary_only = sum(1 for qid in shared_ids if not p_map[qid] and s_map[qid])
    both_wrong = sum(1 for qid in shared_ids if not p_map[qid] and not s_map[qid])
    n = len(shared_ids)
    return {
        "n_shared": n,
        "both_correct": both_right,
        "primary_only_correct": primary_only,
        "secondary_only_correct": secondary_only,
        "both_wrong": both_wrong,
        "agreement_rate": float((both_right + both_wrong) / n),
    }


def _to_flat_csv_row(entry: dict[str, Any]) -> dict[str, Any]:
    """Flatten one model comparison entry into a single CSV row."""
    conds = entry["conditions"]
    base = conds["baseline"]
    dist = conds["distracted"]
    mit = conds.get("mitigated") or {}
    dims = entry["dimensions"]
    dw = entry["errors"]["distracted_wrong"]
    ne = entry["errors"]["distracted_new_errors"]

    return {
        "label": entry["label"],
        "model_name": entry["model_name"],
        "baseline_n": base["n"],
        "baseline_acc": base["accuracy"],
        "baseline_ci_low": base["ci_low"],
        "baseline_ci_high": base["ci_high"],
        "distracted_n": dist["n"],
        "distracted_acc": dist["accuracy"],
        "distracted_ci_low": dist["ci_low"],
        "distracted_ci_high": dist["ci_high"],
        "drop_vs_baseline": dist["drop_vs_baseline"],
        "mcnemar_p_vs_baseline": dist["mcnemar_p_vs_baseline"],
        "right_to_wrong": dist["right_to_wrong"],
        "wrong_to_right": dist["wrong_to_right"],
        "mitigated_acc": mit.get("accuracy", np.nan),
        "mitigated_ci_low": mit.get("ci_low", np.nan),
        "mitigated_ci_high": mit.get("ci_high", np.nan),
        "mitigated_delta_vs_distracted": mit.get("delta_vs_distracted", np.nan),
        "mitigated_mcnemar_p": mit.get("mcnemar_p_vs_distracted", np.nan),
        "in_topic_acc": dims["in_topic"],
        "out_topic_acc": dims["out_topic"],
        "in_range_acc": dims["in_range"],
        "out_range_acc": dims["out_range"],
        "distracted_n_wrong": dw["n_wrong"],
        "distracted_share_too_low": dw["share_too_low"],
        "distracted_share_too_high": dw["share_too_high"],
        "distracted_share_unparsed": dw["share_unparsed"],
        "distracted_share_uses_distractor": dw["share_uses_distractor"],
        "distracted_share_exact_distractor": dw["share_exact_distractor"],
        "new_err_n_wrong": ne["n_wrong"],
        "new_err_share_too_low": ne["share_too_low"],
        "new_err_share_too_high": ne["share_too_high"],
        "new_err_share_uses_distractor": ne["share_uses_distractor"],
        "new_err_share_exact_distractor": ne["share_exact_distractor"],
    }


def build_model_comparison(
    primary_metrics_path: Path,
    primary_by_type_path: Path,
    secondary_metrics_path: Path,
    secondary_by_type_path: Path,
    output_json_path: Path,
    output_csv_path: Path,
    primary_raw_distracted_path: Path | None = None,
    secondary_raw_distracted_path: Path | None = None,
    primary_label: str | None = None,
    secondary_label: str | None = None,
) -> dict[str, Any]:
    """Compare two evaluated models side by side and save JSON and CSV summaries."""
    with primary_metrics_path.open("r", encoding="utf-8") as f:
        p_metrics = json.load(f)
    with secondary_metrics_path.open("r", encoding="utf-8") as f:
        s_metrics = json.load(f)

    p_bt = pd.read_csv(primary_by_type_path)
    s_bt = pd.read_csv(secondary_by_type_path)

    p_lbl = primary_label or _display_model_name(_extract_model_id(p_metrics, "primary"))
    s_lbl = secondary_label or _display_model_name(_extract_model_id(s_metrics, "secondary"))

    p_entry = _extract_model_summary(p_lbl, p_metrics, p_bt)
    s_entry = _extract_model_summary(s_lbl, s_metrics, s_bt)

    concordance = _compute_cross_model_concordance(
        primary_raw_distracted_path, secondary_raw_distracted_path
    )

    comparison: dict[str, Any] = {
        "models": [p_entry, s_entry],
        "concordance_distracted": concordance,
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    df_out = pd.DataFrame([_to_flat_csv_row(p_entry), _to_flat_csv_row(s_entry)])
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_csv_path, index=False)
    return comparison


def plot_model_comparison_accuracy_and_direction(
    comparison: dict[str, Any],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot cross-model condition accuracy and error-direction percentages at 300 dpi."""
    models = comparison["models"]
    labels = [m["label"] for m in models]
    colors = ["#1f77b4", "#d95f02"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel A: Condition accuracies with 95% CIs
    has_mitigated = all(m["conditions"].get("mitigated") is not None for m in models)
    cond_keys = ["baseline", "distracted"] + (["mitigated"] if has_mitigated else [])
    cond_titles = {"baseline": "Baseline", "distracted": "Distracted", "mitigated": "Mitigated"}

    x = np.arange(len(cond_keys))
    width = 0.34
    for idx, m in enumerate(models):
        accs = [m["conditions"][k]["accuracy"] * 100.0 for k in cond_keys]
        lo_err = [
            (m["conditions"][k]["accuracy"] - m["conditions"][k]["ci_low"]) * 100.0
            for k in cond_keys
        ]
        hi_err = [
            (m["conditions"][k]["ci_high"] - m["conditions"][k]["accuracy"]) * 100.0
            for k in cond_keys
        ]
        offset = (idx - 0.5) * width
        bars = ax1.bar(
            x + offset,
            accs,
            width=width,
            label=m["label"],
            color=colors[idx % len(colors)],
            edgecolor="#222222",
            linewidth=0.7,
            yerr=[lo_err, hi_err],
            capsize=4,
            error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
        )
        for bar, val, h_err in zip(bars, accs, hi_err):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + h_err + 1.8,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([cond_titles[k] for k in cond_keys], fontsize=10)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Accuracy (%)", fontsize=10)
    ax1.set_title("A. Accuracy Drop & Prompt Mitigation Across Models", fontsize=11, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper right", fontsize=9)

    drop_notes = [
        f"{m['label']}: {m['conditions']['distracted']['drop_vs_baseline']*100:+.1f} pp "
        f"(p={m['conditions']['distracted']['mcnemar_p_vs_baseline']:.2e})"
        for m in models
    ]
    ax1.text(
        0.02,
        0.95,
        "\n".join(drop_notes),
        transform=ax1.transAxes,
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel B: Error direction on distracted wrong predictions
    dir_keys = [
        ("share_too_low", "Too Low\n(< ground truth)"),
        ("share_too_high", "Too High\n(> ground truth)"),
        ("share_uses_distractor", "Borrows\nDistractor"),
    ]
    x2 = np.arange(len(dir_keys))
    for idx, m in enumerate(models):
        dw = m["errors"]["distracted_wrong"]
        vals = [dw[k] * 100.0 for k, _ in dir_keys]
        offset = (idx - 0.5) * width
        bars = ax2.bar(
            x2 + offset,
            vals,
            width=width,
            label=f"{m['label']} (n={dw['n_wrong']})",
            color=colors[idx % len(colors)],
            edgecolor="#222222",
            linewidth=0.7,
        )
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in dir_keys], fontsize=9.5)
    ax2.set_ylim(0, 95)
    ax2.set_ylabel("Share of Distracted Errors (%)", fontsize=10)
    ax2.set_title("B. Error Direction & Distractor Borrowing", fontsize=11, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=9)

    fig.suptitle(
        f"Cross-Model Replication: {labels[0]} vs. {labels[1]} on GSM-IC",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison_by_type(
    comparison: dict[str, Any],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot 2x2 distractor cell accuracies and new-error directions across models."""
    models = comparison["models"]
    colors = ["#1f77b4", "#d95f02"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8))

    # Panel A: 2x2 Topic x Range cell accuracies
    x = np.arange(len(CELL_ORDER))
    width = 0.34
    for idx, m in enumerate(models):
        accs = [m["cells"][f"{sent}__{num}"]["accuracy"] * 100.0 for sent, num, _ in CELL_ORDER]
        offset = (idx - 0.5) * width
        bars = ax1.bar(
            x + offset,
            accs,
            width=width,
            label=m["label"],
            color=colors[idx % len(colors)],
            edgecolor="#222222",
            linewidth=0.7,
        )
        for bar, val in zip(bars, accs):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        base_pct = m["conditions"]["baseline"]["accuracy"] * 100.0
        ax1.axhline(
            base_pct,
            color=colors[idx % len(colors)],
            linestyle="--",
            linewidth=1.1,
            alpha=0.75,
            label=f"{m['label']} baseline ({base_pct:.1f}%)",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in CELL_ORDER], fontsize=9.2)
    ax1.set_ylim(0, 92)
    ax1.set_ylabel("Distracted Accuracy (%)", fontsize=10)
    ax1.set_title("A. Accuracy Across 2x2 Topic x Range Cells", fontsize=11, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.2, ncol=2)

    # Panel B: Error direction on NEW errors (baseline right -> distracted wrong)
    ne_keys = [
        ("share_too_low", "Too Low\n(< ground truth)"),
        ("share_too_high", "Too High\n(> ground truth)"),
        ("share_uses_distractor", "Borrows\nDistractor"),
    ]
    x2 = np.arange(len(ne_keys))
    for idx, m in enumerate(models):
        ne = m["errors"]["distracted_new_errors"]
        vals = [ne[k] * 100.0 for k, _ in ne_keys]
        offset = (idx - 0.5) * width
        bars = ax2.bar(
            x2 + offset,
            vals,
            width=width,
            label=f"{m['label']} (new wrong={ne['n_wrong']})",
            color=colors[idx % len(colors)],
            edgecolor="#222222",
            linewidth=0.7,
        )
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in ne_keys], fontsize=9.5)
    ax2.set_ylim(0, 95)
    ax2.set_ylabel("Share of New Distracted Errors (%)", fontsize=10)
    ax2.set_title("B. Error Direction on Newly Broken Questions", fontsize=11, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.8)

    fig.suptitle(
        "Distractor Mechanism & Error Skew Across Two Model Architectures",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> None:
    """CLI entry point to run the second model, compare both models, and save figures."""
    parser = argparse.ArgumentParser(
        description="Run and compare a second open-weights model on GSM-IC."
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_SECONDARY_MODEL,
        help="Hugging Face model identifier for the second model.",
    )
    parser.add_argument(
        "--slug",
        type=str,
        default=DEFAULT_SECONDARY_SLUG,
        help="Subdirectory slug under results/ for the second model.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_SECONDARY_BATCH_SIZE,
        help="Batch size for CPU inference on the second model.",
    )
    parser.add_argument(
        "--skip-mitigated",
        action="store_true",
        help="Only run baseline and distracted conditions for the second model.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on examples per condition for smoke testing.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip model generation and recompute comparison from saved outputs.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Regenerate comparison plots from saved results/model_comparison.json.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI for PNG figures.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config) if args.config else load_config()
    comp_json = PROJECT_ROOT / "results" / "model_comparison.json"
    comp_csv = PROJECT_ROOT / "results" / "model_comparison.csv"
    fig1 = PROJECT_ROOT / "figures" / "14_model_comparison_accuracy_and_direction.png"
    fig2 = PROJECT_ROOT / "figures" / "15_model_comparison_by_type.png"

    if args.plots_only:
        with comp_json.open("r", encoding="utf-8") as f:
            comparison = json.load(f)
    else:
        conditions: tuple[str, ...] = (
            ("baseline", "distracted")
            if args.skip_mitigated
            else ("baseline", "distracted", "mitigated")
        )
        sec_cfg, _ = run_secondary_model(
            base_config=cfg,
            model_name=args.model_name,
            slug=args.slug,
            batch_size=args.batch_size,
            conditions=conditions,
            limit=args.limit,
            eval_only=args.eval_only,
        )
        comparison = build_model_comparison(
            primary_metrics_path=resolve_path(cfg["paths"]["metrics_json"]),
            primary_by_type_path=resolve_path(cfg["paths"]["by_type_csv"]),
            secondary_metrics_path=Path(sec_cfg["paths"]["metrics_json"]),
            secondary_by_type_path=Path(sec_cfg["paths"]["by_type_csv"]),
            output_json_path=comp_json,
            output_csv_path=comp_csv,
            primary_raw_distracted_path=resolve_path(cfg["paths"]["raw_distracted_jsonl"]),
            secondary_raw_distracted_path=Path(sec_cfg["paths"]["raw_distracted_jsonl"]),
        )

    plot_model_comparison_accuracy_and_direction(comparison, fig1, dpi=args.dpi)
    plot_model_comparison_by_type(comparison, fig2, dpi=args.dpi)

    for m in comparison["models"]:
        base = m["conditions"]["baseline"]["accuracy"]
        dist = m["conditions"]["distracted"]["accuracy"]
        dw = m["errors"]["distracted_wrong"]
        print(
            f"{m['label']} ({m['model_name']}): baseline={base:.1%}, "
            f"distracted={dist:.1%}, too_low={dw['share_too_low']:.1%}, "
            f"too_high={dw['share_too_high']:.1%}, distractor={dw['share_uses_distractor']:.1%}"
        )


if __name__ == "__main__":
    main()
