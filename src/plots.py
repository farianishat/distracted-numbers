"""Generate 300-dpi analysis figures from saved experiment results."""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import load_config, resolve_path
from src.metrics import load_jsonl

PALETTE = {
    "baseline": "#2b6cb0",
    "distracted": "#d95f02",
    "mitigated": "#1b9e77",
    "stayed_right": "#2b6cb0",
    "right_to_wrong": "#d95f02",
    "wrong_to_right": "#1b9e77",
    "stayed_wrong": "#7570b3",
    "too_high": "#e7298a",
    "too_low": "#66a61e",
    "unparsed": "#666666",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )


def _format_p(p_val: float) -> str:
    if p_val < 1e-4:
        return f"p = {p_val:.2e}"
    return f"p = {p_val:.4f}"


def plot_accuracy_original_vs_distracted(metrics: dict[str, Any], out_path: Path) -> None:
    """Figure 1: Baseline vs distracted accuracy bars with 95% bootstrap intervals."""
    base = metrics["conditions"]["baseline"]
    dist = metrics["conditions"]["distracted"]
    paired = metrics["paired"]["distracted_vs_baseline"]

    labels = [f"Original\n(n={base['n']})", f"Distracted\n(n={dist['n']})"]
    accs = [base["accuracy"] * 100.0, dist["accuracy"] * 100.0]
    yerr_low = [
        (base["accuracy"] - base["ci_low"]) * 100.0,
        (dist["accuracy"] - dist["ci_low"]) * 100.0,
    ]
    yerr_high = [
        (base["ci_high"] - base["accuracy"]) * 100.0,
        (dist["ci_high"] - dist["accuracy"]) * 100.0,
    ]

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    bars = ax.bar(
        labels,
        accs,
        yerr=[yerr_low, yerr_high],
        capsize=6,
        width=0.52,
        color=[PALETTE["baseline"], PALETTE["distracted"]],
        edgecolor="#222222",
        linewidth=0.8,
    )
    for bar, acc, hi in zip(bars, accs, yerr_high):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            acc + hi + 2.2,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    drop_pp = paired["accuracy_drop"] * 100.0
    y_bracket = max(base["ci_high"], dist["ci_high"]) * 100.0 + 11.0
    ax.plot([0, 0, 1, 1], [y_bracket - 2.5, y_bracket, y_bracket, y_bracket - 2.5], color="#333333", lw=1.2)
    ax.text(
        0.5,
        y_bracket + 1.5,
        f"-{drop_pp:.1f} pp (McNemar {_format_p(paired['mcnemar_p'])})",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy: Original vs. Distracted Problems (95% Bootstrap CI)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_drop_by_distractor_type(
    by_type_df: pd.DataFrame, metrics: dict[str, Any], out_path: Path
) -> None:
    """Figure 2: 2x2 grid of accuracy and drop by number range and sentence topic."""
    cells = by_type_df[
        (by_type_df["condition"] == "distracted") & (by_type_df["group_type"] == "cell")
    ]
    base_acc = metrics["conditions"]["baseline"]["accuracy"] * 100.0
    base_lo = metrics["conditions"]["baseline"]["ci_low"] * 100.0
    base_hi = metrics["conditions"]["baseline"]["ci_high"] * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.8), sharey=True)
    num_order = ["in_range", "out_range"]
    sent_order = ["in_topic", "out_topic"]
    num_titles = {"in_range": "In-Range Number", "out_range": "Out-of-Range Number"}
    sent_titles = {"in_topic": "On-Topic Sentence", "out_topic": "Off-Topic Sentence"}

    for r_idx, num_lbl in enumerate(num_order):
        for c_idx, sent_lbl in enumerate(sent_order):
            ax = axes[r_idx, c_idx]
            row = cells[(cells["number_label"] == num_lbl) & (cells["sentence_label"] == sent_lbl)].iloc[0]
            acc = float(row["accuracy"]) * 100.0
            ci_lo = float(row["ci_low"]) * 100.0
            ci_hi = float(row["ci_high"]) * 100.0
            drop_pp = float(row["accuracy_drop"]) * 100.0
            p_val = float(row["mcnemar_p"])

            bars = ax.bar(
                ["Original", "Distracted"],
                [base_acc, acc],
                yerr=[[base_acc - base_lo, acc - ci_lo], [base_hi - base_acc, ci_hi - acc]],
                capsize=5,
                width=0.5,
                color=[PALETTE["baseline"], PALETTE["distracted"]],
                edgecolor="#222222",
                linewidth=0.8,
            )
            for b, val, hi in zip(bars, [base_acc, acc], [base_hi - base_acc, ci_hi - acc]):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    val + hi + 2.0,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                    fontweight="bold",
                )
            ax.set_title(
                f"{num_titles[num_lbl]} × {sent_titles[sent_lbl]}\n"
                f"Change: {-drop_pp:+.1f} pp ({_format_p(p_val)}, n={int(row['n'])})",
                fontsize=10,
            )
            ax.set_ylim(0, 102)
            if c_idx == 0:
                ax.set_ylabel("Accuracy (%)")

    fig.suptitle(
        "Distraction Impact Across 2 × 2 Distractor Types (95% Bootstrap CI)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_direction(metrics: dict[str, Any], out_path: Path) -> None:
    """Figure 3: Error direction shares and distractor-borrowing breakdown."""
    base_err = metrics["errors"]["baseline_wrong"]
    dist_err = metrics["errors"]["distracted_wrong"]
    new_err = metrics["errors"]["distracted_new_errors"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.8))

    groups = [
        f"Baseline Wrong\n(n={base_err['n_wrong']})",
        f"Distracted Wrong\n(n={dist_err['n_wrong']})",
        f"New Errors (R→W)\n(n={new_err['n_wrong']})",
    ]
    too_high = [g["too_high_share"] * 100.0 for g in (base_err, dist_err, new_err)]
    too_low = [g["too_low_share"] * 100.0 for g in (base_err, dist_err, new_err)]
    unparsed = [g["unparsed_share"] * 100.0 for g in (base_err, dist_err, new_err)]

    x = np.arange(len(groups))
    w = 0.52
    ax1.bar(x, too_low, width=w, label="Too Low", color=PALETTE["too_low"], edgecolor="#222222", lw=0.7)
    ax1.bar(
        x,
        too_high,
        bottom=too_low,
        width=w,
        label="Too High",
        color=PALETTE["too_high"],
        edgecolor="#222222",
        lw=0.7,
    )
    if any(u > 0 for u in unparsed):
        bottom_u = [l + h for l, h in zip(too_low, too_high)]
        ax1.bar(
            x,
            unparsed,
            bottom=bottom_u,
            width=w,
            label="Unparsed",
            color=PALETTE["unparsed"],
            edgecolor="#222222",
            lw=0.7,
        )

    for i, (g, lo, hi) in enumerate(zip((base_err, dist_err, new_err), too_low, too_high)):
        if lo > 5:
            ax1.text(i, lo / 2.0, f"{lo:.1f}%\n({g['n_too_low']})", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if hi > 5:
            ax1.text(i, lo + hi / 2.0, f"{hi:.1f}%\n({g['n_too_high']})", ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    ax1.axhline(50, color="#333333", linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Share of Wrong Answers (%)")
    ax1.set_title("Error Direction Relative to Ground Truth")
    ax1.legend(loc="upper right", frameon=True)

    # Right panel: distractor borrowing breakdown
    categories = [
        "Exact\nDistractor",
        "True +\nDistractor",
        "True −\nDistractor",
        "Any Distractor\nFormula",
    ]
    all_vals = [
        dist_err["n_exact_distractor"] / max(1, dist_err["n_wrong"]) * 100.0,
        dist_err["n_true_plus_distractor"] / max(1, dist_err["n_wrong"]) * 100.0,
        dist_err["n_true_minus_distractor"] / max(1, dist_err["n_wrong"]) * 100.0,
        dist_err["uses_distractor_share"] * 100.0,
    ]
    new_vals = [
        new_err["n_exact_distractor"] / max(1, new_err["n_wrong"]) * 100.0,
        new_err["n_true_plus_distractor"] / max(1, new_err["n_wrong"]) * 100.0,
        new_err["n_true_minus_distractor"] / max(1, new_err["n_wrong"]) * 100.0,
        new_err["uses_distractor_share"] * 100.0,
    ]
    x2 = np.arange(len(categories))
    bw = 0.36
    b1 = ax2.bar(x2 - bw / 2, all_vals, width=bw, label=f"All Distracted Wrong (n={dist_err['n_wrong']})", color=PALETTE["distracted"], edgecolor="#222222", lw=0.7)
    b2 = ax2.bar(x2 + bw / 2, new_vals, width=bw, label=f"New Errors R→W (n={new_err['n_wrong']})", color="#7570b3", edgecolor="#222222", lw=0.7)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.6,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(categories)
    ax2.set_ylim(0, max(all_vals + new_vals, default=10) + 6)
    ax2.set_ylabel("Share of Wrong Answers (%)")
    ax2.set_title("Wrong Answers Built from the Distractor Number")
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_paired_flip_chart(
    by_type_df: pd.DataFrame, metrics: dict[str, Any], out_path: Path
) -> None:
    """Figure 4: Paired outcomes (stayed right, right->wrong, wrong->right, stayed wrong)."""
    paired = metrics["paired"]["distracted_vs_baseline"]
    outcome_keys = ["stayed_right", "right_to_wrong", "wrong_to_right", "stayed_wrong"]
    outcome_labels = ["Stayed Right", "Right → Wrong", "Wrong → Right", "Stayed Wrong"]
    colors = [PALETTE[k] for k in outcome_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    counts = [paired[k] for k in outcome_keys]
    total = paired["n_pairs"]
    bars = ax1.bar(outcome_labels, counts, color=colors, edgecolor="#222222", lw=0.8, width=0.58)
    for bar, cnt in zip(bars, counts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + 2.0,
            f"{cnt}\n({cnt / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax1.set_ylim(0, max(counts) * 1.25)
    ax1.set_ylabel("Paired Variants (out of 240)")
    ax1.set_title(f"Overall Paired Outcomes (McNemar {_format_p(paired['mcnemar_p'])})")
    ax1.tick_params(axis="x", rotation=12)

    cells = by_type_df[
        (by_type_df["condition"] == "distracted") & (by_type_df["group_type"] == "cell")
    ].copy()
    cells["cell_label"] = cells["number_label"] + " × " + cells["sentence_label"]
    y_pos = np.arange(len(cells))
    lefts = np.zeros(len(cells))

    for k, lbl, col in zip(outcome_keys, outcome_labels, colors):
        shares = (cells[k] / cells["n"] * 100.0).to_numpy()
        ax2.barh(y_pos, shares, left=lefts, color=col, edgecolor="#222222", lw=0.6, height=0.58, label=lbl)
        for idx, (sh, lft) in enumerate(zip(shares, lefts)):
            if sh >= 9.0:
                ax2.text(lft + sh / 2.0, idx, f"{sh:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        lefts += shares

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cells["cell_label"])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of 60 Paired Problems (%)")
    ax2.set_title("Paired Outcomes by Distractor Cell")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_mitigation_test(metrics: dict[str, Any], out_path: Path) -> None:
    """Figure 5: Accuracy across baseline, distracted, and mitigated instruction."""
    if "mitigated" not in metrics["conditions"]:
        raise ValueError("Mitigated results missing from metrics.json; cannot plot mitigation chart.")

    base = metrics["conditions"]["baseline"]
    dist = metrics["conditions"]["distracted"]
    mit = metrics["conditions"]["mitigated"]
    mit_vs_dist = metrics["paired"]["mitigated_vs_distracted"]

    labels = [
        f"Original\n(n={base['n']})",
        f"Distracted\n(n={dist['n']})",
        f"Distracted + Ignore\nInstruction (n={mit['n']})",
    ]
    conds = [base, dist, mit]
    accs = [c["accuracy"] * 100.0 for c in conds]
    yerr_lo = [(c["accuracy"] - c["ci_low"]) * 100.0 for c in conds]
    yerr_hi = [(c["ci_high"] - c["accuracy"]) * 100.0 for c in conds]
    colors = [PALETTE["baseline"], PALETTE["distracted"], PALETTE["mitigated"]]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.bar(
        labels,
        accs,
        yerr=[yerr_lo, yerr_hi],
        capsize=6,
        width=0.52,
        color=colors,
        edgecolor="#222222",
        linewidth=0.8,
    )
    for bar, acc, hi in zip(bars, accs, yerr_hi):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            acc + hi + 2.2,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    gain_pp = (mit["accuracy"] - dist["accuracy"]) * 100.0
    y_br = max(dist["ci_high"], mit["ci_high"]) * 100.0 + 11.0
    ax.plot([1, 1, 2, 2], [y_br - 2.5, y_br, y_br, y_br - 2.5], color="#333333", lw=1.2)
    ax.text(
        1.5,
        y_br + 1.5,
        f"{gain_pp:+.1f} pp (McNemar {_format_p(mit_vs_dist['mcnemar_p'])})",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Mitigation Test: Adding 'Ignore Any Information Not Needed'")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_predicted_vs_true(records_by_cond: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    """Figure 6: Log-scale scatter of predicted vs true numeric answers by condition."""
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    excluded = 0
    min_pos, max_pos = float("inf"), 0.0

    markers = {"baseline": "o", "distracted": "X", "mitigated": "^"}
    labels = {"baseline": "Original", "distracted": "Distracted", "mitigated": "Mitigated"}

    for cond, recs in records_by_cond.items():
        xs, ys = [], []
        for r in recs:
            pred = r.get("predicted_value")
            gt = float(str(r["ground_truth"]).replace(",", ""))
            if pred is None or pred <= 0 or gt <= 0:
                excluded += 1
                continue
            xs.append(gt)
            ys.append(float(pred))
            min_pos = min(min_pos, gt, float(pred))
            max_pos = max(max_pos, gt, float(pred))
        if xs:
            ax.scatter(
                xs,
                ys,
                alpha=0.55 if cond != "baseline" else 0.78,
                s=38 if cond == "baseline" else 30,
                marker=markers[cond],
                color=PALETTE[cond],
                label=f"{labels[cond]} (n={len(xs)})",
                edgecolors="none",
            )

    if min_pos < max_pos:
        lo = min_pos * 0.7
        hi = max_pos * 1.4
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#222222", linewidth=1.1, label="y = x (exact)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Ground Truth Answer (log scale)")
    ax.set_ylabel("Model Predicted Answer (log scale)")
    title = "Predicted vs. True Answers Across Conditions (Log Scale)"
    if excluded > 0:
        title += f"\n({excluded} non-positive or unparsed predictions omitted)"
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_answer_length(
    records_by_cond: dict[str, list[dict[str, Any]]],
    max_new_tokens: int,
    out_path: Path,
) -> None:
    """Figure 7: Output token length distribution across conditions."""
    rows = []
    label_map = {"baseline": "Original", "distracted": "Distracted", "mitigated": "Mitigated"}
    order = [label_map[c] for c in ("baseline", "distracted", "mitigated") if c in records_by_cond]
    palette = {label_map[c]: PALETTE[c] for c in records_by_cond}

    for cond, recs in records_by_cond.items():
        for r in recs:
            rows.append(
                {
                    "condition": label_map[cond],
                    "output_tokens": int(r["output_tokens"]),
                }
            )
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    grouped = [df[df["condition"] == lbl]["output_tokens"].to_numpy() for lbl in order]
    bp = ax.boxplot(
        grouped,
        positions=np.arange(len(order)),
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        orientation="vertical",
        medianprops={"color": "#111111", "linewidth": 1.6},
        boxprops={"linewidth": 1.0, "edgecolor": "#222222"},
        whiskerprops={"color": "#333333", "linewidth": 1.0},
        capprops={"color": "#333333", "linewidth": 1.0},
    )
    for patch, cond_label in zip(bp["boxes"], order):
        patch.set_facecolor(palette[cond_label])
        patch.set_alpha(0.82)

    sns.stripplot(
        data=df,
        x="condition",
        y="output_tokens",
        order=order,
        color="#222222",
        alpha=0.28,
        size=3.2,
        jitter=0.18,
        ax=ax,
    )
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([f"{lbl}\n(n={int((df['condition'] == lbl).sum())})" for lbl in order])
    ax.axhline(
        max_new_tokens,
        color="#b2182b",
        linestyle="--",
        linewidth=1.2,
        label=f"Token cap ({max_new_tokens})",
    )

    for idx, cond_label in enumerate(order):
        sub = df[df["condition"] == cond_label]["output_tokens"]
        trunc_pct = (sub >= max_new_tokens).mean() * 100.0
        ax.text(
            idx,
            max_new_tokens + 7,
            f"mean={sub.mean():.1f}\nmed={sub.median():.0f} | cap={trunc_pct:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_ylim(0, max_new_tokens + 42)
    ax.set_xlabel("")
    ax.set_ylabel("Response Length (Output Tokens)")
    ax.set_title("Model Response Length by Condition")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _select_example_pair(
    baseline_recs: list[dict[str, Any]],
    distracted_recs: list[dict[str, Any]],
    errors_df: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Choose a clear baseline-correct, distracted-wrong example that borrows the distractor."""
    base_by_id = {r["base_id"]: r for r in baseline_recs}
    dist_by_qid = {r["question_id"]: r for r in distracted_recs}

    candidates = errors_df[
        (errors_df["condition"] == "distracted")
        & (errors_df["paired_outcome"] == "right_to_wrong")
        & (errors_df["uses_distractor"] == True)  # noqa: E712
    ]
    for qid in candidates["question_id"]:
        d_rec = dist_by_qid[qid]
        b_rec = base_by_id[d_rec["base_id"]]
        if not d_rec["raw_output"].strip().endswith("=") and int(d_rec["output_tokens"]) < 256:
            return b_rec, d_rec

    if not candidates.empty:
        qid = str(candidates.iloc[0]["question_id"])
        d_rec = dist_by_qid[qid]
        return base_by_id[d_rec["base_id"]], d_rec

    # Fallback: first right_to_wrong pair.
    for d_rec in distracted_recs:
        b_rec = base_by_id[d_rec["base_id"]]
        if b_rec["is_correct"] and not d_rec["is_correct"]:
            return b_rec, d_rec
    return baseline_recs[0], distracted_recs[0]


def plot_example_card(
    baseline_recs: list[dict[str, Any]],
    distracted_recs: list[dict[str, Any]],
    errors_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 8: Qualitative example card showing original vs distracted outputs."""
    b_rec, d_rec = _select_example_pair(baseline_recs, distracted_recs, errors_df)

    orig_q = b_rec["question_text"].strip()
    dist_q = d_rec["question_text"].strip()
    orig_tail = " ".join(b_rec["raw_output"].strip().splitlines()[-6:])
    dist_tail = " ".join(d_rec["raw_output"].strip().splitlines()[-6:])

    def _wrap(s: str, width: int = 86) -> str:
        return "\n".join(textwrap.wrap(s, width=width))

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    ax.axis("off")

    ax.text(
        0.02,
        0.96,
        f"Qualitative Example ({d_rec['question_id']} | True Answer: {b_rec['ground_truth']} | "
        f"Distractor Number: {d_rec['distractor_number']})",
        fontsize=12,
        fontweight="bold",
        va="top",
        transform=ax.transAxes,
    )

    box_specs = [
        (
            0.70,
            0.19,
            "#edf2f7",
            "#2b6cb0",
            f"Original Question ({b_rec['question_id']}):",
            _wrap(orig_q, 92),
        ),
        (
            0.47,
            0.20,
            "#fff5f0",
            "#d95f02",
            f"Distracted Question ({d_rec['number_label']}, {d_rec['sentence_label']}, {d_rec['role_label']}):",
            _wrap(dist_q, 92),
        ),
        (
            0.24,
            0.19,
            "#e6fffa",
            "#1b9e77",
            f"Model on Original → Predicted: {b_rec['predicted_raw']} (Correct)",
            _wrap(orig_tail[-260:], 92),
        ),
        (
            0.02,
            0.19,
            "#fff0f6",
            "#c53030",
            f"Model on Distracted → Predicted: {d_rec['predicted_raw']} (Wrong)",
            _wrap(dist_tail[-260:], 92),
        ),
    ]

    for y, h, fc, ec, heading, body in box_specs:
        rect = matplotlib.patches.FancyBboxPatch(
            (0.02, y),
            0.96,
            h,
            boxstyle="round,pad=0.012",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.3,
            transform=ax.transAxes,
        )
        ax.add_patch(rect)
        ax.text(
            0.035,
            y + h - 0.02,
            heading,
            fontsize=9.8,
            fontweight="bold",
            color=ec,
            va="top",
            parse_math=False,
            transform=ax.transAxes,
        )
        ax.text(
            0.035,
            y + h - 0.065,
            body,
            fontsize=8.8,
            color="#1a202c",
            va="top",
            parse_math=False,
            transform=ax.transAxes,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(config: dict[str, Any]) -> list[Path]:
    """Generate all Part A figures into figures/ at 300 dpi."""
    _configure_style()
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    with resolve_path(config["paths"]["metrics_json"]).open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    by_type_df = pd.read_csv(resolve_path(config["paths"]["by_type_csv"]))
    errors_df = pd.read_csv(resolve_path(config["paths"]["errors_csv"]), keep_default_na=False)

    baseline_recs = load_jsonl(resolve_path(config["paths"]["raw_baseline_jsonl"]))
    distracted_recs = load_jsonl(resolve_path(config["paths"]["raw_distracted_jsonl"]))
    records_by_cond: dict[str, list[dict[str, Any]]] = {
        "baseline": baseline_recs,
        "distracted": distracted_recs,
    }
    mitigated_path = resolve_path(config["paths"]["raw_mitigated_jsonl"])
    if mitigated_path.exists():
        records_by_cond["mitigated"] = load_jsonl(mitigated_path)

    outputs: list[Path] = []
    p1 = fig_dir / "01_accuracy_original_vs_distracted.png"
    plot_accuracy_original_vs_distracted(metrics, p1)
    outputs.append(p1)

    p2 = fig_dir / "02_drop_by_distractor_type.png"
    plot_drop_by_distractor_type(by_type_df, metrics, p2)
    outputs.append(p2)

    p3 = fig_dir / "03_error_direction.png"
    plot_error_direction(metrics, p3)
    outputs.append(p3)

    p4 = fig_dir / "04_paired_flip_chart.png"
    plot_paired_flip_chart(by_type_df, metrics, p4)
    outputs.append(p4)

    if "mitigated" in metrics["conditions"]:
        p5 = fig_dir / "05_mitigation_test.png"
        plot_mitigation_test(metrics, p5)
        outputs.append(p5)

    p6 = fig_dir / "06_predicted_vs_true.png"
    plot_predicted_vs_true(records_by_cond, p6)
    outputs.append(p6)

    p7 = fig_dir / "07_answer_length.png"
    plot_answer_length(records_by_cond, int(config["model"]["max_new_tokens"]), p7)
    outputs.append(p7)

    p8 = fig_dir / "08_example_card.png"
    plot_example_card(baseline_recs, distracted_recs, errors_df, p8)
    outputs.append(p8)

    return outputs


def main() -> None:
    """CLI entry point to render all Part A 300-dpi analysis figures."""
    parser = argparse.ArgumentParser(description="Generate all 300-dpi experiment figures.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML.")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = generate_all_figures(config)
    for path in paths:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
