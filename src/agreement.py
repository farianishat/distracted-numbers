"""Part B: Rewording agreement and final-answer log-probability confidence signals."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

from src.config import load_config, resolve_path, set_seed
from src.data import load_sample
from src.metrics import bootstrap_accuracy_ci, compute_paired_stats, load_jsonl
from src.model import LocalLLMRunner
from src.parse import answers_match, extract_numbers, parse_answer
from src.run import append_cache_record, load_cache, write_jsonl

WORD_NUMBER_PATTERN = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|"
    r"half|quarter|double|twice|triple|dozen)\b",
    flags=re.IGNORECASE,
)

# Strictly meaning-preserving, grammar-safe lexical substitutions (whole-word).
SAFE_LEXICAL_SWAPS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\baltogether\b"), "in total"),
    (re.compile(r"\bin all\b"), "in total"),
    (re.compile(r"\bbought\b"), "purchased"),
    (re.compile(r"\bBought\b"), "Purchased"),
    (re.compile(r"\bfor free\b"), "at no cost"),
]


def split_sentences(text: str) -> list[str]:
    """Split a math word problem into sentences without breaking honorifics or decimals."""
    protected = re.sub(r"\b(Mr|Mrs|Ms|Dr)\.\s+", r"\1<DOT> ", text.strip())
    parts = re.split(r"(?<=[.!?])\s+", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _apply_safe_swaps(text: str) -> str:
    out = text
    for pattern, repl in SAFE_LEXICAL_SWAPS:
        out = pattern.sub(repl, out)
    return out


def _extract_word_numbers(text: str) -> list[str]:
    return [m.lower() for m in WORD_NUMBER_PATTERN.findall(text)]


def verify_numbers_preserved(original: str, reworded: str) -> bool:
    """Return True iff digit tokens and number-word multisets match between original and reworded."""
    orig_nums = Counter(extract_numbers(original))
    rew_nums = Counter(extract_numbers(reworded))
    if orig_nums != rew_nums:
        return False
    orig_words = Counter(_extract_word_numbers(original))
    rew_words = Counter(_extract_word_numbers(reworded))
    return orig_words == rew_words


def make_two_rewordings(question_text: str) -> tuple[str, str]:
    """Create 2 deterministic, meaning- and number-preserving rewordings."""
    sents = split_sentences(question_text)
    if len(sents) < 2:
        r1 = f"Consider the following math problem:\n{_apply_safe_swaps(question_text)}"
        r2 = f"Solve this math problem:\n{question_text}"
        return r1, r2

    context_sents = sents[:-1]
    final_q = sents[-1]

    swapped_context = " ".join(_apply_safe_swaps(s) for s in context_sents)
    swapped_q = _apply_safe_swaps(final_q)
    r1 = (
        f"Consider the following scenario:\n{swapped_context}\n"
        f"Based on the information given above, {swapped_q[0].lower() + swapped_q[1:] if swapped_q else swapped_q}"
    )
    if final_q and final_q[0].isupper() and not final_q.startswith(("I ", "I'")):
        # Preserve proper nouns at the start of final_q when uncertain by keeping original case.
        first_word = swapped_q.split()[0] if swapped_q.split() else ""
        if first_word.lower() not in {"how", "what", "calculate", "find", "determine", "if"}:
            r1 = (
                f"Consider the following scenario:\n{swapped_context}\n"
                f"Based on the information given above, answer this question: {swapped_q}"
            )

    facts_block = "\n".join(f"- {s}" for s in context_sents)
    r2 = f"Question to solve: {final_q}\n\nGiven facts:\n{facts_block}"
    return r1, r2


def generate_rewordings_df(sample_df: pd.DataFrame) -> pd.DataFrame:
    """Build and verify data/rewordings.csv rows (2 rewordings per sample question)."""
    rows: list[dict[str, Any]] = []
    for row in sample_df.itertuples(index=False):
        r1, r2 = make_two_rewordings(row.question_text)
        for idx, rew_text in enumerate((r1, r2), start=1):
            preserved = verify_numbers_preserved(row.question_text, rew_text)
            if not preserved:
                raise ValueError(
                    f"Number check failed for {row.question_id} rewording_{idx}: "
                    f"orig={extract_numbers(row.question_text)} vs rew={extract_numbers(rew_text)}"
                )
            rows.append(
                {
                    "question_id": row.question_id,
                    "rewording_id": f"rewording_{idx}",
                    "base_id": row.base_id,
                    "is_distracted": bool(row.is_distracted),
                    "number_label": row.number_label,
                    "sentence_label": row.sentence_label,
                    "original_question_text": row.question_text,
                    "reworded_text": rew_text,
                    "answer": row.answer,
                    "numbers_preserved": preserved,
                }
            )
    return pd.DataFrame(rows)


def prepare_rewordings(config: dict[str, Any]) -> pd.DataFrame:
    """Create and save data/rewordings.csv from data/sample.csv."""
    sample_df = load_sample(resolve_path(config["paths"]["sample_csv"]))
    rew_df = generate_rewordings_df(sample_df)
    rew_path = resolve_path("data/rewordings.csv")
    rew_path.parent.mkdir(parents=True, exist_ok=True)
    rew_df.to_csv(rew_path, index=False)
    return rew_df


def load_rewordings(path: Path) -> pd.DataFrame:
    """Load data/rewordings.csv preserving string dtypes."""
    df = pd.read_csv(
        path,
        dtype={
            "question_id": str,
            "rewording_id": str,
            "base_id": str,
            "number_label": str,
            "sentence_label": str,
            "original_question_text": str,
            "reworded_text": str,
            "answer": str,
        },
        keep_default_na=False,
    )
    df["is_distracted"] = df["is_distracted"].astype(bool)
    df["numbers_preserved"] = df["numbers_preserved"].astype(bool)
    return df


def run_rewording_generations(
    config: dict[str, Any],
    rew_df: pd.DataFrame,
    runner: LocalLLMRunner | None = None,
    batch_size_override: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], LocalLLMRunner | None]:
    """Run cached inference on rewording_1 and rewording_2."""
    cache_path = resolve_path(config["paths"]["cache_jsonl"])
    cache = load_cache(cache_path)

    prompt_cfg = config["prompt"]
    instruction = prompt_cfg["instruction"]
    system_message = prompt_cfg["system_message"]
    batch_size = max(
        1,
        int(batch_size_override or config.get("model", {}).get("batch_size", 1)),
    )

    outputs_by_rew: dict[str, list[dict[str, Any]]] = {}
    for rew_id in ("rewording_1", "rewording_2"):
        sub = rew_df[rew_df["rewording_id"] == rew_id]
        rows = list(sub.itertuples(index=False))
        uncached = [r for r in rows if (rew_id, r.question_id) not in cache]
        cache_hits = len(rows) - len(uncached)

        if uncached:
            if runner is None:
                runner = LocalLLMRunner(config)
            sorted_uncached = sorted(uncached, key=lambda r: len(r.reworded_text))
            pbar = tqdm(total=len(sorted_uncached), desc=f"run:{rew_id}")
            for start in range(0, len(sorted_uncached), batch_size):
                batch_rows = sorted_uncached[start : start + batch_size]
                generations = runner.generate_batch(
                    questions=[r.reworded_text for r in batch_rows],
                    instruction=instruction,
                    system_message=system_message,
                    extra_instruction=None,
                )
                for row, gen in zip(batch_rows, generations):
                    parsed = parse_answer(gen["raw_output"])
                    is_correct = answers_match(parsed["predicted_value"], row.answer)
                    rec = {
                        "condition": rew_id,
                        "question_id": row.question_id,
                        "base_id": row.base_id,
                        "is_distracted": bool(row.is_distracted),
                        "number_label": row.number_label,
                        "sentence_label": row.sentence_label,
                        "question_text": row.reworded_text,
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
                    append_cache_record(cache_path, rec)
                    cache[(rew_id, row.question_id)] = rec
                pbar.update(len(batch_rows))
            pbar.close()

        recs = [dict(cache[(rew_id, r.question_id)]) for r in rows]
        out_path = resolve_path(f"results/raw_{rew_id}.jsonl")
        write_jsonl(out_path, recs)
        n_ok = sum(1 for r in recs if r["is_correct"])
        print(f"[{rew_id}] total={len(recs)} cached={cache_hits} correct={n_ok}/{len(recs)} ({n_ok/len(recs):.1%})")
        outputs_by_rew[rew_id] = recs

    return outputs_by_rew, runner


def score_original_confidences(
    config: dict[str, Any],
    orig_records: list[dict[str, Any]],
    runner: LocalLLMRunner | None = None,
    batch_size_override: int | None = None,
) -> tuple[dict[str, dict[str, Any]], LocalLLMRunner | None]:
    """Compute and cache mean token log-probability confidence for original-wording answers."""
    conf_cache_path = resolve_path("results/b_confidence_cache.jsonl")
    conf_cache = load_cache(conf_cache_path)

    uncached = [
        r for r in orig_records if (r["condition"], r["question_id"]) not in conf_cache
    ]
    batch_size = max(
        1,
        int(batch_size_override or config.get("model", {}).get("batch_size", 1)),
    )
    prompt_cfg = config["prompt"]
    instruction = prompt_cfg["instruction"]
    system_message = prompt_cfg["system_message"]

    if uncached:
        if runner is None:
            runner = LocalLLMRunner(config)
        sorted_uncached = sorted(
            uncached, key=lambda r: len(r["question_text"]) + len(r["raw_output"])
        )
        pbar = tqdm(total=len(sorted_uncached), desc="score:confidence")
        for start in range(0, len(sorted_uncached), batch_size):
            batch = sorted_uncached[start : start + batch_size]
            scored = runner.score_answer_logprobs_batch(
                items=[(r["question_text"], r["raw_output"], None) for r in batch],
                instruction=instruction,
                system_message=system_message,
            )
            for r, s in zip(batch, scored):
                rec = {
                    "condition": r["condition"],
                    "question_id": r["question_id"],
                    "mean_answer_logprob": s["mean_answer_logprob"],
                    "confidence": s["confidence"],
                    "n_answer_tokens": s["n_answer_tokens"],
                }
                append_cache_record(conf_cache_path, rec)
                conf_cache[(r["condition"], r["question_id"])] = rec
            pbar.update(len(batch))
        pbar.close()

    by_qid = {
        r["question_id"]: dict(conf_cache[(r["condition"], r["question_id"])])
        for r in orig_records
    }
    return by_qid, runner


def compute_majority_vote(
    values: list[float | None], tol: float = 1e-6
) -> tuple[float | None, float, bool]:
    """Return (majority_value, agreement_share, is_tie) over 3 numeric predictions."""
    clusters: list[tuple[float, int]] = []
    for val in values:
        if val is None or not math.isfinite(val):
            continue
        matched = False
        for idx, (rep, cnt) in enumerate(clusters):
            if abs(val - rep) <= tol:
                clusters[idx] = (rep, cnt + 1)
                matched = True
                break
        if not matched:
            clusters.append((float(val), 1))

    if not clusters:
        return None, 0.0, True

    clusters.sort(key=lambda x: x[1], reverse=True)
    top_val, top_cnt = clusters[0]
    n_total = len(values)
    agreement = top_cnt / n_total
    is_tie = len(clusters) > 1 and clusters[1][1] == top_cnt
    if is_tie:
        # Tie-break deterministically to the original wording (index 0) when valid.
        for val in values:
            if val is not None and math.isfinite(val):
                return float(val), agreement, True
    return top_val, agreement, False


def compute_auroc_with_ci(
    y_wrong: np.ndarray,
    risk_score: np.ndarray,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute AUROC for predicting wrong answers (y_wrong=1) and bootstrap 95% CI."""
    if len(np.unique(y_wrong)) < 2:
        return {"auroc": None, "ci_low": None, "ci_high": None, "n": int(len(y_wrong))}

    auc = float(roc_auc_score(y_wrong, risk_score))
    rng = np.random.default_rng(seed)
    n = len(y_wrong)
    boot_aucs: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_b = y_wrong[idx]
        if len(np.unique(y_b)) < 2:
            continue
        boot_aucs.append(float(roc_auc_score(y_b, risk_score[idx])))

    alpha = 1.0 - ci_level
    if boot_aucs:
        ci_lo = float(np.quantile(boot_aucs, alpha / 2.0))
        ci_hi = float(np.quantile(boot_aucs, 1.0 - alpha / 2.0))
    else:
        ci_lo, ci_hi = auc, auc
    return {"auroc": auc, "ci_low": ci_lo, "ci_high": ci_hi, "n": int(n)}


def evaluate_part_b(
    config: dict[str, Any],
    orig_records: list[dict[str, Any]],
    rew1_records: list[dict[str, Any]],
    rew2_records: list[dict[str, Any]],
    conf_by_qid: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute Part B metrics, per-question table, and save JSON/CSV outputs."""
    seed = int(config["seed"])
    n_bootstrap = int(config["evaluation"]["n_bootstrap"])
    ci_level = float(config["evaluation"]["ci_level"])

    r1_map = {r["question_id"]: r for r in rew1_records}
    r2_map = {r["question_id"]: r for r in rew2_records}

    per_q_rows: list[dict[str, Any]] = []
    for orig in orig_records:
        qid = orig["question_id"]
        r1 = r1_map[qid]
        r2 = r2_map[qid]
        conf_info = conf_by_qid[qid]

        v0 = orig["predicted_value"]
        v1 = r1["predicted_value"]
        v2 = r2["predicted_value"]
        maj_val, agreement, is_tie = compute_majority_vote([v0, v1, v2])
        maj_correct = answers_match(maj_val, orig["ground_truth"])

        per_q_rows.append(
            {
                "question_id": qid,
                "base_id": orig["base_id"],
                "is_distracted": bool(orig["is_distracted"]),
                "number_label": orig["number_label"],
                "sentence_label": orig["sentence_label"],
                "ground_truth": orig["ground_truth"],
                "pred_orig": v0,
                "pred_rew1": v1,
                "pred_rew2": v2,
                "single_correct": bool(orig["is_correct"]),
                "rew1_correct": bool(r1["is_correct"]),
                "rew2_correct": bool(r2["is_correct"]),
                "majority_answer": maj_val,
                "majority_correct": bool(maj_correct),
                "agreement": agreement,
                "is_tie": is_tie,
                "mean_answer_logprob": conf_info["mean_answer_logprob"],
                "confidence": float(conf_info["confidence"]),
                "n_answer_tokens": int(conf_info["n_answer_tokens"]),
            }
        )

    df = pd.DataFrame(per_q_rows)

    def _subset_metrics(sub: pd.DataFrame) -> dict[str, Any]:
        s_flags = sub["single_correct"].tolist()
        m_flags = sub["majority_correct"].tolist()
        s_acc, s_lo, s_hi = bootstrap_accuracy_ci(s_flags, n_bootstrap, ci_level, seed)
        m_acc, m_lo, m_hi = bootstrap_accuracy_ci(m_flags, n_bootstrap, ci_level, seed)
        paired = compute_paired_stats(s_flags, m_flags)

        y_wrong = (1 - sub["single_correct"].astype(int)).to_numpy()
        conf_risk = (1.0 - sub["confidence"].astype(float)).to_numpy()
        agree_risk = (1.0 - sub["agreement"].astype(float)).to_numpy()

        return {
            "n": int(len(sub)),
            "single_correct": int(sub["single_correct"].sum()),
            "single_accuracy": s_acc,
            "single_ci_low": s_lo,
            "single_ci_high": s_hi,
            "majority_correct": int(sub["majority_correct"].sum()),
            "majority_accuracy": m_acc,
            "majority_ci_low": m_lo,
            "majority_ci_high": m_hi,
            "accuracy_gain_majority": m_acc - s_acc,
            "majority_vs_single_paired": paired,
            "mean_confidence_correct": float(sub[sub["single_correct"]]["confidence"].mean())
            if sub["single_correct"].any()
            else None,
            "mean_confidence_wrong": float(sub[~sub["single_correct"]]["confidence"].mean())
            if (~sub["single_correct"]).any()
            else None,
            "mean_agreement_correct": float(sub[sub["single_correct"]]["agreement"].mean())
            if sub["single_correct"].any()
            else None,
            "mean_agreement_wrong": float(sub[~sub["single_correct"]]["agreement"].mean())
            if (~sub["single_correct"]).any()
            else None,
            "auroc_confidence": compute_auroc_with_ci(
                y_wrong, conf_risk, n_bootstrap, ci_level, seed
            ),
            "auroc_agreement": compute_auroc_with_ci(
                y_wrong, agree_risk, n_bootstrap, ci_level, seed
            ),
        }

    b_metrics = {
        "config": {
            "seed": seed,
            "model_name": config["model"]["name"],
            "n_bootstrap": n_bootstrap,
            "ci_level": ci_level,
        },
        "overall": _subset_metrics(df),
        "original": _subset_metrics(df[~df["is_distracted"]]),
        "distracted": _subset_metrics(df[df["is_distracted"]]),
    }

    metrics_path = resolve_path("results/b_metrics.json")
    per_q_path = resolve_path("results/b_per_question.csv")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(b_metrics, f, indent=2)
    df.to_csv(per_q_path, index=False)
    return b_metrics, df


def generate_part_b_figures(
    b_metrics: dict[str, Any], df: pd.DataFrame, fig_dir: Path
) -> list[Path]:
    """Generate the three 300-dpi Part B figures."""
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
    fig_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    # 1. ROC curves for both signals (Overall, Original, Distracted)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    subsets = [
        ("overall", "All Questions", df),
        ("original", "Original", df[~df["is_distracted"]]),
        ("distracted", "Distracted", df[df["is_distracted"]]),
    ]
    for idx, (key, title, sub) in enumerate(subsets):
        ax = axes[idx]
        y_wrong = (1 - sub["single_correct"].astype(int)).to_numpy()
        if len(np.unique(y_wrong)) >= 2:
            fpr_c, tpr_c, _ = roc_curve(y_wrong, 1.0 - sub["confidence"].to_numpy())
            fpr_a, tpr_a, _ = roc_curve(y_wrong, 1.0 - sub["agreement"].to_numpy())
            auc_c = b_metrics[key]["auroc_confidence"]["auroc"]
            auc_a = b_metrics[key]["auroc_agreement"]["auroc"]
            ax.plot(fpr_c, tpr_c, lw=2.0, color="#2b6cb0", label=f"1 − Confidence (AUROC={auc_c:.3f})")
            ax.plot(fpr_a, tpr_a, lw=2.0, color="#d95f02", label=f"1 − Agreement (AUROC={auc_a:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", lw=1.0, label="Chance (0.500)")
        ax.set_title(f"{title} (n={len(sub)})")
        ax.set_xlabel("False Positive Rate")
        if idx == 0:
            ax.set_ylabel("True Positive Rate (Wrong Caught)")
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle("Predicting Wrong Answers: ROC Curves for Confidence & Agreement", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    p_roc = fig_dir / "09_b_roc_curves.png"
    fig.savefig(p_roc, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs.append(p_roc)

    # 2. Single vs Majority Vote Accuracy
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    groups = [("overall", "All\n(n=300)"), ("original", "Original\n(n=60)"), ("distracted", "Distracted\n(n=240)")]
    x = np.arange(len(groups))
    bw = 0.34
    s_accs = [b_metrics[k]["single_accuracy"] * 100.0 for k, _ in groups]
    m_accs = [b_metrics[k]["majority_accuracy"] * 100.0 for k, _ in groups]
    s_err_lo = [(b_metrics[k]["single_accuracy"] - b_metrics[k]["single_ci_low"]) * 100.0 for k, _ in groups]
    s_err_hi = [(b_metrics[k]["single_ci_high"] - b_metrics[k]["single_accuracy"]) * 100.0 for k, _ in groups]
    m_err_lo = [(b_metrics[k]["majority_accuracy"] - b_metrics[k]["majority_ci_low"]) * 100.0 for k, _ in groups]
    m_err_hi = [(b_metrics[k]["majority_ci_high"] - b_metrics[k]["majority_accuracy"]) * 100.0 for k, _ in groups]

    b1 = ax.bar(x - bw / 2, s_accs, yerr=[s_err_lo, s_err_hi], capsize=5, width=bw, label="Single Answer", color="#2b6cb0", edgecolor="#222222", lw=0.8)
    b2 = ax.bar(x + bw / 2, m_accs, yerr=[m_err_lo, m_err_hi], capsize=5, width=bw, label="Majority Vote (3 wordings)", color="#1b9e77", edgecolor="#222222", lw=0.8)

    for bars, errs_hi in ((b1, s_err_hi), (b2, m_err_hi)):
        for bar, hi in zip(bars, errs_hi):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + hi + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in groups])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Single-Wording Accuracy vs. 3-Wording Majority Vote (95% CI)")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    p_acc = fig_dir / "10_b_accuracy_single_vs_majority.png"
    fig.savefig(p_acc, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs.append(p_acc)

    # 3. Agreement Histogram split by Correct vs Wrong
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bins = [0.0, 1 / 3, 2 / 3, 1.0]
    bin_labels = ["0/3\n(Unparsed)", "1/3\n(All Differ)", "2/3\n(Majority)", "3/3\n(Unanimous)"]
    corr_counts = [
        int(((df["single_correct"]) & (df["agreement"] < 0.1)).sum()),
        int(((df["single_correct"]) & (df["agreement"] >= 0.1) & (df["agreement"] < 0.5)).sum()),
        int(((df["single_correct"]) & (df["agreement"] >= 0.5) & (df["agreement"] < 0.9)).sum()),
        int(((df["single_correct"]) & (df["agreement"] >= 0.9)).sum()),
    ]
    wrong_counts = [
        int(((~df["single_correct"]) & (df["agreement"] < 0.1)).sum()),
        int(((~df["single_correct"]) & (df["agreement"] >= 0.1) & (df["agreement"] < 0.5)).sum()),
        int(((~df["single_correct"]) & (df["agreement"] >= 0.5) & (df["agreement"] < 0.9)).sum()),
        int(((~df["single_correct"]) & (df["agreement"] >= 0.9)).sum()),
    ]
    # Drop 0/3 bin if empty in both groups to keep the histogram clean.
    start_idx = 0 if (corr_counts[0] > 0 or wrong_counts[0] > 0) else 1
    xb = np.arange(len(bin_labels) - start_idx)
    bw = 0.36
    b_c = ax.bar(xb - bw / 2, corr_counts[start_idx:], width=bw, label=f"Single Answer Correct (n={int(df['single_correct'].sum())})", color="#1b9e77", edgecolor="#222222", lw=0.8)
    b_w = ax.bar(xb + bw / 2, wrong_counts[start_idx:], width=bw, label=f"Single Answer Wrong (n={int((~df['single_correct']).sum())})", color="#d95f02", edgecolor="#222222", lw=0.8)

    for bars in (b_c, b_w):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{int(h)}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(xb)
    ax.set_xticklabels(bin_labels[start_idx:])
    ax.set_ylim(0, max(corr_counts + wrong_counts) * 1.26)
    ax.set_ylabel("Number of Questions (out of 300)")
    ax.set_title("Rewording Agreement Distribution: Correct vs. Wrong Answers")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    p_hist = fig_dir / "11_b_agreement_histogram.png"
    fig.savefig(p_hist, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs.append(p_hist)

    return outputs


def run_part_b(config: dict[str, Any], batch_size_override: int | None = None) -> dict[str, Any]:
    """Execute full Part B pipeline: rewordings, cached inference, logprobs, metrics, figures."""
    set_seed(int(config["seed"]))
    rew_path = resolve_path("data/rewordings.csv")
    rew_df = load_rewordings(rew_path) if rew_path.exists() else prepare_rewordings(config)

    baseline_recs = load_jsonl(resolve_path(config["paths"]["raw_baseline_jsonl"]))
    distracted_recs = load_jsonl(resolve_path(config["paths"]["raw_distracted_jsonl"]))
    orig_records = baseline_recs + distracted_recs

    runner: LocalLLMRunner | None = None
    rew_outputs, runner = run_rewording_generations(
        config, rew_df, runner=runner, batch_size_override=batch_size_override
    )
    conf_by_qid, runner = score_original_confidences(
        config, orig_records, runner=runner, batch_size_override=batch_size_override
    )

    b_metrics, per_q_df = evaluate_part_b(
        config,
        orig_records,
        rew_outputs["rewording_1"],
        rew_outputs["rewording_2"],
        conf_by_qid,
    )
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    generate_part_b_figures(b_metrics, per_q_df, fig_dir)
    return b_metrics


def main() -> None:
    """CLI entry point to prepare rewordings or run the Part B agreement pipeline."""
    parser = argparse.ArgumentParser(description="Run Part B agreement and confidence pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional batch size override for CPU throughput.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only generate and verify data/rewordings.csv without running the model.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.prepare_only:
        rew_df = prepare_rewordings(config)
        print(f"Prepared {len(rew_df)} verified rewordings in data/rewordings.csv")
        return

    b_metrics = run_part_b(config, batch_size_override=args.batch_size)
    ov = b_metrics["overall"]
    print(
        f"Overall: single={ov['single_accuracy']:.1%} vs majority={ov['majority_accuracy']:.1%} "
        f"| AUROC(conf)={ov['auroc_confidence']['auroc']:.3f} "
        f"| AUROC(agree)={ov['auroc_agreement']['auroc']:.3f}"
    )


if __name__ == "__main__":
    main()
