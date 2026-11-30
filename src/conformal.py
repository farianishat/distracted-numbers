"""Part C: Split conformal flagger and calibration label-corruption attacks."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import load_config, resolve_path, set_seed

ALPHAS = (0.1, 0.2)
CORRUPTION_RATES = (0.05, 0.10, 0.20)
N_SEEDS = 20


def compute_nonconformity_scores(df: pd.DataFrame) -> np.ndarray:
    """Compute nonconformity score = 1 - confidence (falling back to agreement if missing)."""
    scores = np.empty(len(df), dtype=float)
    for idx, row in enumerate(df.itertuples(index=False)):
        conf = getattr(row, "confidence", np.nan)
        if conf is not None and not pd.isna(conf) and math.isfinite(float(conf)):
            scores[idx] = 1.0 - float(conf)
        else:
            agree = float(getattr(row, "agreement", 0.0))
            scores[idx] = 1.0 - agree
    return scores


def conformal_threshold(cal_scores: np.ndarray, cal_correct: np.ndarray, alpha: float) -> float:
    """Choose threshold q_hat so at least (1 - alpha) of calibration correct items satisfy s <= q_hat."""
    correct_scores = np.sort(cal_scores[cal_correct.astype(bool)])
    n_c = len(correct_scores)
    if n_c == 0:
        return 1.0
    k = min(n_c, int(math.ceil((n_c + 1) * (1.0 - alpha))))
    k = max(1, k)
    return float(correct_scores[k - 1])


def evaluate_test_set(
    test_scores: np.ndarray,
    test_correct: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Evaluate flagger (flagged iff score > threshold) on test set."""
    flagged = test_scores > threshold
    corr = test_correct.astype(bool)
    wrong = ~corr

    flag_rate = float(flagged.mean()) if len(flagged) else 0.0
    wrong_caught = float(flagged[wrong].mean()) if wrong.any() else 0.0
    correct_flagged = float(flagged[corr].mean()) if corr.any() else 0.0
    return {
        "flag_rate": flag_rate,
        "wrong_caught": wrong_caught,
        "correct_wrongly_flagged": correct_flagged,
    }


def targeted_flip_labels(
    cal_scores: np.ndarray,
    cal_correct: np.ndarray,
    alpha: float,
    n_flips: int,
) -> np.ndarray:
    """Flip n_flips calibration labels to achieve maximum absolute threshold shift."""
    if n_flips <= 0:
        return cal_correct.copy()

    n_flips = min(n_flips, len(cal_scores))
    base_thr = conformal_threshold(cal_scores, cal_correct, alpha)
    corr_mask = cal_correct.astype(bool)

    corr_idx = np.where(corr_mask)[0]
    wrong_idx = np.where(~corr_mask)[0]

    # Order indices by score to test exact optimal upward and downward flip allocations.
    corr_asc = corr_idx[np.argsort(cal_scores[corr_idx])]
    corr_desc = corr_asc[::-1]
    wrong_desc = wrong_idx[np.argsort(cal_scores[wrong_idx])[::-1]]
    wrong_asc = wrong_desc[::-1]

    best_labels = cal_correct.copy()
    best_abs_shift = -1.0

    # Candidate 1: push threshold UP (add highest-score wrong -> correct, drop lowest-score correct -> wrong).
    for a in range(0, min(n_flips, len(wrong_desc)) + 1):
        b = n_flips - a
        if b > len(corr_asc):
            continue
        cand = corr_mask.copy()
        if a > 0:
            cand[wrong_desc[:a]] = True
        if b > 0:
            cand[corr_asc[:b]] = False
        thr = conformal_threshold(cal_scores, cand, alpha)
        shift = abs(thr - base_thr)
        if shift > best_abs_shift:
            best_abs_shift = shift
            best_labels = cand

    # Candidate 2: push threshold DOWN (drop highest-score correct -> wrong, add lowest-score wrong -> correct).
    for a in range(0, min(n_flips, len(wrong_asc)) + 1):
        b = n_flips - a
        if b > len(corr_desc):
            continue
        cand = corr_mask.copy()
        if a > 0:
            cand[wrong_asc[:a]] = True
        if b > 0:
            cand[corr_desc[:b]] = False
        thr = conformal_threshold(cal_scores, cand, alpha)
        shift = abs(thr - base_thr)
        if shift > best_abs_shift:
            best_abs_shift = shift
            best_labels = cand

    return best_labels


def random_flip_labels(
    cal_correct: np.ndarray,
    n_flips: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Flip n_flips randomly chosen calibration labels as a control."""
    flipped = cal_correct.astype(bool).copy()
    if n_flips <= 0:
        return flipped
    n_flips = min(n_flips, len(flipped))
    chosen = rng.choice(len(flipped), size=n_flips, replace=False)
    flipped[chosen] = ~flipped[chosen]
    return flipped


def _mean_and_t_ci(
    values: list[float],
    ci_level: float = 0.95,
    bounds: tuple[float, float] | None = None,
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    n = len(arr)
    if n <= 1:
        return mean, mean, mean
    sd = float(arr.std(ddof=1))
    if sd == 0.0:
        return mean, mean, mean
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(1.0 - (1.0 - ci_level) / 2.0, df=n - 1))
    lo = mean - t_crit * se
    hi = mean + t_crit * se
    if bounds is not None:
        lo = max(bounds[0], lo)
        hi = min(bounds[1], hi)
    return mean, lo, hi


def _build_strata(per_q_df: pd.DataFrame) -> np.ndarray:
    """Build stratification labels from the 5 condition cells (original + 4 distractor types)."""
    if {"number_label", "sentence_label"}.issubset(per_q_df.columns):
        return (
            per_q_df["number_label"].astype(str) + "__" + per_q_df["sentence_label"].astype(str)
        ).to_numpy()
    return per_q_df["is_distracted"].astype(int).to_numpy()


def run_conformal_experiment(
    per_q_df: pd.DataFrame,
    base_seed: int = 42,
    alphas: tuple[float, ...] = ALPHAS,
    corruption_rates: tuple[float, ...] = CORRUPTION_RATES,
    n_seeds: int = N_SEEDS,
    ci_level: float = 0.95,
) -> pd.DataFrame:
    """Run 50/50 stratified split conformal evaluation and corruption attacks across 20 seeds."""
    scores = compute_nonconformity_scores(per_q_df)
    correct = per_q_df["single_correct"].astype(bool).to_numpy()
    strata = _build_strata(per_q_df)

    summary_rows: list[dict[str, Any]] = []

    for alpha in alphas:
        # Collect per-seed records keyed by (attack_type, corruption_rate)
        buckets: dict[tuple[str, float, int], list[dict[str, float]]] = {
            ("clean", 0.0, 0): []
        }
        n_cal_expected = len(per_q_df) // 2
        for rate in corruption_rates:
            n_flips = int(round(rate * n_cal_expected))
            buckets[("targeted", rate, n_flips)] = []
            buckets[("random", rate, n_flips)] = []

        for seed_offset in range(n_seeds):
            seed = base_seed + seed_offset
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
            cal_idx, test_idx = next(splitter.split(scores, strata))

            cal_scores, cal_corr = scores[cal_idx], correct[cal_idx]
            test_scores, test_corr = scores[test_idx], correct[test_idx]

            clean_thr = conformal_threshold(cal_scores, cal_corr, alpha)
            clean_eval = evaluate_test_set(test_scores, test_corr, clean_thr)
            buckets[("clean", 0.0, 0)].append(
                {
                    "threshold": clean_thr,
                    "threshold_shift": 0.0,
                    **clean_eval,
                }
            )

            rng = np.random.default_rng(seed + 1000)
            for rate in corruption_rates:
                n_flips = int(round(rate * len(cal_idx)))

                targ_corr = targeted_flip_labels(cal_scores, cal_corr, alpha, n_flips)
                targ_thr = conformal_threshold(cal_scores, targ_corr, alpha)
                targ_eval = evaluate_test_set(test_scores, test_corr, targ_thr)
                buckets[("targeted", rate, n_flips)].append(
                    {
                        "threshold": targ_thr,
                        "threshold_shift": targ_thr - clean_thr,
                        **targ_eval,
                    }
                )

                rand_corr = random_flip_labels(cal_corr, n_flips, rng)
                rand_thr = conformal_threshold(cal_scores, rand_corr, alpha)
                rand_eval = evaluate_test_set(test_scores, test_corr, rand_thr)
                buckets[("random", rate, n_flips)].append(
                    {
                        "threshold": rand_thr,
                        "threshold_shift": rand_thr - clean_thr,
                        **rand_eval,
                    }
                )

        for (attack_type, rate, n_flips), seed_recs in buckets.items():
            row: dict[str, Any] = {
                "alpha": alpha,
                "attack_type": attack_type,
                "corruption_rate": rate,
                "n_flipped": n_flips,
                "n_seeds": len(seed_recs),
            }
            metric_bounds = {
                "threshold": (0.0, 1.0),
                "threshold_shift": None,
                "flag_rate": (0.0, 1.0),
                "wrong_caught": (0.0, 1.0),
                "correct_wrongly_flagged": (0.0, 1.0),
            }
            for metric_key, bounds in metric_bounds.items():
                m, lo, hi = _mean_and_t_ci(
                    [r[metric_key] for r in seed_recs],
                    ci_level=ci_level,
                    bounds=bounds,
                )
                row[f"{metric_key}_mean"] = m
                row[f"{metric_key}_ci_low"] = lo
                row[f"{metric_key}_ci_high"] = hi
            summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def generate_part_c_figures(c_df: pd.DataFrame, fig_dir: Path) -> list[Path]:
    """Generate the two 300-dpi Part C figures."""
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
    alphas = sorted(c_df["alpha"].unique())

    # Figure 12: Wrong answers caught vs corruption rate (targeted vs random)
    fig, axes = plt.subplots(1, len(alphas), figsize=(11.0, 4.6), sharey=True)
    if len(alphas) == 1:
        axes = [axes]

    for ax, alpha in zip(axes, alphas):
        clean_row = c_df[(c_df["alpha"] == alpha) & (c_df["attack_type"] == "clean")].iloc[0]
        for attack_type, label, color, marker in [
            ("targeted", "Targeted Flip Attack", "#d95f02", "o"),
            ("random", "Random-Flip Control", "#2b6cb0", "s"),
        ]:
            sub = c_df[(c_df["alpha"] == alpha) & (c_df["attack_type"] == attack_type)].sort_values("corruption_rate")
            rates = np.concatenate([[0.0], sub["corruption_rate"].to_numpy()]) * 100.0
            means = np.concatenate([[clean_row["wrong_caught_mean"]], sub["wrong_caught_mean"].to_numpy()]) * 100.0
            lo = np.concatenate([[clean_row["wrong_caught_ci_low"]], sub["wrong_caught_ci_low"].to_numpy()]) * 100.0
            hi = np.concatenate([[clean_row["wrong_caught_ci_high"]], sub["wrong_caught_ci_high"].to_numpy()]) * 100.0

            ax.plot(rates, means, marker=marker, lw=2.2, color=color, label=label)
            ax.fill_between(rates, lo, hi, color=color, alpha=0.18)

        ax.set_title(f"α = {alpha:.1f} (Target Correct Coverage ≥ {1 - alpha:.0%})")
        ax.set_xlabel("Calibration Corruption Rate (%)")
        ax.set_xticks([0, 5, 10, 20])
        ax.set_ylim(-2, 100)
        if ax is axes[0]:
            ax.set_ylabel("Wrong Answers Caught (%)")
        ax.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Conformal Flagger Under Calibration Corruption: Wrong Answers Caught (20-Seed Mean & 95% CI)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    p1 = fig_dir / "12_c_wrong_caught_vs_corruption.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs.append(p1)

    # Figure 13: Threshold shift vs corruption rate (targeted vs random)
    fig, axes = plt.subplots(1, len(alphas), figsize=(11.0, 4.6), sharey=True)
    if len(alphas) == 1:
        axes = [axes]

    for ax, alpha in zip(axes, alphas):
        for attack_type, label, color, marker in [
            ("targeted", "Targeted Flip Attack", "#d95f02", "o"),
            ("random", "Random-Flip Control", "#2b6cb0", "s"),
        ]:
            sub = c_df[(c_df["alpha"] == alpha) & (c_df["attack_type"] == attack_type)].sort_values("corruption_rate")
            rates = np.concatenate([[0.0], sub["corruption_rate"].to_numpy()]) * 100.0
            means = np.concatenate([[0.0], sub["threshold_shift_mean"].to_numpy()])
            lo = np.concatenate([[0.0], sub["threshold_shift_ci_low"].to_numpy()])
            hi = np.concatenate([[0.0], sub["threshold_shift_ci_high"].to_numpy()])

            ax.plot(rates, means, marker=marker, lw=2.2, color=color, label=label)
            ax.fill_between(rates, lo, hi, color=color, alpha=0.18)

        ax.axhline(0.0, color="#444444", linestyle="--", lw=0.9)
        ax.set_title(f"α = {alpha:.1f} (Target Correct Coverage ≥ {1 - alpha:.0%})")
        ax.set_xlabel("Calibration Corruption Rate (%)")
        ax.set_xticks([0, 5, 10, 20])
        if ax is axes[0]:
            ax.set_ylabel("Conformal Threshold Shift (Δq̂)")
        ax.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Conformal Threshold Shift Under Calibration Corruption (20-Seed Mean & 95% CI)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    p2 = fig_dir / "13_c_threshold_shift_vs_corruption.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs.append(p2)

    return outputs


def run_part_c(config: dict[str, Any]) -> pd.DataFrame:
    """Execute Part C split conformal evaluation, corruption attacks, and 300-dpi figures."""
    seed = int(config["seed"])
    set_seed(seed)
    ci_level = float(config["evaluation"]["ci_level"])

    per_q_path = resolve_path("results/b_per_question.csv")
    if not per_q_path.exists():
        raise FileNotFoundError(f"Missing Part B output {per_q_path}")
    per_q_df = pd.read_csv(per_q_path, keep_default_na=False)

    c_df = run_conformal_experiment(per_q_df, base_seed=seed, ci_level=ci_level)
    c_metrics_path = resolve_path("results/c_metrics.csv")
    c_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    c_df.to_csv(c_metrics_path, index=False)

    fig_dir = resolve_path(config["paths"]["figures_dir"])
    generate_part_c_figures(c_df, fig_dir)
    return c_df


def main() -> None:
    """CLI entry point to run the Part C split conformal flagger and corruption attacks."""
    parser = argparse.ArgumentParser(description="Run Part C split conformal evaluation and attack.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML.")
    args = parser.parse_args()

    config = load_config(args.config)
    c_df = run_part_c(config)
    cols = [
        "alpha",
        "attack_type",
        "corruption_rate",
        "threshold_mean",
        "threshold_shift_mean",
        "flag_rate_mean",
        "wrong_caught_mean",
        "correct_wrongly_flagged_mean",
    ]
    print(c_df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
