"""Evaluate the trained model on the held-out (2023+) test set: metrics,
calibration plots, a benchmark comparison table, corner-bias symmetry check,
and a feature importance plot.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from clean import build_feature_table, flip_augment  # noqa: E402
from train import DATA_PATH, MODELS_DIR, time_split  # noqa: E402

REPORTS_DIR = Path(__file__).parent.parent / "reports"


def american_odds_to_prob(odds: pd.Series) -> pd.Series:
    return np.where(odds > 0, 100 / (odds + 100), -odds / (-odds + 100))


def vegas_benchmark(test_raw: pd.DataFrame):
    valid = test_raw.dropna(subset=["R_odds", "B_odds"])
    r_prob = american_odds_to_prob(valid["R_odds"])
    b_prob = american_odds_to_prob(valid["B_odds"])
    overround = r_prob + b_prob
    r_prob_novig = r_prob / overround
    y_true = valid["target"].values
    return {
        "n": len(valid),
        "log_loss": log_loss(y_true, r_prob_novig),
        "brier": brier_score_loss(y_true, r_prob_novig),
        "accuracy": accuracy_score(y_true, r_prob_novig > 0.5),
    }


def main():
    REPORTS_DIR.mkdir(exist_ok=True)

    df, feature_cols, meta_cols = build_feature_table(str(DATA_PATH))
    train_raw, val_raw, test_raw = time_split(df)
    test = flip_augment(test_raw, feature_cols)

    X_test, y_test = test[feature_cols], test["target"]

    model = joblib.load(MODELS_DIR / "xgb_model.joblib")
    model_uncal = joblib.load(MODELS_DIR / "xgb_model_uncalibrated.joblib")
    logreg_bundle = joblib.load(MODELS_DIR / "logreg_baseline.joblib")
    logreg, imputer = logreg_bundle["model"], logreg_bundle["imputer"]

    pred = model.predict_proba(X_test)[:, 1]
    pred_uncal = model_uncal.predict_proba(X_test)[:, 1]

    metrics = {
        "log_loss": log_loss(y_test, pred),
        "brier": brier_score_loss(y_test, pred),
        "accuracy": accuracy_score(y_test, pred > 0.5),
        "auc": roc_auc_score(y_test, pred),
    }
    print("XGBoost (calibrated) test metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # --- Calibration curve, before and after ---
    fig, ax = plt.subplots(figsize=(6, 6))
    for label, p in [("Before calibration", pred_uncal), ("After calibration", pred)]:
        frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration curve (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)

    # --- Benchmark comparison table ---
    naive_acc = (test_raw["target"] == 1).mean()  # always predict Red

    X_test_imp = imputer.transform(X_test)
    pred_lr = logreg.predict_proba(X_test_imp)[:, 1]
    lr_metrics = {
        "log_loss": log_loss(y_test, pred_lr),
        "brier": brier_score_loss(y_test, pred_lr),
        "accuracy": accuracy_score(y_test, pred_lr > 0.5),
    }

    vegas_metrics = vegas_benchmark(test_raw)

    rows = [
        {"model": "Naive (always Red)", "log_loss": np.nan, "brier": np.nan, "accuracy": naive_acc, "n": len(test_raw)},
        {"model": "Logistic regression", **lr_metrics, "n": len(test)},
        {"model": "XGBoost (calibrated)", **metrics, "n": len(test)},
        {"model": "Vegas odds (no-vig)", **vegas_metrics},
    ]
    bench_df = pd.DataFrame(rows)[["model", "n", "log_loss", "brier", "accuracy"]]
    print("\nBenchmark comparison:")
    print(bench_df.to_string(index=False))
    bench_df.to_csv(REPORTS_DIR / "benchmark_comparison.csv", index=False)

    # --- Corner-bias symmetry check ---
    original = test_raw.copy()
    mirrored = flip_augment(original, feature_cols)
    # flip_augment concatenates [original, mirror]; take second half as the mirror
    n = len(original)
    orig_part = mirrored.iloc[:n]
    mirror_part = mirrored.iloc[n:]
    p_orig = model.predict_proba(orig_part[feature_cols])[:, 1]
    p_flip = model.predict_proba(mirror_part[feature_cols])[:, 1]
    symmetry_sum = p_orig + p_flip
    max_deviation = np.max(np.abs(symmetry_sum - 1.0))
    print(f"\nCorner-bias symmetry check: max |P_red + P_red_flipped - 1| = {max_deviation:.5f}")
    with open(REPORTS_DIR / "symmetry_check.txt", "w") as f:
        f.write(f"max |P_red_original + P_red_flipped - 1| = {max_deviation:.5f}\n")
        f.write(f"mean |P_red_original + P_red_flipped - 1| = {np.mean(np.abs(symmetry_sum - 1.0)):.5f}\n")

    # --- Feature importance plot ---
    booster = model_uncal
    importances = pd.Series(booster.feature_importances_, index=feature_cols)
    top20 = importances.sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(8, 8))
    top20.iloc[::-1].plot.barh(ax=ax)
    ax.set_xlabel("Importance (gain)")
    ax.set_title("Top 20 feature importances (XGBoost)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    metrics_out = {
        "xgboost_calibrated": metrics,
        "logistic_regression": lr_metrics,
        "naive_baseline_accuracy": naive_acc,
        "vegas_odds": vegas_metrics,
        "symmetry_max_deviation": float(max_deviation),
    }
    pd.Series(metrics_out).to_json(REPORTS_DIR / "metrics.json", indent=2)
    print(f"\nSaved reports to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
