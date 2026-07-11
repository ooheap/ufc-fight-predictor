"""Train the UFC fight outcome model: XGBoost + logistic regression baseline,
with isotonic calibration if needed. Strictly time-based split, no leakage.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from clean import build_feature_table, flip_augment  # noqa: E402

SEED = 42
DATA_PATH = Path(__file__).parent.parent / "data" / "ufc-master.csv"
MODELS_DIR = Path(__file__).parent.parent / "models"
TEST_START = pd.Timestamp("2023-01-01")
VAL_START = pd.Timestamp("2022-01-01")


def time_split(df: pd.DataFrame):
    df = df.sort_values("date")
    train_val = df[df["date"] < TEST_START]
    test = df[df["date"] >= TEST_START]
    train = train_val[train_val["date"] < VAL_START]
    val = train_val[train_val["date"] >= VAL_START]
    return train, val, test


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    np.random.seed(SEED)

    df, feature_cols, meta_cols = build_feature_table(str(DATA_PATH))

    train_raw, val_raw, test_raw = time_split(df)
    print(f"Unaugmented split sizes -> train: {len(train_raw)}, val: {len(val_raw)}, test: {len(test_raw)}")

    train = flip_augment(train_raw, feature_cols)
    val = flip_augment(val_raw, feature_cols)
    test = flip_augment(test_raw, feature_cols)
    print(f"Augmented split sizes -> train: {len(train)}, val: {len(val)}, test: {len(test)}")

    X_train, y_train = train[feature_cols], train["target"]
    X_val, y_val = val[feature_cols], val["target"]
    X_test, y_test = test[feature_cols], test["target"]

    # --- XGBoost ---
    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        early_stopping_rounds=50,
        random_state=SEED,
    )
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    print(f"XGBoost best iteration: {xgb.best_iteration}")

    val_pred = xgb.predict_proba(X_val)[:, 1]
    val_logloss = log_loss(y_val, val_pred)
    print(f"XGBoost validation log loss: {val_logloss:.4f}")

    # --- Calibration check ---
    frac_pos, mean_pred = calibration_curve(y_val, val_pred, n_bins=10, strategy="quantile")
    calib_deviation = np.max(np.abs(frac_pos - mean_pred))
    print(f"Max calibration deviation on validation set: {calib_deviation:.4f}")

    final_model = xgb
    if calib_deviation > 0.05:
        print("Calibration deviates from diagonal; applying isotonic calibration.")
        calibrated = CalibratedClassifierCV(FrozenEstimator(xgb), method="isotonic")
        calibrated.fit(X_val, y_val)
        final_model = calibrated
    else:
        print("Calibration looks good; skipping isotonic wrapping.")

    joblib.dump(final_model, MODELS_DIR / "xgb_model.joblib")
    joblib.dump(xgb, MODELS_DIR / "xgb_model_uncalibrated.joblib")
    joblib.dump(feature_cols, MODELS_DIR / "feature_cols.joblib")
    print(f"Saved model to {MODELS_DIR / 'xgb_model.joblib'}")

    # --- Logistic regression baseline (sanity check) ---
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_val_imp = imputer.transform(X_val)

    logreg = LogisticRegression(max_iter=2000, random_state=SEED)
    logreg.fit(X_train_imp, y_train)
    val_pred_lr = logreg.predict_proba(X_val_imp)[:, 1]
    print(f"Logistic regression validation log loss: {log_loss(y_val, val_pred_lr):.4f}")

    joblib.dump({"model": logreg, "imputer": imputer}, MODELS_DIR / "logreg_baseline.joblib")

    return final_model, feature_cols


if __name__ == "__main__":
    main()
