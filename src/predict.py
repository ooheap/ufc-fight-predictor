"""CLI to predict a matchup between two named fighters using their most
recent recorded stats, averaged over both corner orderings for a
corner-neutral probability.

Usage:
    python src/predict.py "Israel Adesanya" "Sean Strickland"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from clean import build_feature_table_from_df, synthesize_prebuilt_dif_cols, RAW_PAIRED_STAT_COLS  # noqa: E402

DATA_PATH = Path(__file__).parent.parent / "data" / "ufc-master.csv"
MODELS_DIR = Path(__file__).parent.parent / "models"

# Raw stat base names carried per-fighter. Stance is dropped separately in
# clean.py (not via RAW_PAIRED_STAT_COLS) so it's added back explicitly here.
STAT_BASES = RAW_PAIRED_STAT_COLS + ["Stance"]


def load_raw_df() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


def list_all_fighters(raw: pd.DataFrame) -> list[str]:
    names = pd.concat([raw["R_fighter"], raw["B_fighter"]]).dropna().str.strip()
    return sorted(names.unique(), key=str.lower)


def get_fighter_profile(raw: pd.DataFrame, fighter_name: str) -> dict:
    """Most recent stat line for a fighter, whichever corner they last fought in."""
    name_lower = fighter_name.strip().lower()
    is_red = raw["R_fighter"].str.strip().str.lower() == name_lower
    is_blue = raw["B_fighter"].str.strip().str.lower() == name_lower
    matches = raw[is_red | is_blue].sort_values("date")
    if matches.empty:
        raise ValueError(f"No fights found for fighter '{fighter_name}'")
    last = matches.iloc[-1]
    prefix = "R_" if last["R_fighter"].strip().lower() == name_lower else "B_"

    profile = {base: last[f"{prefix}{base}"] for base in STAT_BASES}
    profile["name"] = last[f"{prefix}fighter"]
    profile["weight_class"] = last["weight_class"]
    profile["gender"] = last["gender"]
    return profile


def build_synthetic_fight_row(red: dict, blue: dict) -> pd.DataFrame:
    """One-row raw-schema dataframe for a hypothetical Red-vs-Blue matchup."""
    row = {
        "R_fighter": red["name"],
        "B_fighter": blue["name"],
        "date": pd.Timestamp.today(),
        "location": "",
        "country": "",
        "Winner": "Red",  # placeholder, unused for prediction
        "title_bout": False,
        "weight_class": red["weight_class"],
        "gender": red["gender"],
        "no_of_rounds": 3,
        "empty_arena": False,
    }
    for base in STAT_BASES:
        row[f"R_{base}"] = red[base]
        row[f"B_{base}"] = blue[base]
    return pd.DataFrame([row])


def featurize_matchup(red: dict, blue: dict, feature_cols: list[str]) -> pd.DataFrame:
    raw_row = build_synthetic_fight_row(red, blue)
    raw_row = synthesize_prebuilt_dif_cols(raw_row)
    df, _, _ = build_feature_table_from_df(raw_row)
    df = df.reindex(columns=feature_cols, fill_value=0)
    return df


def load_model_bundle():
    model = joblib.load(MODELS_DIR / "xgb_model.joblib")
    feature_cols = joblib.load(MODELS_DIR / "feature_cols.joblib")
    return model, feature_cols


def predict_matchup(
    fighter_a: str,
    fighter_b: str,
    raw: pd.DataFrame | None = None,
    model=None,
    feature_cols: list[str] | None = None,
) -> tuple[float, float]:
    if raw is None:
        raw = load_raw_df()
    if model is None or feature_cols is None:
        model, feature_cols = load_model_bundle()

    profile_a = get_fighter_profile(raw, fighter_a)
    profile_b = get_fighter_profile(raw, fighter_b)

    X_ab = featurize_matchup(profile_a, profile_b, feature_cols)  # A=Red, B=Blue
    X_ba = featurize_matchup(profile_b, profile_a, feature_cols)  # B=Red, A=Blue

    p_a_as_red = model.predict_proba(X_ab)[:, 1][0]
    p_b_as_red = model.predict_proba(X_ba)[:, 1][0]
    p_a_from_ba = 1 - p_b_as_red

    p_a = (p_a_as_red + p_a_from_ba) / 2
    p_b = 1 - p_a
    return p_a, p_b


def main():
    parser = argparse.ArgumentParser(description="Predict a UFC matchup win probability.")
    parser.add_argument("fighter_a", help="First fighter's name")
    parser.add_argument("fighter_b", help="Second fighter's name")
    args = parser.parse_args()

    p_a, p_b = predict_matchup(args.fighter_a, args.fighter_b)
    print(f"{args.fighter_a}: {p_a * 100:.1f}%  |  {args.fighter_b}: {p_b * 100:.1f}%")


if __name__ == "__main__":
    main()
