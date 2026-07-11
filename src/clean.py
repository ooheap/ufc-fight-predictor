"""Loading, cleaning, and feature engineering for the UFC fight outcome model.

Produces a corner-flip-augmented feature table with a shared `fight_id` so
augmented rows never leak across the train/test split (split on fight_id,
not on row).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Columns only known after the fight happens - must never be used as features.
LEAKAGE_COLS = [
    "finish",
    "finish_details",
    "finish_round",
    "finish_round_time",
    "total_fight_time_secs",
]

# Kept in the dataframe for reference / lookups, never used as model features.
IDENTIFIER_COLS = ["R_fighter", "B_fighter", "date", "location", "country"]

# Betting odds - set aside for benchmarking only, never as model features.
ODDS_COLS = [
    "R_odds", "B_odds", "R_ev", "B_ev",
    "r_dec_odds", "b_dec_odds", "r_sub_odds", "b_sub_odds",
    "r_ko_odds", "b_ko_odds",
]

# Pre-built Red-minus-Blue (nominally) diff columns already in the dataset.
PREBUILT_DIF_COLS = [
    "lose_streak_dif", "win_streak_dif", "longest_win_streak_dif", "win_dif",
    "loss_dif", "total_round_dif", "total_title_bout_dif", "ko_dif",
    "sub_dif", "height_dif", "reach_dif", "age_dif", "sig_str_dif",
    "avg_sub_att_dif", "avg_td_dif",
]

# Maps each pre-built dif column to the raw stat it's derived from, for
# synthesizing these columns on the fly (predict.py) when there's no scraped
# value available, e.g. a hypothetical matchup that never happened.
PREBUILT_DIF_SOURCE = {
    "lose_streak_dif": "current_lose_streak",
    "win_streak_dif": "current_win_streak",
    "longest_win_streak_dif": "longest_win_streak",
    "win_dif": "wins",
    "loss_dif": "losses",
    "total_round_dif": "total_rounds_fought",
    "total_title_bout_dif": "total_title_bouts",
    "ko_dif": "win_by_KO/TKO",
    "sub_dif": "win_by_Submission",
    "height_dif": "Height_cms",
    "reach_dif": "Reach_cms",
    "age_dif": "age",
    "sig_str_dif": "avg_SIG_STR_landed",
    "avg_sub_att_dif": "avg_SUB_ATT",
    "avg_td_dif": "avg_TD_landed",
}


def synthesize_prebuilt_dif_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the pre-built dif columns as R-minus-B from raw stat pairs.

    Only used for synthetic/hypothetical matchups (predict.py) that have no
    scraped dif value of their own. Real training data already has these
    columns and this is never called on it.
    """
    df = df.copy()
    for dif_col, base in PREBUILT_DIF_SOURCE.items():
        df[dif_col] = df[f"R_{base}"] - df[f"B_{base}"]
    return df

# Raw paired R_/B_ columns whose diffs now exist (prebuilt or newly computed
# below) and so should be dropped once the diff has been created.
RAW_PAIRED_STAT_COLS = [
    "current_lose_streak", "current_win_streak", "longest_win_streak",
    "wins", "losses", "total_rounds_fought", "total_title_bouts",
    "win_by_KO/TKO", "win_by_Submission",
    "Height_cms", "Reach_cms", "age",
    "avg_SIG_STR_landed", "avg_SUB_ATT", "avg_TD_landed",
    # newly-diffed below
    "avg_SIG_STR_pct", "avg_TD_pct", "Weight_lbs", "draw",
    "win_by_Decision_Majority", "win_by_Decision_Split",
    "win_by_Decision_Unanimous", "win_by_TKO_Doctor_Stoppage",
]

CONTEXTUAL_COLS = ["title_bout", "weight_class", "gender", "no_of_rounds", "empty_arena"]

NEW_DIF_COLS = [
    "sig_str_pct_dif", "td_pct_dif", "weight_dif", "draw_dif",
    "decision_majority_dif", "decision_split_dif", "decision_unanimous_dif",
    "tko_doctor_stoppage_dif",
]

EXPERIENCE_DIF_COLS = ["total_fights_dif"]

ALL_DIF_COLS = PREBUILT_DIF_COLS + NEW_DIF_COLS + EXPERIENCE_DIF_COLS


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def drop_draws_and_set_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df["Winner"].isin(["Draw", "No Contest"])].copy()
    df["target"] = (df["Winner"] == "Red").astype(int)
    return df


def drop_ranking_cols(df: pd.DataFrame) -> pd.DataFrame:
    rank_cols = [c for c in df.columns if c.endswith("_rank")] + ["better_rank"]
    return df.drop(columns=[c for c in rank_cols if c in df.columns])


def add_missing_diffs(df: pd.DataFrame) -> pd.DataFrame:
    df["sig_str_pct_dif"] = df["R_avg_SIG_STR_pct"] - df["B_avg_SIG_STR_pct"]
    df["td_pct_dif"] = df["R_avg_TD_pct"] - df["B_avg_TD_pct"]
    df["weight_dif"] = df["R_Weight_lbs"] - df["B_Weight_lbs"]
    df["draw_dif"] = df["R_draw"] - df["B_draw"]
    df["decision_majority_dif"] = df["R_win_by_Decision_Majority"] - df["B_win_by_Decision_Majority"]
    df["decision_split_dif"] = df["R_win_by_Decision_Split"] - df["B_win_by_Decision_Split"]
    df["decision_unanimous_dif"] = df["R_win_by_Decision_Unanimous"] - df["B_win_by_Decision_Unanimous"]
    df["tko_doctor_stoppage_dif"] = df["R_win_by_TKO_Doctor_Stoppage"] - df["B_win_by_TKO_Doctor_Stoppage"]
    return df


def add_experience_features(df: pd.DataFrame) -> pd.DataFrame:
    df["R_total_fights"] = df["R_wins"] + df["R_losses"] + df["R_draw"]
    df["B_total_fights"] = df["B_wins"] + df["B_losses"] + df["B_draw"]
    df["total_fights_dif"] = df["R_total_fights"] - df["B_total_fights"]
    df["R_is_debut"] = (df["R_total_fights"] == 0).astype(int)
    df["B_is_debut"] = (df["B_total_fights"] == 0).astype(int)
    return df


def add_stance_matchup(df: pd.DataFrame) -> pd.DataFrame:
    r_stance = df["R_Stance"].fillna("Unknown")
    b_stance = df["B_Stance"].fillna("Unknown")
    df["stance_matchup"] = r_stance + "_vs_" + b_stance
    return df


def one_hot(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return pd.get_dummies(df, columns=cols, prefix=cols)


def drop_raw_paired_cols(df: pd.DataFrame) -> pd.DataFrame:
    to_drop = []
    for base in RAW_PAIRED_STAT_COLS:
        to_drop += [f"R_{base}", f"B_{base}"]
    to_drop += ["R_Stance", "B_Stance"]
    return df.drop(columns=[c for c in to_drop if c in df.columns])


def build_feature_table_from_df(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Same feature engineering as build_feature_table, starting from an
    already-loaded raw-schema dataframe (used by predict.py to featurize a
    synthetic matchup row without touching disk).
    """
    df = drop_draws_and_set_target(df)
    df = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns])
    df = drop_ranking_cols(df)
    df = add_missing_diffs(df)
    df = add_experience_features(df)
    df = add_stance_matchup(df)
    df = drop_raw_paired_cols(df)

    df = df.reset_index(drop=True)
    df["fight_id"] = df.index

    df = one_hot(df, ["stance_matchup", "weight_class", "gender"])
    df["title_bout"] = df["title_bout"].astype(int)
    df["empty_arena"] = pd.to_numeric(df["empty_arena"], errors="coerce")

    onehot_cols = [
        c for c in df.columns
        if c.startswith("stance_matchup_") or c.startswith("weight_class_") or c.startswith("gender_")
    ]

    feature_cols = (
        ALL_DIF_COLS
        + ["title_bout", "no_of_rounds", "empty_arena",
           "R_total_fights", "B_total_fights", "R_is_debut", "B_is_debut"]
        + onehot_cols
    )
    meta_cols = IDENTIFIER_COLS + ODDS_COLS + ["Winner"]
    keep = feature_cols + ["target", "fight_id"] + [c for c in meta_cols if c in df.columns]
    df = df[keep]
    return df, feature_cols, meta_cols


def build_feature_table(path: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Returns (df, feature_cols, meta_cols).

    df contains feature_cols + target + fight_id + meta_cols (identifiers and
    odds, kept for reference / benchmarking but excluded from feature_cols).
    """
    df = load_raw(path)
    return build_feature_table_from_df(df)


def flip_augment(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Mirror every fight with corners swapped, tagged with the same fight_id."""
    mirror = df.copy()

    for col in ALL_DIF_COLS:
        mirror[col] = -mirror[col]

    r_debut = mirror["R_is_debut"].copy()
    r_fights = mirror["R_total_fights"].copy()
    mirror["R_is_debut"], mirror["B_is_debut"] = mirror["B_is_debut"], r_debut
    mirror["R_total_fights"], mirror["B_total_fights"] = mirror["B_total_fights"], r_fights

    stance_cols = [c for c in df.columns if c.startswith("stance_matchup_")]
    if stance_cols:
        stance_map = {}
        for c in stance_cols:
            matchup = c[len("stance_matchup_"):]
            r_stance, b_stance = matchup.split("_vs_")
            reversed_matchup = f"{b_stance}_vs_{r_stance}"
            reversed_col = f"stance_matchup_{reversed_matchup}"
            if reversed_col in stance_cols:
                stance_map[c] = reversed_col
        mirror_vals = mirror[stance_cols].copy()
        for c in stance_cols:
            target_col = stance_map.get(c, c)
            mirror[target_col] = mirror_vals[c]

    mirror["target"] = 1 - mirror["target"]

    combined = pd.concat([df, mirror], ignore_index=True)
    return combined
