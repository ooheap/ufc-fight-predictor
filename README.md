# UFC Fight Outcome Predictor

Predicts a calibrated win probability for each fighter in a UFC matchup, trained
on the Kaggle `ufc-master.csv` dataset (7,177 fights, 2010-2026, scraped from
UFCStats.com).

## Pipeline

```
data/ufc-master.csv
        |
   src/clean.py       drop Draw/NC, drop leakage + ranking cols, build R-minus-B
        |              diff features, one-hot stance/weight-class/gender,
        |              corner-flip augmentation (every fight duplicated with
        |              corners swapped and the label flipped)
        v
   src/train.py        strict time-based split (train < 2023, test >= 2023,
        |               2022 carved out for early-stopping validation),
        |               XGBoost (shallow trees, early stopping) + logistic
        |               regression baseline, isotonic calibration if the
        |               validation calibration curve deviates from the diagonal
        v
   src/evaluate.py     log loss / Brier / accuracy / AUC, calibration plot,
        |               benchmark table (naive / logreg / XGBoost / Vegas
        |               no-vig odds), corner-bias symmetry check, feature
        |               importance plot -> reports/
        v
   src/predict.py      CLI: look up two fighters' most recent stats, predict
                         both corner orderings, average for a corner-neutral
                         probability
```

Run the full pipeline end to end:

```
pip install -r requirements.txt
python src/run_pipeline.py
```

Predict a matchup:

```
python src/predict.py "Israel Adesanya" "Sean Strickland"
# Israel Adesanya: 61.6%  |  Sean Strickland: 38.4%
```

Or use the web UI to pick two fighters from a dropdown and see a live
side-by-side probability bar:

```
python app.py
# open http://127.0.0.1:5000
```

## Design notes

- **No corner bias**: every fight is duplicated with corners swapped (diffs
  negated, stance matchup reversed, debut flags swapped, label flipped) so the
  model can't learn "Red tends to win" as a shortcut. Both a fight and its
  mirror share a `fight_id` and are always split together (train/val/test are
  carved on the *unaugmented* rows first, then each split is flip-augmented
  independently) so no fight leaks across the split in either form.
- **Missing data**: numeric NaNs are left alone; XGBoost splits on missingness
  natively rather than being imputed. The logistic regression baseline uses
  median imputation since sklearn's LogisticRegression can't handle NaNs.
- **No leakage**: outcome columns (`finish`, `finish_details`, `finish_round`,
  `finish_round_time`, `total_fight_time_secs`) and betting odds are excluded
  from model features; odds are only used post-hoc as a benchmark. The
  train/test split is strictly chronological.

## Results (test set, fights from 2023-01-01 onward)

| Model | Log loss | Brier | Accuracy |
|---|---|---|---|
| Naive (always Red) | - | - | 55.7% |
| Logistic regression | 0.675 | 0.241 | 58.5% |
| **XGBoost (calibrated)** | **0.661** | **0.233** | **60.8%** |
| Vegas odds (no-vig) | 0.583 | 0.199 | 69.4% |

The model lands just outside the 0.62-0.65 log-loss target zone and, as
expected, trails the Vegas line — sportsbooks price in late-breaking
information (injuries, weight cuts, camp changes) that isn't in this dataset.

**Corner-bias symmetry**: flipping every test fight and averaging
P(Red)+P(Red flipped) deviates from 1.0 by up to 0.26 in the worst case (mean
deviation ~0.03). Most of that comes from isotonic calibration itself, which
is a monotonic transform of the score and has no reason to preserve
`g(p) + g(1-p) = 1` even when the raw XGBoost score is close to symmetric
(uncalibrated max deviation is 0.16). This is a real limitation of wrapping a
symmetric model in an asymmetric calibrator, not a sign that corner-flip
augmentation failed.

See `reports/` for the calibration curve, feature importance plot, and full
benchmark table.

## Known limitations

- **Career averages hide recent form.** A fighter's stats are lifetime
  averages, so a fighter on a late-career decline (or a rapid recent
  improvement) looks the same as their career-long self.
- **Short-notice fights and opponent quality aren't modeled.** The dataset
  has no strength-of-schedule signal, so a padded record against weak
  opposition looks identical to one built against elite competition.
- **Weight class moves and layoffs aren't flagged**, beyond whatever the raw
  `weight_class` and streak columns already capture.
- **The dataset's pre-built `*_dif` columns have an inconsistent sign
  convention** across rows (verified against the raw `R_/B_` stat pairs) —
  some rows are Red-minus-Blue, others Blue-minus-Red, seemingly a data
  quality issue upstream in the scrape. They're used as-is per the project
  spec; this adds noise but corner-flip augmentation (negating whatever sign
  each row already has) still produces a valid mirrored pair, since
  negating `X` always gives the correct flipped value regardless of which
  convention `X` started in.
- **Predicting hypothetical matchups (`predict.py`)** synthesizes the
  pre-built dif columns as `R - B` from each fighter's most recent raw stats,
  since a fight that hasn't happened obviously has no scraped dif value.
  Fighter ages also aren't projected forward to the hypothetical fight date —
  they reflect age at last recorded fight.
