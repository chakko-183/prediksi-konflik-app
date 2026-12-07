"""Train the conflict casualty model from the aggregated country-year dataset.

Usage (run from the repository root):
    python train_model.py --legacy-lag      # reproduce the notebook (no model saved)
    python train_model.py                   # corrected t-1 lag features
    python train_model.py --save            # also write model_prediksi_konflik.joblib

Target is log1p(total_deaths); metrics are reported on both scales.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score

DATA_PATH = Path("data/dataset_gabungan_ucdp_wb.csv")
MODEL_PATH = Path("model_prediksi_konflik.joblib")
SPLIT_YEAR = 2020
ECON = ["gdp_per_capita", "unemployment_rate", "inflation_rate"]
LAG = ["prev_year_deaths", "prev_year_events"]


def add_t1_lag(df: pd.DataFrame) -> pd.DataFrame:
    """Attach conflict history from calendar year t-1 (0 when no record exists).

    UCDP GED only contains country-years with at least one event, so a missing
    t-1 row means no recorded events. The notebook used groupby().shift(1),
    which picks the previous *row* and can reach back several years.
    """
    if df.duplicated(["Country Code", "year"]).any():
        raise ValueError("Duplicate (Country Code, year) rows: lag join would be ambiguous.")
    prev = df[["Country Code", "year", "total_deaths", "event_count"]].copy()
    prev["year"] += 1
    prev = prev.rename(columns={"total_deaths": LAG[0], "event_count": LAG[1]})
    out = df.drop(columns=LAG, errors="ignore").merge(prev, on=["Country Code", "year"], how="left")
    out[LAG] = out[LAG].fillna(0)
    return out


def build_features(df: pd.DataFrame):
    encoded = pd.get_dummies(df, columns=["region"], drop_first=True)
    features = ECON + LAG + [c for c in encoded.columns if c.startswith("region_")]
    return encoded, features


def report(name: str, y_true: pd.Series, y_pred: np.ndarray) -> None:
    y_pred = np.maximum(y_pred, 0)
    print(
        f"{name:<28} R2(log)={r2_score(np.log1p(y_true), np.log1p(y_pred)):.4f}  "
        f"MAE={mean_absolute_error(y_true, y_pred):,.2f}  "
        f"MedAE={median_absolute_error(y_true, y_pred):,.2f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-lag", action="store_true", help="use prev_year_* columns exactly as stored in the CSV")
    ap.add_argument("--save", action="store_true", help="write the trained model package to MODEL_PATH")
    args = ap.parse_args()

    df = pd.read_csv(DATA_PATH).sort_values(["Country Code", "year"]).reset_index(drop=True)
    if not args.legacy_lag:
        df = add_t1_lag(df)
    encoded, features = build_features(df)

    train = encoded[encoded["year"] < SPLIT_YEAR]
    test = encoded[encoded["year"] >= SPLIT_YEAR]
    print(f"scikit-learn {sklearn.__version__} | lag: {'legacy' if args.legacy_lag else 't-1'} | "
          f"train={len(train)} test={len(test)} | features={len(features)}")

    model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(train[features], np.log1p(train["total_deaths"]))

    pred_log = model.predict(test[features])
    report("RandomForest", test["total_deaths"], np.expm1(pred_log))
    report("Baseline: persistence (t-1)", test["total_deaths"], test["prev_year_deaths"].to_numpy())

    if args.save:
        package = {
            "model": model,
            "features": features,
            "meta": {
                "sklearn_version": sklearn.__version__,
                "lag": "legacy" if args.legacy_lag else "t-1",
                "split_year": SPLIT_YEAR,
                "target": "log1p(total_deaths)",
            },
        }
        joblib.dump(package, MODEL_PATH)
        print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
