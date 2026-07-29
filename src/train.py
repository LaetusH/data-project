import os

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

from preprocessing import basic_preprocessing, enforce_opening_hours, load_data

RANDOM_STATE = 0
HORIZONS = [1, 2, 3, 4, 5, 24, 168]
MODE = "cyclic"
CALENDAR_WEEK = True
GAP_IMPUTE_THRESHOLD = 3
RF_PARAMS = dict(n_estimators=100, max_features=1.0, min_samples_leaf=4, random_state=RANDOM_STATE)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def lags_for_horizon(h):
    """Which lag features are usable when predicting `h` hours ahead.

    A lag of l hours is only computable from data we'll actually have at prediction time
    if l >= h (otherwise "t - l" falls in the future relative to "now" = "t - h"). Anchors
    on the horizon itself plus the 24h/168h seasonal lags wherever they qualify -- the
    same recipe validated per-horizon in model_validation.ipynb section 6.
    """
    return sorted({h} | {l for l in (24, 168) if l >= h})


def train_horizon_model(data_orig, h):
    lags = lags_for_horizon(h)
    data = basic_preprocessing(
        data_orig, mode=MODE, lag=lags, lag_fill="drop", lag_source=None,
        impute_threshold=GAP_IMPUTE_THRESHOLD, calendar_week=CALENDAR_WEEK,
    )
    outcome = data["Auslastung"]
    features = data.drop(columns=["Auslastung"])

    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(features, outcome)

    train_rmse = root_mean_squared_error(outcome, model.predict(features))
    print(f"[{h:>3}h] lags={lags} rows={len(features):5} train_RMSE={train_rmse:.4f}")

    return {
        "model": model,
        "horizon": h,
        "lags": lags,
        "mode": MODE,
        "calendar_week": CALENDAR_WEEK,
        "feature_columns": list(features.columns),
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Lade Datensatz...")
    data_orig_full = load_data().sort_values("Zeitstempel").reset_index(drop=True)
    data_orig = enforce_opening_hours(data_orig_full)

    for h in HORIZONS:
        bundle = train_horizon_model(data_orig, h)
        path = os.path.join(MODELS_DIR, f"horizon_{h}h.joblib")
        joblib.dump(bundle, path)
        print(f"  -> gespeichert unter {path}")


if __name__ == "__main__":
    main()
