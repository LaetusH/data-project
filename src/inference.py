import numpy as np
import pandas as pd

from preprocessing import OPENING_HOURS, basic_preprocessing, is_within_opening_hours

ROOMS = sorted(OPENING_HOURS.keys())


def _target_rows(rooms, target_time, temperatur, beschreibung):
    return pd.DataFrame({
        "Zeitstempel": target_time,
        "Lesesaal": rooms,
        "Auslastung (%)": 0.0,  # placeholder: unused as a feature, only lag_source feeds lags
        "Temperatur (°C)": temperatur,
        "Wetterbeschreibung": beschreibung,
    })


def _patch_lag_gaps(lag_source, rooms, lags, target_time, max_weeks=52):
    """Synthesizes lag readings for (room, target_time - lag) pairs missing from
    `lag_source`, using the same weekday/hour from the closest earlier week that does
    have a reading.

    Real-world "now" keeps moving while the historical dataset is a static snapshot, so
    the gap between the dataset's last entry and today can exceed the 24h/168h lags the
    models were trained with. `lag_fill="drop"` (used for training, where exact matches
    are almost always available) would then drop every row for that horizon -- if it's
    missing for every room at once, that leaves an empty prediction batch and crashes the
    model. Occupancy is strongly weekly-seasonal, so borrowing the same slot from an
    earlier week is a much better guess than dropping the prediction entirely.
    """
    lookup = lag_source.assign(_hour=pd.to_datetime(lag_source["Zeitstempel"], format='ISO8601').dt.floor("h"))
    existing = set(zip(lookup["Lesesaal"], lookup["_hour"]))
    by_room = {room: sub for room, sub in lookup.groupby("Lesesaal")}

    patches = []
    for l in lags:
        lag_ts = (target_time - pd.Timedelta(hours=l)).floor("h")
        for room in rooms:
            if (room, lag_ts) in existing:
                continue
            sub = by_room.get(room)
            if sub is None:
                continue
            for weeks in range(1, max_weeks + 1):
                candidate_ts = lag_ts - pd.Timedelta(weeks=weeks)
                match = sub[sub["_hour"] == candidate_ts]
                if not match.empty:
                    patches.append({
                        "Zeitstempel": lag_ts, "Lesesaal": room,
                        "Auslastung (%)": match["Auslastung (%)"].mean(),
                    })
                    break

    if not patches:
        return lag_source
    return pd.concat([lag_source, pd.DataFrame(patches)], ignore_index=True)


def predict_all(models, history, live, weather_hourly, weather_lookup, now=None, rooms=ROOMS):
    """Runs every horizon's model and returns a tidy DataFrame of predictions.

    `models` is {horizon: bundle} as saved by train.py. `history` is the full historical
    dataset (Zeitstempel, Lesesaal, Auslastung (%)), `live` the just-scraped snapshot --
    both feed the lag lookups via basic_preprocessing's lag_source, so a short-horizon
    prediction can see "now" and a long one can see last week without depending on the
    freshest scrape covering that far back. `weather_lookup` is weather.lookup, called
    against `weather_hourly` (weather.hourly_forecast()'s output) for each target time.
    """
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now().floor("min")
    lag_source = pd.concat([
        history[["Zeitstempel", "Lesesaal", "Auslastung (%)"]],
        live[["Zeitstempel", "Lesesaal", "Auslastung (%)"]],
    ], ignore_index=True)

    rows = []
    for h, bundle in models.items():
        target_time = now + pd.Timedelta(hours=h)
        temp, desc = weather_lookup(weather_hourly, target_time)
        target_rows = _target_rows(rooms, target_time, temp, desc)

        lag_source_h = _patch_lag_gaps(lag_source, rooms, bundle["lags"], target_time)
        feat = basic_preprocessing(
            target_rows, mode=bundle["mode"], lag=bundle["lags"], lag_fill="drop",
            lag_source=lag_source_h, impute_threshold=0, calendar_week=bundle["calendar_week"],
        ).drop(columns=["Auslastung"])

        available_rooms = target_rows.loc[feat.index, "Lesesaal"]
        feat = feat.reindex(columns=bundle["feature_columns"], fill_value=0)
        preds = np.clip(bundle["model"].predict(feat) * 100, 0, 100)

        predicted_rooms = set(available_rooms)
        for room, pred in zip(available_rooms, preds):
            rows.append({
                "Lesesaal": room, "horizon": h, "Zeitstempel": target_time,
                "Auslastung (%)": pred,
                "geoeffnet": is_within_opening_hours(room, target_time),
                "verfuegbar": True,
            })
        for room in set(rooms) - predicted_rooms:
            rows.append({
                "Lesesaal": room, "horizon": h, "Zeitstempel": target_time,
                "Auslastung (%)": np.nan,
                "geoeffnet": is_within_opening_hours(room, target_time),
                "verfuegbar": False,
            })

    return pd.DataFrame(rows)
