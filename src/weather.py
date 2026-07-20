import os

import pandas as pd
import requests

FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"
CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
LOCATION = "93053,DE"


def fetch_current(location=LOCATION, api_key=None):
    """Live temperature (°C) and description for `location`, for logging an actual snapshot
    (as opposed to `fetch_forecast`/`hourly_forecast`, which are for predicting future horizons)."""
    api_key = api_key or os.environ.get("OWM_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OWM_API_KEY ist nicht gesetzt. Als Umgebungsvariable oder in einer .env-Datei hinterlegen."
        )

    params = {"q": location, "appid": api_key, "units": "metric", "lang": "de"}
    response = requests.get(CURRENT_URL, params=params, timeout=10)
    response.raise_for_status()
    payload = response.json()
    return payload["main"]["temp"], payload["weather"][0]["description"]


def fetch_forecast(location=LOCATION, api_key=None):
    """Free OpenWeatherMap 5 day / 3 hour forecast for `location` as a DataFrame of
    (Zeitstempel, Temperatur, Wetterbeschreibung), one row per 3h step (~40 rows)."""
    api_key = api_key or os.environ.get("OWM_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OWM_API_KEY ist nicht gesetzt. Als Umgebungsvariable oder in einer .env-Datei hinterlegen."
        )

    params = {"q": location, "appid": api_key, "units": "metric", "lang": "de"}
    response = requests.get(FORECAST_URL, params=params, timeout=10)
    response.raise_for_status()
    payload = response.json()

    entries = [
        {
            "Zeitstempel": pd.to_datetime(item["dt"], unit="s"),
            "Temperatur": item["main"]["temp"],
            "Wetterbeschreibung": item["weather"][0]["description"],
        }
        for item in payload["list"]
    ]
    return pd.DataFrame(entries)


def hourly_forecast(forecast_df=None, **fetch_kwargs):
    """Turns the sparse 3h-step OWM forecast into an hourly-resolution DataFrame.

    Temperature is linearly interpolated in time between the surrounding 3h points.
    The weather description can't be interpolated, so it takes the value of the most
    recent known 3h point (forward-fill) for every hour until the next one arrives.
    Covers only the free tier's ~5 day range -- callers needing timestamps beyond that
    (our 168h horizon) should use `lookup`, which persists the edge value instead of
    guessing further out.
    """
    if forecast_df is None:
        forecast_df = fetch_forecast(**fetch_kwargs)

    forecast_df = forecast_df.set_index("Zeitstempel").sort_index()
    hourly_index = pd.date_range(forecast_df.index.min(), forecast_df.index.max(), freq="h")
    combined_index = forecast_df.index.union(hourly_index)

    temp_hourly = forecast_df["Temperatur"].reindex(combined_index).interpolate(method="time")
    desc_hourly = forecast_df["Wetterbeschreibung"].reindex(combined_index).ffill()

    return pd.DataFrame({
        "Temperatur": temp_hourly.reindex(hourly_index),
        "Wetterbeschreibung": desc_hourly.reindex(hourly_index),
    })


def lookup(hourly_df, timestamp):
    """Temperature/description for `timestamp`, clamped to the fetched forecast range.

    Timestamps beyond ~5 days out (there is no free-tier data for them) persist the
    last available forecast value rather than extrapolating a guess.
    """
    ts = pd.Timestamp(timestamp).floor("h")
    ts = min(max(ts, hourly_df.index.min()), hourly_df.index.max())
    row = hourly_df.loc[ts]
    return float(row["Temperatur"]), row["Wetterbeschreibung"]
