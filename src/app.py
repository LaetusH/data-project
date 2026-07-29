import glob
import os

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

import scraping
import weather
from inference import ROOMS, predict_all
from preprocessing import load_data

load_dotenv()

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
HORIZON_ORDER = [0, 1, 2, 3, 4, 5, 24, 168]
HORIZON_LABELS = {0: "Jetzt", 1: "+1h", 2: "+2h", 3: "+3h", 4: "+4h", 5: "+5h", 24: "+24h", 168: "+168h (7T)"}

# dataviz skill reference palette -- fixed categorical order, status colors reserved separately
PALETTE = {
    "light": ["#2a78d6", "#008300", "#e87ba4", "#eda100", "#1baf7a", "#eb6834", "#4a3aa7", "#e34948"],
    "dark": ["#3987e5", "#008300", "#d55181", "#c98500", "#199e70", "#d95926", "#9085e9", "#e66767"],
}
STATUS = {
    "good": {"hex": "#0ca30c", "label": "Normal", "max": 50},
    "warning": {"hex": "#fab219", "label": "Erhöht", "max": 75},
    "serious": {"hex": "#ec835a", "label": "Hoch", "max": 90},
    "critical": {"hex": "#d03b3b", "label": "Voll", "max": 101},
}
SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}
GRID = {"light": "#e1e0d9", "dark": "#2c2c2a"}
INK = {"light": "#0b0b0b", "dark": "#ffffff"}
MUTED = "#898781"


def theme():
    base = st.get_option("theme.base")
    return base if base in ("light", "dark") else "light"


def status_for(pct):
    if pct is None or pd.isna(pct):
        return None
    for status in ("good", "warning", "serious", "critical"):
        if pct < STATUS[status]["max"]:
            return status
    return "critical"


@st.cache_resource
def load_models():
    models = {}
    for path in glob.glob(os.path.join(MODELS_DIR, "horizon_*h.joblib")):
        bundle = joblib.load(path)
        models[bundle["horizon"]] = bundle
    if not models:
        st.error("Keine trainierten Modelle gefunden. Zuerst `python src/train.py` ausführen.")
        st.stop()
    return dict(sorted(models.items()))


@st.cache_data(ttl=3600, show_spinner="Lade historische Daten...")
def load_history():
    return load_data().sort_values("Zeitstempel").reset_index(drop=True)


@st.cache_data(ttl=90, show_spinner="Scrape aktuelle Auslastung...")
def load_live():
    return scraping.scrape_current()


@st.cache_data(ttl=1800, show_spinner="Lade Wettervorhersage...")
def load_weather():
    return weather.hourly_forecast()


def occupancy_card(room, current_pct, next_pct, is_open):
    if not is_open:
        st.markdown(
            f"**{room}**  \n"
            f"<span style='color:{MUTED};font-size:0.85em'>Geschlossen</span>",
            unsafe_allow_html=True,
        )
        return

    status = status_for(current_pct)
    color = STATUS[status]["hex"] if status else MUTED
    label = STATUS[status]["label"] if status else "?"
    value = f"{current_pct:.0f} %" if current_pct is not None and not pd.isna(current_pct) else "?"
    delta = ""
    if next_pct is not None and not pd.isna(next_pct) and current_pct is not None and not pd.isna(current_pct):
        diff = next_pct - current_pct
        arrow = "↑" if diff > 2 else ("↓" if diff < -2 else "→")
        delta = f"<span style='color:{MUTED};font-size:0.8em'> {arrow} {next_pct:.0f}% in 1h</span>"

    st.markdown(
        f"**{room}**  \n"
        f"<span style='color:{color};font-size:1.6em;font-weight:600'>{value}</span> "
        f"<span style='color:{color};font-size:0.85em'>&nbsp;●&nbsp;{label}</span>"
        f"<br>{delta}",
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Lesesaal-Auslastung", page_icon="📚", layout="wide")
    mode = theme()

    st.title("📚 Lesesaal-Auslastung – Vorhersage")

    models = load_models()

    try:
        history = load_history()
    except Exception as exc:
        st.error(f"Historische Daten konnten nicht geladen werden: {exc}")
        st.stop()

    try:
        live = load_live()
    except Exception as exc:
        st.error(f"Live-Scraping fehlgeschlagen: {exc}")
        st.stop()

    try:
        weather_hourly = load_weather()
    except Exception as exc:
        st.error(f"Wettervorhersage fehlgeschlagen: {exc}")
        st.stop()

    now = pd.Timestamp.now().floor("min")
    now_temp, now_desc = weather.lookup(weather_hourly, now)

    st.caption(
        f"Stand: {now:%d.%m.%Y %H:%M} · Wetter aktuell: {now_temp:.1f} °C, {now_desc} "
        f"· Vorhersagen jenseits von ~5 Tagen nutzen den letzten verfügbaren OWM-Wert (kostenlose API)."
    )

    predictions = predict_all(models, history, live, weather_hourly, weather.lookup, now=now)

    current_by_room = live.set_index("Lesesaal")["Auslastung (%)"].to_dict()
    next_by_room = (
        predictions[predictions["horizon"] == 1].set_index("Lesesaal")["Auslastung (%)"].to_dict()
        if 1 in models else {}
    )

    st.subheader("Aktuelle Auslastung")
    cols = st.columns(5)
    for i, room in enumerate(ROOMS):
        with cols[i % 5]:
            is_open = predictions.loc[
                (predictions["Lesesaal"] == room) & (predictions["horizon"] == min(models)), "geoeffnet"
            ]
            is_open = bool(is_open.iloc[0]) if len(is_open) else True
            occupancy_card(room, current_by_room.get(room), next_by_room.get(room), is_open)

    st.divider()
    st.subheader("Vorhersage-Verlauf")

    default_rooms = [r for r in ("Allgemeiner Lesesaal", "Recht 1", "Wirtschaft") if r in ROOMS] or ROOMS[:3]
    selected_rooms = st.multiselect(
        "Lesesäle auswählen (max. 6, zur besseren Lesbarkeit)",
        options=ROOMS, default=default_rooms, max_selections=6,
    )

    if selected_rooms:
        room_colors = {room: PALETTE[mode][i % 8] for i, room in enumerate(ROOMS)}

        fig = go.Figure()
        x_labels = [HORIZON_LABELS[h] for h in HORIZON_ORDER]

        for room in selected_rooms:
            y_now = current_by_room.get(room)
            room_preds = predictions[predictions["Lesesaal"] == room].set_index("horizon")["Auslastung (%)"]
            y = [y_now] + [room_preds.get(h) for h in HORIZON_ORDER if h != 0]
            fig.add_trace(go.Scatter(
                x=x_labels, y=y, name=room, mode="lines+markers",
                line=dict(width=2, color=room_colors[room]),
                marker=dict(size=8, color=room_colors[room]),
                connectgaps=False,
            ))

        fig.update_layout(
            template="plotly_dark" if mode == "dark" else "plotly_white",
            paper_bgcolor=SURFACE[mode], plot_bgcolor=SURFACE[mode],
            font=dict(color=INK[mode]),
            xaxis=dict(title=None, categoryorder="array", categoryarray=x_labels, gridcolor=GRID[mode]),
            yaxis=dict(title="Auslastung (%)", range=[0, 100], gridcolor=GRID[mode]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            hovermode="x unified",
            margin=dict(t=40, b=20),
            height=440,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Mindestens einen Lesesaal auswählen, um den Verlauf zu sehen.")

    with st.expander("Tabellarische Ansicht"):
        table = predictions.pivot_table(index="Lesesaal", columns="horizon", values="Auslastung (%)")
        table = table.rename(columns=HORIZON_LABELS)
        st.dataframe(table.style.format("{:.0f} %", na_rep="–"), use_container_width=True)


if __name__ == "__main__":
    main()
