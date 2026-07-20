import re

import pandas as pd
import requests
from bs4 import BeautifulSoup

URL = "https://arms.ur.de/ls_info.php"


def scrape_current():
    """Scrapes the live per-Lesesaal occupancy snapshot from the university's status page.

    Returns a DataFrame with columns Zeitstempel, Lesesaal, Auslastung (%), Farbe -- the
    same shape as the historical dataset, minus the weather columns (the app fetches those
    separately from the forecast, not the live scrape).
    """
    response = requests.get(URL, timeout=10)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    timestamp = pd.Timestamp.now().floor("min")

    rows = []
    for bold in soup.find_all("b"):
        saalname = bold.get_text(strip=True)
        next_div = bold.find_next_sibling("div")

        if next_div and "progress-bar-container" in next_div.get("class", []):
            indicator = next_div.find("div", class_="progress-bar-indicator")
            if indicator:
                style = indicator.get("style", "")
                percent_match = re.search(r"width:(\d+)%", style)
                color_match = re.search(r"background-color:(\w+)", style)
                if percent_match:
                    rows.append({
                        "Zeitstempel": timestamp,
                        "Lesesaal": saalname,
                        "Auslastung (%)": int(percent_match.group(1)),
                        "Farbe": color_match.group(1) if color_match else "unbekannt",
                    })
        else:
            following_text = bold.next_sibling
            if following_text and "Keine Angabe" in str(following_text):
                rows.append({
                    "Zeitstempel": timestamp,
                    "Lesesaal": saalname,
                    "Auslastung (%)": None,
                    "Farbe": "Keine Angabe",
                })

    return pd.DataFrame(rows)
