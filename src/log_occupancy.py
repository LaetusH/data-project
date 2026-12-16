"""Scrapes one Lesesaal-occupancy snapshot + the current weather and appends it to a local
CSV buffer. Meant to be run once per invocation on a schedule (e.g. a cron / Plesk Scheduled
Task every 10 minutes) rather than looping internally -- that way a crashed or hung run just
gets retried at the next tick instead of silently dying and taking the whole logger down
with it.

This script never talks to the Hub -- `sync_to_hub.py` picks up the buffer (e.g. once a day)
and pushes it, so a snapshot every 10 minutes doesn't mean a dataset upload every 10 minutes.
"""

import os
import sys

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
import scraping
import weather

BUFFER_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "live", "lesesaal_auslastung.csv")
COLUMNS = ["Zeitstempel", "Lesesaal", "Auslastung (%)", "Farbe", "Temperatur (°C)", "Wetterbeschreibung"]

try:
    import fcntl
except ImportError:
    fcntl = None  # Windows dev machines -- locking is only needed on the cron-driven VPS.


def build_snapshot():
    occupancy = scraping.scrape_current()
    if occupancy.empty:
        raise RuntimeError("Scraping lieferte keine Zeilen -- Seite nicht erreichbar oder Layout geändert.")
    # When the university's own data source fails, the page keeps answering but shows 0 % for
    # every room (2025-12-09, 2026-09-25, 2026-10-21). Real readings never look like that, not
    # even at night, so treat it as an outage instead of logging it as an empty library.
    if (occupancy["Auslastung (%)"].fillna(0) == 0).all():
        raise RuntimeError("Alle Lesesäle melden 0 % -- Datenquelle der Universität gestört, nichts gespeichert.")

    temp, desc = weather.fetch_current()
    occupancy["Temperatur (°C)"] = temp
    occupancy["Wetterbeschreibung"] = desc
    return occupancy[COLUMNS]


def append_to_buffer(snapshot):
    os.makedirs(os.path.dirname(BUFFER_PATH), exist_ok=True)
    write_header = not os.path.exists(BUFFER_PATH)
    # Explicit date_format, matching the original scraper's ISO 8601 "T" separator --
    # otherwise pandas silently drops the time-of-day for any batch where every row
    # lands exactly on the minute (e.g. the 00:00 cron tick), writing "2026-07-31"
    # instead of "2026-07-31T00:00:00" and breaking downstream date parsing.
    snapshot.to_csv(
        BUFFER_PATH, mode="a", header=write_header, index=False,
        date_format="%Y-%m-%dT%H:%M:%S",
    )


def main():
    load_dotenv()
    snapshot = build_snapshot()
    append_to_buffer(snapshot)
    print(f"[OK] {len(snapshot)} Zeilen zum Buffer hinzugefügt.")


if __name__ == "__main__":
    if fcntl is None:
        main()
    else:
        # Skip (not fail) an overlapping run instead of racing two appends to the same file.
        lock_path = os.path.join(os.path.dirname(__file__), ".log_occupancy.lock")
        lock_file = open(lock_path, "w")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("[SKIP] Vorheriger Lauf läuft noch, überspringe.")
            sys.exit(0)

        try:
            main()
        except Exception as e:
            print(f"[FEHLER] {e}", file=sys.stderr)
            sys.exit(1)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
