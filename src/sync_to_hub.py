"""Pushes whatever `log_occupancy.py` has buffered locally to the LaetusH/bibspace dataset
on Hugging Face, then clears the buffer. Meant to run on its own, much less frequent
schedule (e.g. once a day) -- the two scripts are split so scraping every 10 minutes doesn't
imply a dataset upload every 10 minutes.
"""

import os
import sys

import pandas as pd
from datasets import Dataset, load_dataset
from dotenv import load_dotenv

REPO_ID = "LaetusH/bibspace"
BUFFER_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "live", "lesesaal_auslastung.csv")
PENDING_PATH = BUFFER_PATH + ".pending"

try:
    import fcntl
except ImportError:
    fcntl = None  # Windows dev machines -- locking is only needed on the cron-driven VPS.


def claim_pending_batch():
    """Atomically hands the buffer off for pushing so `log_occupancy.py` can keep appending
    to a fresh file without racing this script's read. If a `.pending` file already exists,
    a previous sync claimed a batch but failed to push it -- retry that one before claiming
    anything new, so nothing gets skipped or reordered."""
    if os.path.exists(PENDING_PATH):
        return
    if os.path.exists(BUFFER_PATH):
        os.rename(BUFFER_PATH, PENDING_PATH)


def push_pending_batch(token):
    pending = pd.read_csv(PENDING_PATH)
    if pending.empty:
        os.remove(PENDING_PATH)
        print("[SKIP] Nichts zu synchronisieren.")
        return

    existing = load_dataset(REPO_ID, split="train", token=token).to_pandas()
    combined = pd.concat([existing, pending], ignore_index=True)
    Dataset.from_pandas(combined, preserve_index=False).push_to_hub(REPO_ID, token=token)

    os.remove(PENDING_PATH)  # only drop it once the push actually succeeded
    print(f"[OK] {len(pending)} Zeilen zu {REPO_ID} hinzugefügt.")


def main():
    load_dotenv()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN ist nicht gesetzt. Als Umgebungsvariable oder in einer .env-Datei hinterlegen.")

    claim_pending_batch()
    if not os.path.exists(PENDING_PATH):
        print("[SKIP] Nichts zu synchronisieren.")
        return

    push_pending_batch(token)


if __name__ == "__main__":
    if fcntl is None:
        main()
    else:
        lock_path = os.path.join(os.path.dirname(__file__), ".sync_to_hub.lock")
        lock_file = open(lock_path, "w")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("[SKIP] Vorheriger Sync läuft noch, überspringe.")
            sys.exit(0)

        try:
            main()
        except Exception as e:
            print(f"[FEHLER] {e}", file=sys.stderr)
            sys.exit(1)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
