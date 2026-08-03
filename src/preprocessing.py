from datasets import load_dataset
from functools import lru_cache
import pandas as pd
import numpy as np

def load_data():
    ds = load_dataset("LaetusH/bibspace")
    df = ds['train'].to_pandas()
    # The dataset mixes a few Zeitstempel formats across scraper versions/edits (ISO with
    # "T" vs " " separator, date-only rows with no time component at all) -- format='ISO8601'
    # handles all of them (date-only parses as midnight), and pd.to_datetime's default
    # single-format inference would otherwise raise on the first row that doesn't match.
    # Parsing here (rather than leaving it as strings) also means callers doing
    # `.sort_values('Zeitstempel')` sort chronologically instead of lexicographically,
    # where the mixed separators would otherwise scramble same-day ordering.
    df['Zeitstempel'] = pd.to_datetime(df['Zeitstempel'], format='ISO8601')
    return df

def basic_feature_conversion(data_orig, mode='normal'):
    data = pd.DataFrame()
    data['Auslastung'] = data_orig['Auslastung (%)'] / 100

    if mode in ('binary', 'mixed', 'binary_ordinal'):
        for key in sorted(data_orig['Lesesaal'].unique()):
            col = key.replace(' ', '_')
            data[f'Lesesaal_{col}'] = (data_orig['Lesesaal'] == key).astype(int)
    else:
        keys_l = data_orig['Lesesaal'].unique()
        mapping_l = {s: i for i, s in enumerate(keys_l)}
        data['Lesesaal'] = data_orig['Lesesaal'].map(mapping_l)

    data['Temperatur'] = data_orig['Temperatur (°C)']

    if mode in ('binary', 'mixed', 'binary_ordinal'):
        for key in sorted(data_orig['Wetterbeschreibung'].unique()):
            col = key.replace(' ', '_')
            data[f'Wetter_{col}'] = (data_orig['Wetterbeschreibung'] == key).astype(int)
    else:
        keys_w = data_orig['Wetterbeschreibung'].unique()
        mapping_w = {s: i for i, s in enumerate(keys_w)}
        data['Wetter'] = data_orig['Wetterbeschreibung'].map(mapping_w)

    return data

def add_vorlesungzeiten(data_orig, data):
    vorlesungszeiten = [
        ("2025-04-22", "2025-07-25"),
        ("2025-10-13", "2026-02-06"),
        ("2026-04-13", "2026-07-17"),
        ("2026-10-12", "2027-02-05"),
        ("2027-04-12", "2027-07-16"),
    ]

    ts = pd.to_datetime(data_orig['Zeitstempel'], format='ISO8601')

    def is_vorlesungszeit(t):
        for start, end in vorlesungszeiten:
            if pd.Timestamp(start) <= t <= pd.Timestamp(end):
                return 1
        return 0

    data['Vorlesungszeit'] = ts.map(is_vorlesungszeit)

    change_points = sorted([
        *[pd.Timestamp(start) for start, _ in vorlesungszeiten],
        *[pd.Timestamp(end) + pd.Timedelta(days=1) for _, end in vorlesungszeiten],
    ])

    def relative_to_next_change(t):
        future = [b for b in change_points if b > t]
        past   = [b for b in change_points if b <= t]
        if not future:
            return None
        next_change   = future[0]
        period_start  = past[-1] if past else change_points[0]
        total_days    = (next_change - period_start).total_seconds() / 86400
        remaining     = (next_change - t).total_seconds() / 86400
        return remaining / total_days

    data['Aenderung'] = ts.map(relative_to_next_change)
    
    return data

@lru_cache(maxsize=None)
def _easter_sunday(year):
    """Gregorian Easter Sunday via the Gauss algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year=year, month=month, day=day)


@lru_cache(maxsize=None)
def _fasching_dienstag(year):
    return (_easter_sunday(year) - pd.Timedelta(days=47)).date()


@lru_cache(maxsize=None)
def _closed_dates(year):
    """Dates the library is closed all day: legal holidays (Bavaria/Regensburg)
    plus Karsamstag, Pfingstsamstag, 24.12. and 31.12."""
    easter = _easter_sunday(year)
    dates = [
        pd.Timestamp(year, 1, 1),                     # Neujahr
        pd.Timestamp(year, 1, 6),                     # Heilige Drei Könige
        easter - pd.Timedelta(days=2),                # Karfreitag
        easter - pd.Timedelta(days=1),                # Karsamstag
        easter,                                       # Ostersonntag
        easter + pd.Timedelta(days=1),                # Ostermontag
        pd.Timestamp(year, 5, 1),                     # Tag der Arbeit
        easter + pd.Timedelta(days=39),               # Christi Himmelfahrt
        easter + pd.Timedelta(days=48),               # Pfingstsamstag
        easter + pd.Timedelta(days=49),               # Pfingstsonntag
        easter + pd.Timedelta(days=50),               # Pfingstmontag
        easter + pd.Timedelta(days=60),               # Fronleichnam
        pd.Timestamp(year, 8, 15),                    # Mariä Himmelfahrt
        pd.Timestamp(year, 10, 3),                    # Tag der Deutschen Einheit
        pd.Timestamp(year, 11, 1),                    # Allerheiligen
        pd.Timestamp(year, 12, 24),                   # Heiligabend
        pd.Timestamp(year, 12, 25),                   # 1. Weihnachtsfeiertag
        pd.Timestamp(year, 12, 26),                   # 2. Weihnachtsfeiertag
        pd.Timestamp(year, 12, 31),                   # Silvester
    ]
    return frozenset(d.date() for d in dates)


_FASCHING_EXTENDED_ROOMS = {'Philosophicum', 'Recht 1', 'Wirtschaft', 'Recht 2'}


_FACULTY_HOURS = {0: (8, 20), 1: (8, 20), 2: (8, 20), 3: (8, 20), 4: (8, 20), 5: None, 6: None}

OPENING_HOURS = {
    'Allgemeiner Lesesaal': {0: (8, 22), 1: (8, 22), 2: (8, 22), 3: (8, 22), 4: (8, 22), 5: (10, 20), 6: None},
    'Mathematik':    _FACULTY_HOURS,
    'Physik':        _FACULTY_HOURS,
    'Biologie':      _FACULTY_HOURS,
    'Chemie':        {0: (8, 20), 1: (8, 20), 2: (8, 20), 3: (8, 20), 4: (8, 20), 5: (10, 16), 6: None},
    'Recht 1':       {0: (8, 23), 1: (8, 23), 2: (8, 23), 3: (8, 23), 4: (8, 23), 5: (8, 22), 6: (8, 22)},
    'Recht 2':       {0: (8, 20), 1: (8, 20), 2: (8, 20), 3: (8, 20), 4: (8, 20), 5: (10, 18), 6: None},
    'Wirtschaft':    {0: (8, 23), 1: (8, 23), 2: (8, 23), 3: (8, 23), 4: (8, 23), 5: (8, 22), 6: (8, 22)},
    'Philosophicum': {0: (8, 22), 1: (8, 22), 2: (8, 22), 3: (8, 22), 4: (8, 22), 5: (10, 18), 6: (10, 16)},
    'Sport':         _FACULTY_HOURS,
}

def is_within_opening_hours(room, timestamp):
    timestamp = pd.Timestamp(timestamp)
    date = timestamp.date()

    if date in _closed_dates(timestamp.year):
        return False

    schedule = OPENING_HOURS[room].get(timestamp.weekday())
    if schedule is None:
        return False
    open_h, close_h = schedule

    if date == _fasching_dienstag(timestamp.year):
        close_h = min(close_h, 18 if room in _FASCHING_EXTENDED_ROOMS else 12)

    return open_h <= timestamp.hour < close_h

def enforce_opening_hours(data):
    def is_open(row):
        return is_within_opening_hours(row['Lesesaal'], pd.Timestamp(row['Zeitstempel']))

    before = len(data)
    data = data[data.apply(is_open, axis=1)].reset_index(drop=True)
    print(f"Removed {before - len(data)} rows outside opening hours ({len(data)} remaining)")
    return data

def impute_hourly_gaps(data_orig, threshold=0):
    """Fill short gaps between consecutive readings of the same room.

    Wherever two consecutive real readings of a room are more than an hour apart but at most
    `threshold` hours apart, one synthetic row is inserted for each whole hour strictly between
    them. Numeric columns (Auslastung, Temperatur) are linearly interpolated between the two
    surrounding readings; non-numeric columns (Farbe, Wetterbeschreibung) take the earlier
    reading's value, since they can't be meaningfully interpolated.

    threshold=0 (default) disables this and returns data_orig unchanged.
    """
    if threshold <= 0:
        return data_orig

    data_orig = data_orig.copy()
    data_orig['Zeitstempel'] = pd.to_datetime(data_orig['Zeitstempel'], format='ISO8601')

    numeric_cols = data_orig.select_dtypes(include=[np.number]).columns.tolist()
    other_cols = [c for c in data_orig.columns if c not in numeric_cols and c not in ('Zeitstempel', 'Lesesaal')]

    synthetic_rows = []
    for room, sub in data_orig.groupby('Lesesaal'):
        sub = sub.sort_values('Zeitstempel').reset_index(drop=True)
        for i in range(len(sub) - 1):
            t0, t1 = sub.loc[i, 'Zeitstempel'], sub.loc[i + 1, 'Zeitstempel']
            gap_hours = (t1 - t0).total_seconds() / 3600
            if gap_hours <= 1 or gap_hours > threshold:
                continue

            missing_hours = pd.date_range(t0.ceil('h'), t1.floor('h'), freq='h')
            missing_hours = missing_hours[(missing_hours > t0) & (missing_hours < t1)]
            for t in missing_hours:
                frac = (t - t0).total_seconds() / (t1 - t0).total_seconds()
                row = {'Zeitstempel': t, 'Lesesaal': room}
                for col in numeric_cols:
                    row[col] = sub.loc[i, col] + frac * (sub.loc[i + 1, col] - sub.loc[i, col])
                for col in other_cols:
                    row[col] = sub.loc[i, col]
                synthetic_rows.append(row)

    if not synthetic_rows:
        return data_orig

    synthetic_df = pd.DataFrame(synthetic_rows)
    combined = pd.concat([data_orig, synthetic_df], ignore_index=True)
    return combined.sort_values('Zeitstempel').reset_index(drop=True)


def basic_preprocessing(data_orig, mode='normal', lag=0, lag_fill='drop', lag_source=None, impute_threshold=0,
                         calendar_week=False):
    data_orig = data_orig.dropna(axis='index')
    data_orig = impute_hourly_gaps(data_orig, threshold=impute_threshold)
    data = basic_feature_conversion(data_orig, mode=mode)
    data = add_vorlesungzeiten(data_orig, data)

    ts = pd.to_datetime(data_orig['Zeitstempel'], format='ISO8601')
    if mode == 'binary':
        for day in range(7):
            data[f'Wochentag_{day}'] = (ts.dt.dayofweek == day).astype(int)
        for hour in range(24):
            data[f'Stunde_{hour}'] = (ts.dt.hour == hour).astype(int)
    elif mode in ('cyclic', 'mixed'):
        data['Wochentag_sin'] = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
        data['Wochentag_cos'] = np.cos(2 * np.pi * ts.dt.dayofweek / 7)
        data['Stunde_sin'] = np.sin(2 * np.pi * ts.dt.hour / 24)
        data['Stunde_cos'] = np.cos(2 * np.pi * ts.dt.hour / 24)
    else:
        data['Wochentag'] = ts.dt.dayofweek
        data['Stunde'] = ts.dt.hour

    if calendar_week:
        week = ts.dt.isocalendar().week.astype(int)
        if mode in ('cyclic', 'mixed'):
            data['Kalenderwoche_sin'] = np.sin(2 * np.pi * week / 52)
            data['Kalenderwoche_cos'] = np.cos(2 * np.pi * week / 52)
        else:
            data['Kalenderwoche'] = week

    lags = [lag] if isinstance(lag, int) and lag > 0 else list(lag)
    if lags:
        zero_outside_hours = isinstance(lag_source, str) and lag_source == 'zero_outside_hours'
        ts_hour = ts.dt.floor('h')
        temp = pd.DataFrame({
            'ts':   ts_hour,
            'room': data_orig['Lesesaal'],
            'occ':  data_orig['Auslastung (%)'] / 100,
        }, index=data_orig.index)
        lookup_src = data_orig if (lag_source is None or zero_outside_hours) else lag_source
        lookup_ts  = pd.to_datetime(lookup_src['Zeitstempel'], format='ISO8601').dt.floor('h')
        lookup_temp = pd.DataFrame({
            'ts':   lookup_ts,
            'room': lookup_src['Lesesaal'],
            'occ':  lookup_src['Auslastung (%)'] / 100,
        })
        lookup = lookup_temp.groupby(['room', 'ts'])['occ'].mean()
        for l in lags:
            lag_ts = temp['ts'] - pd.Timedelta(hours=l)
            lag_index = pd.MultiIndex.from_arrays([temp['room'], lag_ts])
            values = lookup.reindex(lag_index).values
            if zero_outside_hours:
                outside = np.array([
                    not is_within_opening_hours(room, ts)
                    for room, ts in zip(temp['room'], lag_ts)
                ])
                values = np.where(outside, 0, values)
            if lag_fill == 'indicator':
                data[f'Auslastung_lag_{l}_known'] = (~np.isnan(values)).astype(int)
                data[f'Auslastung_lag_{l}'] = np.where(np.isnan(values), 0, values)
            else:
                data[f'Auslastung_lag_{l}'] = values
        if lag_fill == 'drop':
            data = data.dropna(subset=[f'Auslastung_lag_{l}' for l in lags])

    return data


def chronological_split(features, outcome, train_size=0.7):
    cutoff = int(len(features) * train_size)
    return (
        features.iloc[:cutoff], features.iloc[cutoff:],
        outcome.iloc[:cutoff],  outcome.iloc[cutoff:],
    )


def chronological_splits(features, outcome, n_splits=5, n_blocks=None, embargo=0, random_state=None):
    """Blocked cross-validation with randomly held-out chronological blocks.

    `features`/`outcome` are assumed to already be sorted chronologically. The data is
    partitioned into `n_blocks` contiguous blocks; each fold randomly holds out one distinct
    block as the test set and trains on the rest. Unlike an expanding-window split, this
    doesn't always test on the same (most recent) slice, and test folds stay a fixed size
    instead of shrinking as train_size grows.

    `embargo` rows are dropped from training on each side of the held-out block, since
    lagged/interpolated features near the boundary would otherwise leak test information
    into training (or vice versa).

    `n_blocks` defaults to `n_splits`, i.e. every block is used exactly once (in random
    order). Pass `n_blocks` > `n_splits` to hold out only a random subset of blocks.
    """
    n_blocks = n_blocks or n_splits
    if n_blocks < n_splits:
        raise ValueError("n_blocks must be >= n_splits")

    n = len(features)
    bounds = np.linspace(0, n, n_blocks + 1).astype(int)
    blocks = [np.arange(bounds[i], bounds[i + 1]) for i in range(n_blocks)]

    rng = np.random.default_rng(random_state)
    test_block_ids = rng.choice(n_blocks, size=n_splits, replace=False)

    for b in test_block_ids:
        test_idx = blocks[b]
        lo, hi = test_idx[0], test_idx[-1]
        train_idx = np.concatenate([
            np.arange(0, max(0, lo - embargo)),
            np.arange(min(n, hi + 1 + embargo), n),
        ])
        yield (
            features.iloc[train_idx], features.iloc[test_idx],
            outcome.iloc[train_idx],  outcome.iloc[test_idx],
        )