from datasets import load_dataset
import pandas as pd
import numpy as np

def load_data():
    ds = load_dataset("LaetusH/bibspace")
    return ds['train'].to_pandas()

def basic_feature_conversion(data_orig, mode='normal'):
    data = pd.DataFrame()
    data['Auslastung'] = data_orig['Auslastung (%)'] / 100

    if mode == 'binary':
        for key in sorted(data_orig['Lesesaal'].unique()):
            col = key.replace(' ', '_')
            data[f'Lesesaal_{col}'] = (data_orig['Lesesaal'] == key).astype(int)
    else:
        keys_l = data_orig['Lesesaal'].unique()
        mapping_l = {s: i for i, s in enumerate(keys_l)}
        data['Lesesaal'] = data_orig['Lesesaal'].map(mapping_l)

    data['Temperatur'] = data_orig['Temperatur (°C)']

    if mode == 'binary':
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

    ts = pd.to_datetime(data_orig['Zeitstempel'])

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

def enforce_opening_hours(data):
    faculty_hours = {0: (8, 20), 1: (8, 20), 2: (8, 20), 3: (8, 20), 4: (8, 20), 5: None, 6: None}

    opening_hours = {
        'Allgemeiner Lesesaal': {0: (8, 22), 1: (8, 22), 2: (8, 22), 3: (8, 22), 4: (8, 22), 5: (10, 20), 6: None},
        'Mathematik':    faculty_hours,
        'Physik':        faculty_hours,
        'Biologie':      faculty_hours,
        'Chemie':        {0: (8, 20), 1: (8, 20), 2: (8, 20), 3: (8, 20), 4: (8, 20), 5: (10, 16), 6: None},
        'Recht 1':       {0: (8, 23), 1: (8, 23), 2: (8, 23), 3: (8, 23), 4: (8, 23), 5: (8, 22), 6: (8, 22)},
        'Recht 2':       {0: (8, 20), 1: (8, 20), 2: (8, 20), 3: (8, 20), 4: (8, 20), 5: (10, 18), 6: None},
        'Wirtschaft':    {0: (8, 23), 1: (8, 23), 2: (8, 23), 3: (8, 23), 4: (8, 23), 5: (8, 22), 6: (8, 22)},
        'Philosophicum': {0: (8, 22), 1: (8, 22), 2: (8, 22), 3: (8, 22), 4: (8, 22), 5: (10, 18), 6: (10, 16)},
        'Sport':         faculty_hours,
    }

    def is_open(row):
        t        = pd.Timestamp(row['Zeitstempel'])
        schedule = opening_hours[row['Lesesaal']].get(t.weekday())
        if schedule is None:
            return False
        open_h, close_h = schedule
        return open_h <= t.hour < close_h

    before = len(data)
    data = data[data.apply(is_open, axis=1)].reset_index(drop=True)
    print(f"Removed {before - len(data)} rows outside opening hours ({len(data)} remaining)")
    return data

def basic_preprocessing(data_orig, mode='normal', lag=0, lag_fill='drop', lag_source=None):
    data_orig = data_orig.dropna(axis='index')
    data = basic_feature_conversion(data_orig, mode=mode)
    data = add_vorlesungzeiten(data_orig, data)

    ts = pd.to_datetime(data_orig['Zeitstempel'])
    if mode == 'binary':
        for day in range(7):
            data[f'Wochentag_{day}'] = (ts.dt.dayofweek == day).astype(int)
        for hour in range(24):
            data[f'Stunde_{hour}'] = (ts.dt.hour == hour).astype(int)
    elif mode == 'cyclic':
        data['Wochentag_sin'] = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
        data['Wochentag_cos'] = np.cos(2 * np.pi * ts.dt.dayofweek / 7)
        data['Stunde_sin'] = np.sin(2 * np.pi * ts.dt.hour / 24)
        data['Stunde_cos'] = np.cos(2 * np.pi * ts.dt.hour / 24)
    else:
        data['Wochentag'] = ts.dt.dayofweek
        data['Stunde'] = ts.dt.hour

    lags = [lag] if isinstance(lag, int) and lag > 0 else list(lag)
    if lags:
        ts_hour = ts.dt.floor('h')
        temp = pd.DataFrame({
            'ts':   ts_hour,
            'room': data_orig['Lesesaal'],
            'occ':  data_orig['Auslastung (%)'] / 100,
        }, index=data_orig.index)
        lookup_src = lag_source if lag_source is not None else data_orig
        lookup_ts  = pd.to_datetime(lookup_src['Zeitstempel']).dt.floor('h')
        lookup_temp = pd.DataFrame({
            'ts':   lookup_ts,
            'room': lookup_src['Lesesaal'],
            'occ':  lookup_src['Auslastung (%)'] / 100,
        })
        lookup = lookup_temp.groupby(['room', 'ts'])['occ'].mean()
        for l in lags:
            lag_index = pd.MultiIndex.from_arrays([
                temp['room'],
                temp['ts'] - pd.Timedelta(hours=l),
            ])
            values = lookup.reindex(lag_index).values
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