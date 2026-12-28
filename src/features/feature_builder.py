"""Features for timestamp t, using only observations from t-59 minutes to t.

All offsets are in clock minutes, not row positions: the data is first placed on
a complete 1-minute grid, so an absent row behaves like a missing value.
Nothing is interpolated or filled. See docs/features.md for definitions.
"""

import numpy as np
import pandas as pd

from src.data import schema

TARGET_SOURCE = "Global_active_power"
HISTORY_MINUTES = 60  # t-59 .. t inclusive
POWER_LAGS = (0, 1, 5, 15, 30, 59)
OTHER_COLUMNS = (
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
)
OTHER_LAGS = (0, 15)
ROLLING_WINDOWS = (15, 60)
MINUTE = pd.Timedelta(minutes=1)


def check_timestamps(df):
    """Require naive, unique, increasing timestamps on whole minutes."""
    stamps = df[schema.TIMESTAMP_COLUMN]
    if df.empty:
        raise ValueError("DataFrame is empty")
    if not pd.api.types.is_datetime64_dtype(stamps.dtype) or stamps.isna().any():
        raise ValueError("timestamp must be timezone-naive datetimes with no gaps")
    if not (stamps.is_monotonic_increasing and stamps.is_unique):
        raise ValueError("timestamps must be unique and increasing")
    if not stamps.eq(stamps.dt.floor("min")).all():
        raise ValueError("timestamps must fall on whole minutes")
    return pd.DatetimeIndex(stamps)


def minute_grid(index):
    return pd.date_range(index[0], index[-1], freq=MINUTE)


def build_features(df):
    """One feature row per input row, indexed by timestamp t.

    A feature is NaN if any observation it needs is missing or before the data.
    """
    index = check_timestamps(df)
    columns = [TARGET_SOURCE, *OTHER_COLUMNS]
    grid = df.set_index(index)[columns].reindex(minute_grid(index))
    grid = grid.where(np.isfinite(grid))  # treat infinities as missing

    features = {}
    power = grid[TARGET_SOURCE]
    for lag in POWER_LAGS:
        features[f"{TARGET_SOURCE}_lag_{lag}"] = power.shift(lag)
    for name in OTHER_COLUMNS:
        for lag in OTHER_LAGS:
            features[f"{name}_lag_{lag}"] = grid[name].shift(lag)
    for window in ROLLING_WINDOWS:
        # Trailing window ending at t; every minute in it must be present.
        rolling = power.rolling(window, min_periods=window)
        features[f"{TARGET_SOURCE}_mean_{window}"] = rolling.mean()
        features[f"{TARGET_SOURCE}_std_{window}"] = rolling.std()  # sample std

    out = pd.DataFrame(features).reindex(index)
    angle = 2 * np.pi * (index.hour * 60 + index.minute) / 1440
    out["hour"] = index.hour
    out["hour_sin"] = np.sin(angle)
    out["hour_cos"] = np.cos(angle)
    out["day_of_week"] = index.day_of_week  # Monday = 0
    out["is_weekend"] = (index.day_of_week >= 5).astype("int8")
    out.index.name = schema.TIMESTAMP_COLUMN
    return out
