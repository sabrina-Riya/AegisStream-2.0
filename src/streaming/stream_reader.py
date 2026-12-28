"""Yield observations one at a time, in timestamp order."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from src.data import schema
from src.features.feature_builder import OTHER_COLUMNS, TARGET_SOURCE

STREAM_COLUMNS = (TARGET_SOURCE, *OTHER_COLUMNS)


class Observation(NamedTuple):
    minute: int  # whole minutes since 1970-01-01, timezone-naive
    values: np.ndarray  # in STREAM_COLUMNS order; NaN means missing


def to_minute(timestamp):
    stamp = pd.Timestamp(timestamp)
    if stamp != stamp.floor("min"):
        raise ValueError(f"timestamp is not on a whole minute: {stamp}")
    return (stamp - pd.Timestamp("1970-01-01")) // pd.Timedelta(minutes=1)


def to_timestamp(minute):
    return pd.Timestamp("1970-01-01") + pd.Timedelta(minutes=minute)


class StreamReader:
    """Rows of a loaded DataFrame with start <= timestamp <= end. Never sorts."""

    def __init__(self, df, start=None, end=None):
        stamps = df[schema.TIMESTAMP_COLUMN]
        keep = np.ones(len(df), dtype=bool)
        if start is not None:
            keep &= (stamps >= start).to_numpy()
        if end is not None:
            keep &= (stamps <= end).to_numpy()
        nanos = stamps[keep].to_numpy().astype("datetime64[ns]").astype("int64")
        if (nanos % 60_000_000_000).any():
            raise ValueError("timestamps must fall on whole minutes")
        self._minutes = nanos // 60_000_000_000
        self._values = df.loc[keep, list(STREAM_COLUMNS)].to_numpy(dtype="float64")

    def __len__(self):
        return len(self._minutes)

    def __iter__(self):
        for minute, values in zip(self._minutes, self._values):
            yield Observation(int(minute), values)
