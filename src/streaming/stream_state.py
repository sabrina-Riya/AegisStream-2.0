"""60-minute history and causal features, matching feature_builder.py."""

import numpy as np

from src.features.feature_builder import (
    HISTORY_MINUTES,
    OTHER_COLUMNS,
    OTHER_LAGS,
    POWER_LAGS,
    ROLLING_WINDOWS,
    TARGET_SOURCE,
)

from .stream_reader import STREAM_COLUMNS

FEATURE_NAMES = (
    *(f"{TARGET_SOURCE}_lag_{lag}" for lag in POWER_LAGS),
    *(f"{name}_lag_{lag}" for name in OTHER_COLUMNS for lag in OTHER_LAGS),
    *(f"{TARGET_SOURCE}_{stat}_{w}" for w in ROLLING_WINDOWS for stat in ("mean", "std")),
    "hour", "hour_sin", "hour_cos", "day_of_week", "is_weekend",
)


class StreamState:
    """Ring buffer with one slot per clock minute. Unseen minutes are NaN."""

    def __init__(self):
        self._buffer = np.full((HISTORY_MINUTES, len(STREAM_COLUMNS)), np.nan)
        self.last_minute = None

    @property
    def nbytes(self):
        return self._buffer.nbytes

    def update(self, observation):
        minute, values = observation
        if self.last_minute is not None:
            if minute <= self.last_minute:
                raise ValueError("observations must have strictly increasing timestamps")
            # Clear slots for minutes that never arrived.
            for skipped in range(max(self.last_minute + 1, minute - HISTORY_MINUTES), minute):
                self._buffer[skipped % HISTORY_MINUTES] = np.nan
        if len(values) != len(STREAM_COLUMNS):
            raise ValueError("unexpected number of values")
        slot = self._buffer[minute % HISTORY_MINUTES]
        slot[:] = values
        slot[~np.isfinite(slot)] = np.nan
        self.last_minute = minute

    def features(self):
        """The 25 features at the latest minute t, in FEATURE_NAMES order."""
        if self.last_minute is None:
            raise ValueError("no observations yet")
        t = self.last_minute
        # Oldest to newest: history[-1] is t, history[-1 - k] is t-k.
        history = self._buffer[np.arange(t - HISTORY_MINUTES + 1, t + 1) % HISTORY_MINUTES]
        power = history[:, 0]
        out = [power[-1 - lag] for lag in POWER_LAGS]
        for column in range(1, len(STREAM_COLUMNS)):
            out += [history[-1 - lag, column] for lag in OTHER_LAGS]
        for window in ROLLING_WINDOWS:
            part = power[-window:]
            out += [part.mean(), part.std(ddof=1)]  # NaN if any minute is missing
        minute_of_day = t % 1440
        angle = 2 * np.pi * minute_of_day / 1440
        day = (t // 1440 + 3) % 7  # 1970-01-01 was a Thursday; Monday = 0
        out += [minute_of_day // 60, np.sin(angle), np.cos(angle), day, int(day >= 5)]
        return np.array(out, dtype="float64")
