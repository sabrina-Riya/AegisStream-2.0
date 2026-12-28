"""Structured alerts. An alert records an observation; it triggers nothing."""

from dataclasses import asdict, dataclass

import pandas as pd

INPUT_DRIFT = "input_drift"
ERROR_DRIFT = "error_drift"
COLUMNS = ("timestamp", "drift_type", "monitor", "signal", "value", "threshold", "reason")


@dataclass(frozen=True)
class AlertConfig:
    cooldown_minutes: int = 1440  # per (drift type, monitor, signal)


@dataclass(frozen=True)
class Alert:
    timestamp: pd.Timestamp
    drift_type: str
    monitor: str
    signal: str
    value: float
    threshold: float
    reason: str


class AlertManager:
    def __init__(self, config=AlertConfig()):
        self.config = config
        self.alerts = []
        self._last = {}

    def raise_alert(self, minute, drift_type, monitor, signal, value, threshold, reason):
        """Record unless the same source alerted within the cooldown."""
        if drift_type not in (INPUT_DRIFT, ERROR_DRIFT):
            raise ValueError(f"unknown drift type: {drift_type}")
        key = (drift_type, monitor, signal)
        if key in self._last and minute - self._last[key] < self.config.cooldown_minutes:
            return False
        self._last[key] = minute
        stamp = pd.Timestamp("1970-01-01") + pd.Timedelta(minutes=minute)
        self.alerts.append(Alert(stamp, drift_type, monitor, signal, float(value),
                                 float(threshold), reason))
        return True

    def to_frame(self):
        return pd.DataFrame([asdict(a) for a in self.alerts], columns=list(COLUMNS))
