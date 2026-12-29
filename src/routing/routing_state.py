"""Mutable router state and the decision log."""

from collections import deque
from dataclasses import dataclass, field

import pandas as pd

FAST, ROBUST = "fast_net", "robust_net"
NORMAL, PROBING = "normal", "probing"
LOG_COLUMNS = ("minute", "timestamp", "event", "from_model", "to_model", "mode", "reason",
               "samples", "fast_mae", "robust_mae", "fast_seconds", "robust_seconds",
               "fast_calls", "robust_calls", "recent_input_alerts")


@dataclass
class RoutingState:
    active_model: str = FAST
    mode: str = NORMAL
    last_switch_minute: int | None = None
    last_probe_minute: int | None = None
    probe_start_minute: int | None = None
    paired: deque = field(default_factory=deque)  # (target, fast error, robust error)
    calls: dict = field(default_factory=lambda: {FAST: 0, ROBUST: 0})
    seconds: dict = field(default_factory=lambda: {FAST: 0.0, ROBUST: 0.0})
    decisions: list = field(default_factory=list)

    def paired_mae(self):
        n = len(self.paired)
        if not n:
            return 0, float("nan"), float("nan")
        return n, sum(p[1] for p in self.paired) / n, sum(p[2] for p in self.paired) / n

    def log(self, minute, event, from_model, to_model, reason, recent_input_alerts):
        samples, fast_mae, robust_mae = self.paired_mae()
        self.decisions.append({
            "minute": minute,
            "timestamp": pd.Timestamp("1970-01-01") + pd.Timedelta(minutes=minute),
            "event": event, "from_model": from_model, "to_model": to_model,
            "mode": self.mode, "reason": reason, "samples": samples,
            "fast_mae": fast_mae, "robust_mae": robust_mae,
            "fast_seconds": self.seconds[FAST], "robust_seconds": self.seconds[ROBUST],
            "fast_calls": self.calls[FAST], "robust_calls": self.calls[ROBUST],
            "recent_input_alerts": recent_input_alerts,
        })

    def decision_frame(self):
        return pd.DataFrame(self.decisions, columns=list(LOG_COLUMNS))
