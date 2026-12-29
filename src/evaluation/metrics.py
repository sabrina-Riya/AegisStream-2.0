"""Metrics shared by experiments and reports."""

import numpy as np
import pandas as pd

from src.uncertainty import metrics as interval_metrics

ALERT_KEY = ["timestamp", "drift_type", "monitor", "signal"]


def point_errors(actual, predicted):
    """MAE and RMSE over pairs where both values are finite."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    keep = np.isfinite(actual) & np.isfinite(predicted)
    if not keep.any():
        return {"scored": 0, "mae_kw": np.nan, "rmse_kw": np.nan}
    difference = predicted[keep] - actual[keep]
    return {"scored": int(keep.sum()), "mae_kw": float(np.abs(difference).mean()),
            "rmse_kw": float(np.sqrt(np.square(difference).mean()))}


def new_alerts(alerts, natural_alerts):
    """Alerts in the disturbed run that the natural run did not raise."""
    if not len(alerts):
        return alerts
    seen = set(map(tuple, natural_alerts[ALERT_KEY].to_numpy().tolist()))
    keep = [tuple(row) not in seen for row in alerts[ALERT_KEY].to_numpy().tolist()]
    return alerts[keep]


def detection(alerts, natural_alerts, onset, window_minutes):
    """Delay to the first new alert after an injected onset, per drift type."""
    fresh = new_alerts(alerts, natural_alerts)
    end = onset + pd.Timedelta(minutes=window_minutes)
    out = {}
    for kind in ("input_drift", "error_drift"):
        times = fresh.loc[fresh["drift_type"] == kind, "timestamp"] if len(fresh) else []
        hits = [t for t in times if onset <= t <= end]
        out[f"{kind}_missed"] = not hits
        out[f"{kind}_delay_min"] = (min(hits) - onset) / pd.Timedelta(minutes=1) if hits else np.nan
    out["alerts_before_onset"] = int((alerts["timestamp"] < onset).sum()) if len(alerts) else 0
    return out


def switching_frequency(switches, start, end):
    """Switches per 30 days of evaluated time."""
    days = (end - start) / pd.Timedelta(days=1)
    return 30 * switches / days if days > 0 else np.nan


def interval_summary(frame, prefix):
    """Coverage and width for columns <prefix>_lower / <prefix>_upper."""
    out = interval_metrics.summarise(frame["timestamp"], frame["actual"],
                                     frame[f"{prefix}_lower"], frame[f"{prefix}_upper"])
    names = ("coverage", "mean_width_kw", "infinite_fraction", "rolling_day_coverage_min",
             "hour_coverage_min")
    return {f"{prefix}_{name}": out[name] for name in names}
