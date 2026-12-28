"""Monitoring tests on generated inputs, not real data."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from scripts.run_drift_analysis import compare
from src.data import schema
from src.monitoring.alert_manager import ERROR_DRIFT, INPUT_DRIFT, AlertConfig, AlertManager
from src.monitoring.drift_detector import AdaptiveWindow, PageHinkley
from src.monitoring.error_monitor import ErrorMonitor, ErrorMonitorConfig, ErrorReference
from src.monitoring.input_monitor import InputMonitor, InputMonitorConfig, ks_statistic
from src.streaming.replay_engine import ReplayEngine
from src.streaming.stream_reader import StreamReader

SMALL_INPUT = InputMonitorConfig(window_minutes=200, stride_minutes=20, z_threshold=5.0,
                                 ks_quantile=1.0)
SMALL_ERROR = ErrorMonitorConfig(window_minutes=60, stride_minutes=10, detector_block=5)


def input_monitor(alerts):
    training = np.random.default_rng(0).standard_normal((200 * 100, 1))
    return InputMonitor.from_training(["x"], training, alerts, SMALL_INPUT)


def feed(monitor, values):
    for minute, value in enumerate(values):
        monitor.update(minute, np.array([value]))


def test_ks_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = np.sort(rng.integers(0, 20, 500).astype(float)), rng.integers(3, 25, 300).astype(float)
    assert ks_statistic(a, b) == pytest.approx(ks_2samp(a, b).statistic)


def test_stationary_inputs_raise_almost_nothing():
    alerts = AlertManager()
    monitor = input_monitor(alerts)
    feed(monitor, np.random.default_rng(1).standard_normal(1000))
    assert monitor.checks > 0
    # Thresholds are empirical, so an occasional chance KS crossing is possible.
    assert len(alerts.alerts) <= 1
    assert all(alert.signal == "x:ks" for alert in alerts.alerts)


def test_sudden_input_shift_is_logged_as_input_drift_only():
    alerts = AlertManager()
    values = np.random.default_rng(1).standard_normal(1200)
    values[600:] += 3
    feed(input_monitor(alerts), values)
    log = alerts.to_frame()
    assert len(log) and set(log["drift_type"]) == {INPUT_DRIFT}
    assert log["timestamp"].min() >= pd.Timestamp("1970-01-01 10:00")


def test_sparse_window_is_not_judged():
    alerts = AlertManager()
    values = np.full(1000, np.nan)
    values[::2] = 50.0
    feed(input_monitor(alerts), values)
    assert not alerts.alerts


def test_alert_cooldown_and_types():
    alerts = AlertManager(AlertConfig(cooldown_minutes=10))
    args = (ERROR_DRIFT, "m", "s", 1.0, 0.5, "r")
    assert alerts.raise_alert(0, *args) and not alerts.raise_alert(9, *args)
    assert alerts.raise_alert(10, *args)
    with pytest.raises(ValueError):
        alerts.raise_alert(20, "drift", "m", "s", 1.0, 0.5, "r")


def test_error_monitor_rejects_wrong_alignment_and_missing_values():
    monitor = ErrorMonitor(ErrorReference(1.0, 0.0, 1.0), AlertManager(), SMALL_ERROR)
    with pytest.raises(ValueError):
        monitor.update(0, 14, 1.0, 1.0)
    with pytest.raises(ValueError):
        monitor.update(0, 15, 1.0, np.nan)
    assert monitor.updates == 0


def test_error_alert_waits_for_the_t_plus_15_actual():
    """The level jumps at row 300; 'predict the latest value' is wrong from then on."""
    df = pd.DataFrame({"timestamp": pd.date_range("1970-01-01", periods=600, freq="min")})
    for name in schema.MEASUREMENT_COLUMNS:
        df[name] = 1.0
    # A square wave after row 300 keeps the 15-minute-ahead error large.
    df.loc[300:, "Global_active_power"] = 1.0 + 4.0 * ((np.arange(300) // 15) % 2 == 0)

    alerts, seen, current = AlertManager(), [], []
    monitor = ErrorMonitor(ErrorReference(0.5, 0.0, 1.0), alerts, SMALL_ERROR)

    def on_resolved(origin, target, predicted, actual):
        assert target == len(current) and origin == target - 15  # row arriving now
        seen.append(target)
        monitor.update(origin, target, predicted, actual)

    ReplayEngine(lambda features: features[0]).run(
        StreamReader(df), on_resolved=on_resolved,
        on_observation=lambda minute, values: current.append(minute))
    assert seen[0] == 59 + 15
    log = alerts.to_frame()
    assert len(log) and set(log["drift_type"]) == {ERROR_DRIFT}
    assert log["timestamp"].min() >= pd.Timestamp("1970-01-01 05:00")


@pytest.mark.parametrize("make", [PageHinkley, AdaptiveWindow])
def test_detectors_stationary_and_sudden_shift(make):
    values = np.random.default_rng(2).standard_normal(4000)
    detector = make()
    assert not any(detector.update(v) for v in values)
    values[2000:] += 2
    detector = make()
    alarms = [i for i, v in enumerate(values) if detector.update(v)]
    assert alarms and 2000 <= alarms[0] < 2200


def test_adaptive_window_memory_is_bounded():
    detector = AdaptiveWindow()
    for value in np.zeros(20_000):
        detector.update(value)
    assert len(detector.blocks) <= detector.config.max_blocks


def test_comparison_metrics():
    out = compare(2, scenarios=("stationary", "sudden_shift"))
    assert len(out) == 12
    still = out[out["scenario"] == "stationary"]
    assert still["missed_changes"].isna().all() and still["median_delay_steps"].isna().all()
    assert (out[out["scenario"] == "sudden_shift"]["missed_changes"] == 0).all()
    assert (out["mean_ms_per_step"] > 0).all()
