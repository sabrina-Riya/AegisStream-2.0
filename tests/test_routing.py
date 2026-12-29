"""Router tests with scripted model errors. Actual values are zero, so a model's
prediction equals its error."""

import numpy as np
import pandas as pd
import pytest

from src.data import schema
from src.monitoring.alert_manager import ERROR_DRIFT, INPUT_DRIFT, AlertConfig, AlertManager
from src.routing.model_router import ModelRouter
from src.routing.routing_state import FAST, NORMAL, PROBING, ROBUST
from src.routing.switching_policy import SwitchingPolicyConfig
from src.streaming.replay_engine import ReplayEngine
from src.streaming.stream_reader import StreamReader

CONFIG = SwitchingPolicyConfig(probe_window=60, min_resolved_samples=30,
                               min_mae_improvement=0.1, switch_back_margin=0.02,
                               cooldown_minutes=100, error_alert_lookback_minutes=10)


def simulate(minutes, fast, robust, alert_at=None, config=CONFIG, threshold=10.0, **options):
    """fast / robust: minute of the prediction -> error. alert_at: {minute: type}."""
    alerts = AlertManager(AlertConfig(cooldown_minutes=0))
    router = ModelRouter(lambda m: fast(int(m[0])), lambda m: robust(int(m[0])), alerts,
                         threshold, config, **options)
    served = []
    for now in range(minutes):
        if now >= 15:
            router.on_resolved(now - 15, now, served[now - 15], 0.0)
        if now in (alert_at or {}):
            alerts.raise_alert(now, alert_at[now], "test", "x", 1.0, 0.0, "scripted")
        router.on_observation(now)
        served.append(router.predict(np.array([now])))
    return router, served


def events(router, kind=None):
    return [d for d in router.state.decisions if kind is None or d["event"] == kind]


def constant(value):
    return lambda minute: value


def test_no_drift_never_calls_robust():
    router, _ = simulate(500, constant(0.5), constant(0.1))
    assert router.state.calls == {FAST: 500, ROBUST: 0}
    assert router.state.active_model == FAST and not events(router)


def test_input_drift_alone_does_nothing():
    router, _ = simulate(500, constant(0.5), constant(0.1), {100: INPUT_DRIFT, 300: INPUT_DRIFT})
    assert router.state.calls[ROBUST] == 0 and not events(router)


def test_switches_when_robust_is_clearly_better():
    router, served = simulate(300, constant(0.5), constant(0.1), {100: ERROR_DRIFT})
    start, switch = events(router)[:2]
    assert (start["event"], start["minute"]) == ("probe_start", 100)
    # First pair is predicted at 100 and resolves at 115; the 30th at 144.
    assert (switch["to_model"], switch["minute"], switch["samples"]) == (ROBUST, 144, 30)
    assert served[143] == 0.5 and served[144] == 0.1
    assert switch["fast_seconds"] >= 0 and switch["robust_calls"] > 0


@pytest.mark.parametrize("robust_error", [0.8, 0.45])
def test_stays_on_fast_without_enough_improvement(robust_error):
    router, served = simulate(400, constant(0.5), constant(robust_error), {100: ERROR_DRIFT})
    assert [d["event"] for d in events(router)] == ["probe_start", "probe_end"]
    assert router.state.active_model == FAST and router.state.mode == NORMAL
    assert set(served) == {0.5}
    assert router.state.calls[ROBUST] < 100  # stops calling after the probe


def test_waits_for_minimum_samples():
    router, _ = simulate(144, constant(0.5), constant(0.1), {100: ERROR_DRIFT})
    assert router.state.active_model == FAST and router.state.mode == PROBING
    assert len(router.state.paired) == 29


def test_rolling_mae_above_reference_starts_a_probe():
    router, _ = simulate(200, constant(0.5), constant(0.1), threshold=0.4,
                         mae_window_minutes=60, mae_min_samples=20)
    assert events(router)[0]["reason"] == "fast_rolling_mae_above_reference"
    assert router.state.active_model == ROBUST


def test_recovery_switches_back_after_cooldown():
    fast = lambda m: 0.5 if m < 200 else 0.1
    router, served = simulate(600, fast, constant(0.1), {100: ERROR_DRIFT})
    to_robust, to_fast = events(router, "switch")
    assert to_fast["to_model"] == FAST and to_fast["reason"] == "robust_advantage_gone"
    assert to_fast["minute"] - to_robust["minute"] >= CONFIG.cooldown_minutes
    calls = router.state.calls[ROBUST]
    assert router.state.mode == NORMAL and served[-1] == 0.1 and calls < 500


def test_switch_back_on_fast_mae_threshold():
    config = SwitchingPolicyConfig(**{**CONFIG.__dict__, "switch_back_mae_threshold": 0.3})
    fast = lambda m: 0.5 if m < 200 else 0.25
    router, _ = simulate(600, fast, constant(0.05), {100: ERROR_DRIFT}, config)
    assert events(router, "switch")[-1]["reason"] == "fast_mae_recovered"


def test_cooldown_prevents_thrashing():
    """The better model flips every 40 minutes and alerts keep coming."""
    flip = lambda m: (m // 40) % 2
    fast = lambda m: 0.6 if flip(m) else 0.1
    robust = lambda m: 0.1 if flip(m) else 0.6
    alerts = {m: ERROR_DRIFT for m in range(100, 1500, 5)}
    router, _ = simulate(1500, fast, robust, alerts)
    for kind in ("switch", "probe_start"):
        times = [d["minute"] for d in events(router, kind)]
        assert all(b - a >= CONFIG.cooldown_minutes for a, b in zip(times, times[1:]))


def test_old_or_repeated_alert_does_not_reprobe():
    router, _ = simulate(600, constant(0.5), constant(0.45), {100: ERROR_DRIFT})
    assert len(events(router, "probe_start")) == 1


def test_config_requires_hysteresis():
    with pytest.raises(ValueError):
        SwitchingPolicyConfig(min_mae_improvement=0.01, switch_back_margin=0.01)


def test_with_replay_engine_and_no_leakage():
    df = pd.DataFrame({"timestamp": pd.date_range("1970-01-01", periods=500, freq="min")})
    for name in schema.MEASUREMENT_COLUMNS:
        df[name] = 1.0

    def run(frame):
        router = ModelRouter(lambda f: f[0] + 0.5, lambda f: f[0] + 0.1, AlertManager(), 0.3,
                             CONFIG, mae_window_minutes=60, mae_min_samples=20)
        result = ReplayEngine(router.predict).run(
            StreamReader(frame), collect=True,
            on_observation=router.on_observation, on_resolved=router.on_resolved)
        return router, result

    router, result = run(df)
    switch = events(router, "switch")[0]
    assert switch["to_model"] == ROBUST
    changed = df.copy()
    changed.loc[switch["minute"] + 1 :, "Global_active_power"] = 100.0
    other, other_result = run(changed)
    keys = ["minute", "event", "from_model", "to_model", "reason", "samples", "fast_mae"]
    pd.testing.assert_frame_equal(other.state.decision_frame()[keys].head(2),
                                  router.state.decision_frame()[keys].head(2))
    before = lambda r: [x[:2] for x in r.records if x[0] + 15 <= switch["minute"]]
    assert before(other_result) == before(result)
    assert result.resolved == other_result.resolved
