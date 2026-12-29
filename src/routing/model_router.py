"""Route predictions between two models using resolved errors only.

Use with ReplayEngine:
    engine = ReplayEngine(router.predict)
    engine.run(..., on_observation=router.on_observation, on_resolved=router.on_resolved)

FastNet runs on every row in every state (served or shadow), so the error monitor
always watches the same model against the same FastNet reference.
"""

import math
import time
from collections import deque

from src.features.target_builder import HORIZON_MINUTES
from src.monitoring.alert_manager import ERROR_DRIFT, INPUT_DRIFT

from .routing_state import FAST, NORMAL, PROBING, ROBUST, RoutingState
from .switching_policy import SwitchingPolicyConfig, should_use_robust, switch_back_reason

EPOCH_MINUTE_SECONDS = 60


def alert_minute(alert):
    return int(alert.timestamp.timestamp()) // EPOCH_MINUTE_SECONDS


class ModelRouter:
    def __init__(self, fast_net, robust_net, alerts, fast_mae_threshold,
                 config=SwitchingPolicyConfig(), error_monitor=None,
                 mae_window_minutes=1440, mae_min_samples=720, clock=time.perf_counter):
        """fast_mae_threshold: training-reference MAE for the rolling window."""
        self.models = {FAST: fast_net, ROBUST: robust_net}
        self.alerts, self.config, self.error_monitor = alerts, config, error_monitor
        self.threshold = fast_mae_threshold
        self.window_minutes, self.min_samples = mae_window_minutes, mae_min_samples
        self.clock = clock
        self.state = RoutingState()
        self.minute = None
        self._shadow = {}  # origin -> (fast prediction, robust prediction or None)
        self._fast_errors, self._fast_sum = deque(), 0.0
        self._consumed_alerts = 0  # alerts before this index can no longer start a probe

    # Callbacks, in the order ReplayEngine calls them for one row.

    def on_resolved(self, origin, target, predicted, actual):
        if target - origin != HORIZON_MINUTES:
            raise ValueError("target must be exactly the horizon after the origin")
        if origin not in self._shadow:
            raise ValueError("no prediction was made at this origin")
        fast, robust = self._shadow.pop(origin)
        if self.error_monitor is not None:
            self.error_monitor.update(origin, target, fast, actual)

        error = abs(fast - actual)
        self._fast_errors.append((target, error))
        self._fast_sum += error

        state = self.state
        if robust is not None and self._comparing():
            # Only predictions made after the current comparison began.
            since = (state.probe_start_minute if state.mode == PROBING
                     else state.last_switch_minute)
            if origin >= since:
                state.paired.append((target, error, abs(robust - actual)))
        self._trim(target)
        self._decide(target)

    def on_observation(self, minute, values=None):
        self.minute = minute
        # Drop predictions whose target row never arrived.
        for origin in [o for o in self._shadow if o < minute - HORIZON_MINUTES]:
            del self._shadow[origin]
        self._trim(minute)
        self._maybe_probe(minute)
        state = self.state
        if (state.mode == PROBING
                and minute - state.probe_start_minute > 2 * self.config.probe_window):
            self._end_probe(minute, "probe_timed_out")

    def predict(self, features):
        if self.minute is None:
            raise RuntimeError("call on_observation before predict")
        fast = self._call(FAST, features)
        robust = self._call(ROBUST, features) if self._comparing() else None
        self._shadow[self.minute] = (fast, robust)
        return robust if self.state.active_model == ROBUST else fast

    # Internals.

    def _comparing(self):
        return self.state.active_model == ROBUST or self.state.mode == PROBING

    def _call(self, name, features):
        start = self.clock()
        value = float(self.models[name](features))
        self.state.seconds[name] += self.clock() - start
        self.state.calls[name] += 1
        if not math.isfinite(value):
            raise ValueError(f"{name} returned a non-finite prediction")
        return value

    def _trim(self, now):
        while self._fast_errors and self._fast_errors[0][0] <= now - self.window_minutes:
            self._fast_sum -= self._fast_errors.popleft()[1]
        paired, config = self.state.paired, self.config
        while paired and (len(paired) > config.probe_window
                          or paired[0][0] <= now - 2 * config.probe_window):
            paired.popleft()

    def rolling_fast_mae(self):
        n = len(self._fast_errors)
        return self._fast_sum / n if n >= self.min_samples else None

    def _input_alerts(self, minute):
        lookback = self.config.error_alert_lookback_minutes
        return sum(a.drift_type == INPUT_DRIFT and 0 <= minute - alert_minute(a) <= lookback
                   for a in self.alerts.alerts)

    def _cooling(self, last, minute):
        return last is not None and minute - last < self.config.cooldown_minutes

    def _log(self, minute, event, from_model, to_model, reason):
        self.state.log(minute, event, from_model, to_model, reason, self._input_alerts(minute))

    def _maybe_probe(self, minute):
        state = self.state
        if state.active_model != FAST or state.mode != NORMAL:
            return
        if (self._cooling(state.last_switch_minute, minute)
                or self._cooling(state.last_probe_minute, minute)):
            return
        reason = None
        fresh = self.alerts.alerts[self._consumed_alerts :]
        lookback = self.config.error_alert_lookback_minutes
        if any(a.drift_type == ERROR_DRIFT and 0 <= minute - alert_minute(a) <= lookback
               for a in fresh):
            reason = "error_drift_alert"
        else:
            mae = self.rolling_fast_mae()
            if mae is not None and mae > self.threshold:
                reason = "fast_rolling_mae_above_reference"
        if reason is None:
            return
        self._consumed_alerts = len(self.alerts.alerts)
        state.mode = PROBING
        state.probe_start_minute = state.last_probe_minute = minute
        state.paired.clear()
        self._log(minute, "probe_start", FAST, FAST, reason)

    def _end_probe(self, minute, reason):
        self.state.mode = NORMAL
        self._log(minute, "probe_end", FAST, FAST, reason)
        self.state.paired.clear()

    def _switch(self, minute, to_model, reason):
        state = self.state
        before, state.active_model = state.active_model, to_model
        state.mode, state.last_switch_minute = NORMAL, minute
        self._log(minute, "switch", before, to_model, reason)
        state.paired.clear()
        # Errors that arrived during this episode cannot restart a probe by alert.
        self._consumed_alerts = len(self.alerts.alerts)

    def _decide(self, minute):
        state, config = self.state, self.config
        samples, fast_mae, robust_mae = state.paired_mae()
        if state.active_model == FAST and state.mode == PROBING:
            if (should_use_robust(config, samples, fast_mae, robust_mae)
                    and not self._cooling(state.last_switch_minute, minute)):
                self._switch(minute, ROBUST, "robust_mae_improvement")
            elif samples >= config.probe_window:
                self._end_probe(minute, "insufficient_improvement")
        elif state.active_model == ROBUST:
            if not self._cooling(state.last_switch_minute, minute):
                reason = switch_back_reason(config, samples, fast_mae, robust_mae)
                if reason:
                    self._switch(minute, FAST, reason)
