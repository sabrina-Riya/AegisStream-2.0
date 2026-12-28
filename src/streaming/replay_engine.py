"""Replay observations one minute at a time and measure what happens."""

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import psutil

from src.features.target_builder import HORIZON_MINUTES

from .prediction_queue import PredictionQueue
from .stream_state import FEATURE_NAMES, StreamState

MEMORY_EVERY = 1000  # rows between memory samples


def sklearn_predictor(model):
    """Wrap a fitted model so it takes one feature vector and returns a float."""

    def predict(features):
        row = pd.DataFrame(features[None, :], columns=list(FEATURE_NAMES))
        return float(model.predict(row)[0])

    return predict


@dataclass
class ReplayResult:
    rows: int = 0
    predictions: int = 0
    skipped_incomplete: int = 0
    resolved: int = 0
    unresolved_missing: int = 0  # target minute missing or absent
    unresolved_end: int = 0  # stream ended first
    absolute_error: float = 0.0
    squared_error: float = 0.0
    seconds: float = 0.0
    latencies: list = field(default_factory=list)  # seconds per observation
    peak_rss_bytes: int = 0
    max_queue_depth: int = 0
    max_backlog: int = 0
    recovery_seconds: float | None = None
    records: list = field(default_factory=list)  # (origin, predicted, actual)

    def metrics(self):
        n = self.resolved
        latency = np.asarray(self.latencies) * 1000
        return {
            "rows": self.rows,
            "predictions": self.predictions,
            "resolved": n,
            "skipped_incomplete": self.skipped_incomplete,
            "unresolved_missing": self.unresolved_missing,
            "unresolved_end": self.unresolved_end,
            "mae_kw": self.absolute_error / n if n else math.nan,
            "rmse_kw": math.sqrt(self.squared_error / n) if n else math.nan,
            "throughput_rows_s": self.rows / self.seconds if self.seconds else math.nan,
            "latency_median_ms": float(np.median(latency)) if latency.size else math.nan,
            "latency_p95_ms": float(np.percentile(latency, 95)) if latency.size else math.nan,
            "peak_rss_mb": self.peak_rss_bytes / 1024**2,
            "max_queue_depth": self.max_queue_depth,
            "max_backlog_rows": self.max_backlog,
            "recovery_s": self.recovery_seconds,
        }


class ReplayEngine:
    def __init__(self, predict, clock=time.perf_counter, sleep=time.sleep):
        self.predict, self.clock, self.sleep = predict, clock, sleep

    def _wait_until(self, moment):
        while (remaining := moment - self.clock()) > 0:
            # Sleep for most of the wait, then spin for precision.
            self.sleep(remaining - 0.002 if remaining > 0.003 else 0)

    def run(self, observations, predict_from=None, predict_until=None, rate=None,
            stall_at=None, stall_seconds=0.0, collect=False,
            on_observation=None, on_resolved=None):
        """Process a sized iterable of observations.

        predict_from / predict_until: minutes (inclusive) for which to predict.
        rate: arrival rate in rows per second; None processes as fast as possible.
        stall_at: row number before which processing pauses for stall_seconds.
        on_observation(minute, values) is called for every row. on_resolved(origin,
        target, predicted, actual) is called only once the target row has arrived.
        Backlog is the number of rows that have arrived and are still waiting.
        """
        if stall_at is not None and rate is None:
            raise ValueError("a simulated delay needs an arrival rate")
        state, queue, result = StreamState(), PredictionQueue(), ReplayResult()
        process = psutil.Process()
        total = len(observations)
        stall_end = None
        start = self.clock()

        for number, observation in enumerate(observations):
            if rate is not None:
                self._wait_until(start + number / rate)
            if number == stall_at:
                self.sleep(stall_seconds)
                stall_end = self.clock()
            if rate is not None:
                arrived = min(total, int((self.clock() - start) * rate + 1e-9) + 1)
                backlog = max(0, arrived - number - 1)
                result.max_backlog = max(result.max_backlog, backlog)
                # Draining after the last row has arrived does not count as recovery.
                if (stall_end is not None and result.recovery_seconds is None
                        and backlog == 0 and arrived < total):
                    result.recovery_seconds = self.clock() - stall_end

            began = self.clock()
            minute = observation.minute
            state.update(observation)  # also rejects out-of-order rows

            matched, overdue = queue.pop_due(minute)
            result.unresolved_missing += len(overdue)
            actual = observation.values[0]
            for item in matched:
                if not math.isfinite(actual):
                    result.unresolved_missing += 1
                    continue
                error = item.value - actual
                result.resolved += 1
                result.absolute_error += abs(error)
                result.squared_error += error * error
                if collect:
                    result.records.append((item.origin, item.value, float(actual)))
                if on_resolved is not None:
                    on_resolved(item.origin, item.target, item.value, float(actual))
            if on_observation is not None:
                on_observation(minute, observation.values)

            wanted = ((predict_from is None or minute >= predict_from)
                      and (predict_until is None or minute <= predict_until))
            if wanted:
                features = state.features()
                if np.isfinite(features).all():
                    queue.push(minute, minute + HORIZON_MINUTES, self.predict(features))
                    result.predictions += 1
                    result.max_queue_depth = max(result.max_queue_depth, len(queue))
                else:
                    result.skipped_incomplete += 1

            result.latencies.append(self.clock() - began)
            result.rows += 1
            if number % MEMORY_EVERY == 0:
                result.peak_rss_bytes = max(result.peak_rss_bytes, process.memory_info().rss)

        result.seconds = self.clock() - start
        result.unresolved_end = len(queue.drain())
        result.peak_rss_bytes = max(result.peak_rss_bytes, process.memory_info().rss)
        return result
