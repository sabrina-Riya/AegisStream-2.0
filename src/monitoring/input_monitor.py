"""Compare a recent window of readings with a training reference.

Minute readings are strongly autocorrelated, so independent-sample p-values would
flag almost everything. Each statistic is instead compared with how much it
varies between windows of the training period itself.
"""

from dataclasses import dataclass

import numpy as np

from .alert_manager import INPUT_DRIFT


@dataclass(frozen=True)
class InputMonitorConfig:
    window_minutes: int = 1440  # one day, so the daily cycle cancels out
    stride_minutes: int = 60  # how often to evaluate
    min_coverage: float = 0.9
    z_threshold: float = 3.0  # window mean and std against training windows
    ks_quantile: float = 0.99  # KS threshold: this quantile of training windows
    reference_samples: int = 20_000


def ks_statistic(sorted_reference, sample):
    """Two-sample Kolmogorov-Smirnov D (largest gap between the two CDFs)."""
    sample = np.sort(sample)
    points = np.concatenate((sorted_reference, sample))
    a = np.searchsorted(sorted_reference, points, side="right") / len(sorted_reference)
    b = np.searchsorted(sample, points, side="right") / len(sample)
    return float(np.abs(a - b).max())


class Reference:
    """Statistics of one feature from training data only."""

    def __init__(self, values, config):
        values = np.asarray(values, dtype="float64")
        window = config.window_minutes
        finite = values[np.isfinite(values)]
        picks = np.linspace(0, len(finite) - 1, min(config.reference_samples, len(finite)))
        self.sample = np.sort(finite[picks.astype(int)])
        means, stds, distances = [], [], []
        for start in range(0, len(values) - window + 1, window):
            part = values[start : start + window]
            part = part[np.isfinite(part)]
            if len(part) >= config.min_coverage * window:
                means.append(part.mean())
                stds.append(part.std())
                distances.append(ks_statistic(self.sample, part))
        if len(means) < 2:
            raise ValueError("reference needs at least two well-covered windows")
        self.mean_center, self.mean_scale = np.mean(means), max(np.std(means), 1e-9)
        self.std_center, self.std_scale = np.mean(stds), max(np.std(stds), 1e-9)
        self.ks_threshold = float(np.quantile(distances, config.ks_quantile))


class InputMonitor:
    """Feed one reading per minute. `references` maps column position to Reference."""

    def __init__(self, names, references, alerts, config=InputMonitorConfig()):
        self.names, self.references = tuple(names), references
        self.alerts, self.config = alerts, config
        self._buffer = np.full((config.window_minutes, len(self.names)), np.nan)
        self._last = self._first = None
        self.checks = 0
        self._active = set()  # signals currently over threshold

    @classmethod
    def from_training(cls, names, training_values, alerts, config=InputMonitorConfig()):
        """training_values: minutes x features, training period only, on a minute grid."""
        references = [Reference(training_values[:, i], config) for i in range(len(names))]
        return cls(names, references, alerts, config)

    def update(self, minute, values):
        window = self.config.window_minutes
        if self._last is None:
            self._first = minute
        elif minute <= self._last:
            raise ValueError("observations must have strictly increasing timestamps")
        else:
            for skipped in range(max(self._last + 1, minute - window), minute):
                self._buffer[skipped % window] = np.nan
        self._buffer[minute % window] = values
        previous, self._last = self._last, minute
        stride = self.config.stride_minutes
        crossed = previous is not None and minute // stride != previous // stride
        if crossed and minute - self._first + 1 >= window:
            self._evaluate(minute)

    def _evaluate(self, minute):
        self.checks += 1
        for column, (name, ref) in enumerate(zip(self.names, self.references)):
            part = self._buffer[:, column]
            part = part[np.isfinite(part)]
            if len(part) < self.config.min_coverage * self.config.window_minutes:
                continue  # too little data to judge; state is unchanged
            scores = {
                "mean_z": (abs(part.mean() - ref.mean_center) / ref.mean_scale,
                           self.config.z_threshold),
                "std_z": (abs(part.std() - ref.std_center) / ref.std_scale,
                          self.config.z_threshold),
                "ks": (ks_statistic(ref.sample, part), ref.ks_threshold),
            }
            for test, (value, threshold) in scores.items():
                key = (name, test)
                if value <= threshold:
                    self._active.discard(key)
                elif key not in self._active:  # alert when it starts, not every check
                    self._active.add(key)
                    self.alerts.raise_alert(
                        minute, INPUT_DRIFT, "input_monitor", f"{name}:{test}", value,
                        threshold, f"{name} {test} over the last {self.config.window_minutes} min "
                        "differs from training; this does not show the model is worse")
