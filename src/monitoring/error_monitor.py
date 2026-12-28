"""Monitor absolute errors of resolved predictions only.

`update` is called by the replay loop when the t+15 actual has arrived.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from src.features.target_builder import HORIZON_MINUTES

from .alert_manager import ERROR_DRIFT


@dataclass(frozen=True)
class ErrorMonitorConfig:
    window_minutes: int = 1440
    stride_minutes: int = 60
    min_coverage: float = 0.5
    mae_quantile: float = 0.99  # threshold: this quantile of reference window MAEs
    detector_block: int = 60  # resolved errors averaged per detector step


@dataclass(frozen=True)
class ErrorReference:
    """From training-period errors: window threshold and detector scaling."""

    mae_threshold: float
    block_mean: float
    block_std: float

    @classmethod
    def from_training(cls, minutes, errors, config=ErrorMonitorConfig()):
        minutes, errors = np.asarray(minutes), np.abs(np.asarray(errors, dtype="float64"))
        _, groups, counts = np.unique(minutes // config.window_minutes,
                                      return_inverse=True, return_counts=True)
        maes = np.bincount(groups, weights=errors) / counts
        maes = maes[counts >= config.min_coverage * config.window_minutes]
        usable = len(errors) // config.detector_block * config.detector_block
        blocks = errors[:usable].reshape(-1, config.detector_block).mean(axis=1)
        if len(maes) < 2 or len(blocks) < 2:
            raise ValueError("not enough training errors for a reference")
        return cls(float(np.quantile(maes, config.mae_quantile)),
                   float(blocks.mean()), float(max(blocks.std(), 1e-9)))


class ErrorMonitor:
    def __init__(self, reference, alerts, config=ErrorMonitorConfig(), detectors=None):
        self.reference, self.alerts, self.config = reference, alerts, config
        self.detectors = detectors or {}
        self._window, self._block = deque(), []
        self._sum = 0.0
        self._last_target = None
        self._over = False
        self.updates = 0

    def update(self, origin, target, predicted, actual):
        if target - origin != HORIZON_MINUTES:
            raise ValueError("target must be exactly the horizon after the origin")
        if self._last_target is not None and target <= self._last_target:
            raise ValueError("resolved targets must arrive in increasing order")
        error = abs(predicted - actual)
        if not np.isfinite(error):
            raise ValueError("unresolved values must not be passed to the error monitor")
        previous, self._last_target = self._last_target, target
        self.updates += 1
        self._window.append((target, error))
        self._sum += error
        while self._window[0][0] <= target - self.config.window_minutes:
            self._sum -= self._window.popleft()[1]

        stride = self.config.stride_minutes
        if previous is not None and target // stride != previous // stride:
            self._check_window(target)

        self._block.append(error)
        if len(self._block) == self.config.detector_block:
            self._feed_detectors(target, float(np.mean(self._block)))
            self._block = []

    def _check_window(self, minute):
        if len(self._window) < self.config.min_coverage * self.config.window_minutes:
            return
        mae = self._sum / len(self._window)
        threshold = self.reference.mae_threshold
        if mae <= threshold:
            self._over = False
        elif not self._over:
            self._over = True
            self.alerts.raise_alert(
                minute, ERROR_DRIFT, "rolling_mae", "abs_error", mae, threshold,
                f"MAE over {self.config.window_minutes} min of resolved predictions is above "
                "the training-period threshold")

    def _feed_detectors(self, minute, block_mae):
        value = (block_mae - self.reference.block_mean) / self.reference.block_std
        for name, detector in self.detectors.items():
            if detector.update(value):
                self.alerts.raise_alert(
                    minute, ERROR_DRIFT, name, "abs_error", block_mae, float("nan"),
                    f"{name} detected a change (either direction) in mean absolute error")
