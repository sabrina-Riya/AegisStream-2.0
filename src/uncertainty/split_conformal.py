"""Split conformal intervals [y_pred - q, y_pred + q].

The usual coverage guarantee needs exchangeable errors. This time series does not
provide that, so 1 - alpha is a nominal level only.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.target_builder import HORIZON_MINUTES


@dataclass(frozen=True)
class SplitConformalConfig:
    alpha: float = 0.10  # target miscoverage: 90% nominal intervals
    calibration_fraction: float = 0.5  # first part of validation
    purge_minutes: int = 75  # gap before evaluation

    def __post_init__(self):
        if not 0 < self.alpha < 1 or not 0 < self.calibration_fraction < 1:
            raise ValueError("alpha and calibration_fraction must be between 0 and 1")
        if self.purge_minutes <= HORIZON_MINUTES:
            raise ValueError("purge_minutes must exceed the prediction horizon")


def calibration_split(index, config=SplitConformalConfig()):
    """Split validation origins into an earlier calibration and later evaluation part."""
    if not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError("timestamps must be unique and increasing")
    stop = int(len(index) * config.calibration_fraction)
    if stop < 1:
        raise ValueError("calibration slice is empty")
    start = index.searchsorted(index[stop - 1] + pd.Timedelta(minutes=config.purge_minutes))
    if start >= len(index):
        raise ValueError("evaluation slice is empty")
    return index[:stop], index[start:]


def conformal_quantile(sorted_scores, alpha):
    """The ceil((n+1)(1-alpha))-th smallest score.

    Returns inf if that rank exceeds n (every value is covered) and -inf if
    alpha >= 1 (empty interval).
    """
    n = len(sorted_scores)
    rank = math.ceil((n + 1) * (1 - alpha) - 1e-9)
    if rank > n:
        return math.inf
    if rank < 1:
        return -math.inf
    return float(sorted_scores[rank - 1])


def interval(prediction, q):
    """Symmetric bounds. An empty interval is returned as (nan, nan)."""
    if q < 0:
        return math.nan, math.nan
    return prediction - q, prediction + q


class SplitConformalPredictor:
    def __init__(self, config=SplitConformalConfig()):
        self.config = config
        self.scores = None
        self.q = None

    def calibrate(self, actual, predicted, origins, *, test_start):
        """Fit on absolute residuals. `origins` are the prediction timestamps.

        Refuses any row whose target (origin + 15 min) reaches the test period.
        """
        origins = pd.DatetimeIndex(origins)
        actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
        if not len(origins) or not len(actual) == len(predicted) == len(origins):
            raise ValueError("need equal, non-empty actual, predicted and origins")
        latest = origins.max() + pd.Timedelta(minutes=HORIZON_MINUTES)
        if latest >= pd.Timestamp(test_start):
            raise ValueError(f"calibration reaches the test period: target at {latest}")
        scores = np.abs(actual - predicted)
        if not np.isfinite(scores).all():
            raise ValueError("calibration values must be finite")
        self.scores = np.sort(scores)
        self.q = conformal_quantile(self.scores, self.config.alpha)
        return self

    def interval(self, prediction):
        if self.q is None:
            raise RuntimeError("calibrate first")
        return interval(prediction, self.q)
