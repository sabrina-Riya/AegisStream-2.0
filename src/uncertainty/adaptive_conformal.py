"""Adaptive Conformal Inference (Gibbs & Candes, NeurIPS 2021).

alpha_{t+1} = alpha_t + gamma * (alpha - err_t), where err_t is 1 if the actual
fell outside the interval that was issued at prediction time.

Differences from the paper's one-step setting: feedback arrives 15 minutes late,
and the calibration scores stay fixed. Its guarantee is therefore not claimed.
"""

from dataclasses import dataclass

import numpy as np

from src.features.target_builder import HORIZON_MINUTES

from .split_conformal import conformal_quantile, interval


@dataclass(frozen=True)
class ACIConfig:
    alpha: float = 0.10
    gamma: float = 0.005  # step size used in the paper; not tuned here

    def __post_init__(self):
        if not 0 < self.alpha < 1 or self.gamma < 0:
            raise ValueError("need 0 < alpha < 1 and gamma >= 0")


class AdaptiveConformalPredictor:
    """Times are whole minutes. alpha_t changes only inside `update`."""

    def __init__(self, sorted_scores, config=ACIConfig()):
        self.scores = np.sort(np.asarray(sorted_scores, float))
        if not len(self.scores) or not np.isfinite(self.scores).all():
            raise ValueError("need finite calibration scores")
        self.config = config
        self.alpha_t = config.alpha
        self.updates = 0
        self._issued = {}  # origin -> (lower, upper)

    def issue(self, origin, prediction):
        """Interval for the target at origin + 15, using the current alpha_t."""
        if origin in self._issued:
            raise ValueError("an interval was already issued for this origin")
        bounds = interval(prediction, conformal_quantile(self.scores, self.alpha_t))
        self._issued[origin] = bounds
        return bounds

    def update(self, origin, target, actual):
        """Call only when the actual at `target` has arrived."""
        if target - origin != HORIZON_MINUTES:
            raise ValueError("target must be exactly the horizon after the origin")
        if not np.isfinite(actual):
            raise ValueError("a missing actual cannot update alpha_t")
        if origin not in self._issued:
            raise ValueError("no interval was issued for this origin")
        lower, upper = self._issued.pop(origin)
        missed = not lower <= actual <= upper  # nan bounds (empty) count as a miss
        self.alpha_t += self.config.gamma * (self.config.alpha - missed)
        self.updates += 1
        return lower, upper

    def discard_before(self, origin):
        """Forget intervals whose actual never arrived."""
        for old in [o for o in self._issued if o < origin]:
            del self._issued[old]
