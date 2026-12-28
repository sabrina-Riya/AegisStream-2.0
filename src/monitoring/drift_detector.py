"""Streaming mean-change detectors: Page-Hinkley and an ADWIN-style window.

Both take one number per step and return True when they signal a change.
Inputs are expected to be roughly standardised (reference mean 0, std 1).
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PageHinkleyConfig:
    delta: float = 0.1  # change in reference std units that is tolerated
    threshold: float = 50.0
    min_samples: int = 30


@dataclass(frozen=True)
class AdwinConfig:
    delta: float = 0.002  # smaller is more conservative
    block: int = 10  # values are averaged in blocks to bound cost
    max_blocks: int = 500  # memory limit: oldest blocks are dropped
    min_blocks: int = 3  # on each side of a cut
    clip: float = 5.0  # inputs are clipped to +/- clip


class PageHinkley:
    """Two-sided cumulative deviation from the running mean."""

    def __init__(self, config=PageHinkleyConfig()):
        self.config = config
        self.reset()

    def reset(self):
        self.count, self.mean = 0, 0.0
        self.up = self.down = 0.0

    def update(self, value):
        self.count += 1
        self.mean += (value - self.mean) / self.count
        deviation = value - self.mean
        self.up = max(0.0, self.up + deviation - self.config.delta)
        self.down = max(0.0, self.down - deviation - self.config.delta)
        if self.count >= self.config.min_samples and max(self.up, self.down) > self.config.threshold:
            self.reset()
            return True
        return False


class AdaptiveWindow:
    """ADWIN-style: cut the window where old and new means differ too much.

    Uses ADWIN's variance-based bound on block means of clipped values scaled to
    [0, 1]. It is not the original: no exponential histogram, and the bound's
    guarantee assumes independent values, which real error streams are not.
    """

    def __init__(self, config=AdwinConfig()):
        self.config = config
        self.reset()

    def reset(self):
        self.blocks, self._pending = [], []

    def update(self, value):
        c = self.config
        self._pending.append((min(max(value, -c.clip), c.clip) + c.clip) / (2 * c.clip))
        if len(self._pending) < c.block:
            return False
        self.blocks.append(sum(self._pending) / c.block)
        self._pending = []
        del self.blocks[: -c.max_blocks]
        return self._cut()

    def _cut(self):
        c, total = self.config, len(self.blocks)
        if total < 2 * c.min_blocks:
            return False
        data = np.asarray(self.blocks)
        sizes = np.arange(c.min_blocks, total - c.min_blocks + 1)
        sums = np.cumsum(data)
        n0, n1 = sizes * c.block, (total - sizes) * c.block
        difference = np.abs(sums[sizes - 1] / sizes - (sums[-1] - sums[sizes - 1]) / (total - sizes))
        harmonic = 1.0 / (1.0 / n0 + 1.0 / n1)
        # Variance of single values estimated from block means.
        variance = data.var() * c.block
        log_term = math.log(2 * math.log(total * c.block) / c.delta)
        bound = np.sqrt(2 / harmonic * variance * log_term) + 2 / (3 * harmonic) * log_term
        over = np.flatnonzero(difference > bound)
        if not over.size:
            return False
        del self.blocks[: int(sizes[over[-1]])]  # keep only the newer part
        return True
