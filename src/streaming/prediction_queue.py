"""Predictions waiting for the observation at their target minute."""

from collections import deque
from typing import NamedTuple


class Pending(NamedTuple):
    origin: int
    target: int
    value: float


class PredictionQueue:
    def __init__(self):
        self._pending = deque()

    def __len__(self):
        return len(self._pending)

    def push(self, origin, target, value):
        if target <= origin or (self._pending and target <= self._pending[-1].target):
            raise ValueError("targets must be in the future and increasing")
        self._pending.append(Pending(origin, target, value))

    def pop_due(self, now):
        """Remove predictions with target <= now.

        Returns (matched, overdue): matched targets equal `now`; overdue ones
        belong to minutes that never arrived.
        """
        matched, overdue = [], []
        while self._pending and self._pending[0].target <= now:
            item = self._pending.popleft()
            (matched if item.target == now else overdue).append(item)
        return matched, overdue

    def drain(self):
        left = list(self._pending)
        self._pending.clear()
        return left
