"""Tests for the analysis helpers, using hand-built series."""

import numpy as np
import pandas as pd

from scripts.explore_data import period_summary, runs, stable_periods


def series(values):
    return pd.Series(values, index=pd.date_range("2007-01-01", periods=len(values), freq="min"))


def test_runs_include_both_edges():
    found = runs(series([True, True, False, True]).astype(bool))
    assert list(found["rows"]) == [2, 1]


def test_low_coverage_is_blank_not_filled():
    values = np.ones(2880)
    values[1440:1700] = np.nan
    out = period_summary(series(values), "D", 1440)
    assert out["mean_kw"].iloc[0] == 1
    assert np.isnan(out["mean_kw"].iloc[1])


def test_stable_period_stops_at_missing_values():
    out = stable_periods(series([1.0] * 10 + [np.nan] + [1.0] * 6), window=5)
    assert sorted(out["minutes"]) == [6, 10]
