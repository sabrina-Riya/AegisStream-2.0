"""Splitter tests on hand-made inputs, not real data."""

import numpy as np
import pandas as pd
import pytest

from src.data import schema
from src.data.splitter import PURGE_MINUTES, chronological_split, scale_features
from src.features.target_builder import build_dataset

MINUTE = pd.Timedelta(minutes=1)


def xy(rows=2000):
    index = pd.date_range("2007-01-01", periods=rows, freq="min", name="timestamp")
    X = pd.DataFrame({"a": np.arange(rows, dtype=float), "b": np.arange(rows) ** 2.0}, index=index)
    return X, pd.Series(np.arange(rows, dtype=float), index=index, name="target")


def parts(splits):
    return splits.train, splits.validation, splits.test


def test_order_sizes_and_no_shuffling():
    X, y = xy()
    splits = chronological_split(X, y)
    train, validation, test = parts(splits)
    assert train.X.index.max() < validation.X.index.min()
    assert validation.X.index.max() < test.X.index.min()
    assert len(train.X) == 1400
    assert (len(validation.X), len(test.X)) == (300 - 74, 300 - 74)
    for part in parts(splits):
        assert part.X.index.is_monotonic_increasing
        assert part.X.index.equals(part.y.index)
        pd.testing.assert_frame_equal(part.X, X.loc[part.X.index])


def test_exact_purge_gap_and_accounting():
    X, y = xy()
    splits = chronological_split(X, y)
    train, validation, test = parts(splits)
    assert PURGE_MINUTES == 75
    assert validation.X.index[0] - train.X.index[-1] == 75 * MINUTE
    assert test.X.index[0] - validation.X.index[-1] == 75 * MINUTE
    assert validation.purged_rows == test.purged_rows == 74
    assert sum(len(p.X) + p.purged_rows for p in parts(splits)) == len(X)
    assert list(splits.summary()["gap_minutes_before"].iloc[1:]) == [75, 75]


def test_no_shared_observations_end_to_end():
    rows = 3000
    df = pd.DataFrame({"timestamp": pd.date_range("2007-01-01", periods=rows, freq="min")})
    for name in schema.MEASUREMENT_COLUMNS:
        df[name] = np.random.default_rng(0).random(rows)
    splits = chronological_split(*build_dataset(df).clean())

    def observed(part):  # every minute a row reads: t-59 .. t (inputs) and t+15
        times = part.X.index
        offsets = [*range(-59, 1), 15]
        return set().union(*(times + k * MINUTE for k in offsets))

    train, validation, test = map(observed, parts(splits))
    assert not train & validation and not validation & test and not train & test
    assert max(train) < min(validation) and max(validation) < min(test)


def test_existing_blackout_needs_no_purge():
    X, y = xy()
    later = X.index.to_series()
    later.iloc[1400:] += pd.Timedelta(days=1)
    X.index = y.index = pd.DatetimeIndex(later, name="timestamp")
    splits = chronological_split(X, y)
    assert splits.validation.purged_rows == 0
    assert splits.validation.X.index[0] == X.index[1400]


def test_scaler_uses_training_rows_only():
    X, y = xy()
    splits = chronological_split(X, y)
    scaler, train, validation, test = scale_features(splits)
    np.testing.assert_allclose(scaler.mean_, splits.train.X.mean())
    np.testing.assert_allclose(scaler.scale_, splits.train.X.std(ddof=0))
    np.testing.assert_allclose(
        validation, (splits.validation.X - scaler.mean_) / scaler.scale_
    )
    assert test.index.equals(splits.test.X.index)

    changed = X.copy()
    changed.iloc[1400:] = 1e9
    other, other_train, *_ = scale_features(chronological_split(changed, y))
    np.testing.assert_array_equal(other.mean_, scaler.mean_)
    np.testing.assert_array_equal(other.scale_, scaler.scale_)
    pd.testing.assert_frame_equal(other_train, train)


@pytest.mark.parametrize("problem", ["shuffled", "misaligned", "nan", "short_purge", "no_test"])
def test_invalid_input_is_rejected(problem):
    X, y = xy()
    options = {}
    if problem == "shuffled":
        X, y = X.iloc[::-1], y.iloc[::-1]
    elif problem == "misaligned":
        y = y.iloc[1:]
    elif problem == "nan":
        X.iloc[5, 0] = np.nan
    elif problem == "short_purge":
        options["purge_minutes"] = 15
    else:
        options["validation_fraction"] = 0.30
    with pytest.raises(ValueError):
        chronological_split(X, y, **options)
