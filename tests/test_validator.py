"""Validator tests using small hand-built frames, not real data."""

import numpy as np
import pandas as pd
import pytest

from src.data import schema
from src.data.validator import validate


def frame(minutes):
    base = pd.Timestamp("2007-01-01")
    data = {"timestamp": [base + pd.Timedelta(minutes=m) for m in minutes]}
    for name in schema.MEASUREMENT_COLUMNS:
        data[name] = np.ones(len(minutes))
    return pd.DataFrame(data)


def test_valid_frame():
    report = validate(frame([0, 1, 2]))
    assert report.is_valid
    assert report.end - report.start == pd.Timedelta(minutes=2)


@pytest.mark.parametrize(
    "minutes, duplicates, backwards, irregular",
    [([0, 1, 1], 1, 0, 1), ([0, 2, 1], 0, 1, 2), ([0, 1, 3], 0, 0, 1)],
)
def test_timestamp_problems(minutes, duplicates, backwards, irregular):
    report = validate(frame(minutes))
    assert not report.is_valid
    assert report.duplicate_timestamps == duplicates
    assert report.out_of_order == backwards
    assert report.irregular_intervals == irregular


def test_missing_values_are_counted_not_filled():
    df = frame(range(6))
    df.loc[[1, 2, 4], list(schema.MEASUREMENT_COLUMNS)] = np.nan
    df.loc[5, "Voltage"] = np.nan
    original = df.copy()
    report = validate(df)
    assert report.is_valid
    assert report.rows_all_missing == 3
    assert report.rows_partly_missing == 1
    assert report.longest_all_missing_run == 2
    assert report.missing_counts["Voltage"] == 4
    pd.testing.assert_frame_equal(df, original)


def test_schema_and_dtype_errors():
    assert not validate(frame([0]).drop(columns="Voltage")).is_valid
    assert not validate(frame([0]).astype({"Voltage": "float32"})).is_valid
    assert not validate(frame([])).is_valid
