"""Leakage, alignment and missing-data tests on hand-made inputs, not real data."""

import numpy as np
import pandas as pd
import pytest

from src.data import schema
from src.features.feature_builder import build_features
from src.features.target_builder import TARGET_NAME, build_dataset, build_target

POWER = "Global_active_power"
T = 100  # row under test


def frame(rows=200):
    """Every value is unique, so any misalignment changes a result."""
    data = {"timestamp": pd.date_range("2007-01-05 22:00", periods=rows, freq="min")}
    noise = np.random.default_rng(0).random((rows, len(schema.MEASUREMENT_COLUMNS)))
    for position, name in enumerate(schema.MEASUREMENT_COLUMNS):
        data[name] = noise[:, position] + 10 * position
    return pd.DataFrame(data)


@pytest.mark.parametrize("replacement", [1e9, -1e9, np.nan, np.inf])
@pytest.mark.parametrize("first_changed", [T + 1, T + 15])
def test_future_values_never_change_past_features(first_changed, replacement):
    original = frame()
    changed = original.copy()
    changed.loc[first_changed:, list(schema.MEASUREMENT_COLUMNS)] = replacement
    # Exact equality for every row before the change, not only row T.
    pd.testing.assert_frame_equal(
        build_features(original).iloc[:first_changed],
        build_features(changed).iloc[:first_changed],
        check_exact=True,
    )


def test_removing_the_future_does_not_change_features():
    df = frame()
    pd.testing.assert_frame_equal(
        build_features(df).iloc[: T + 1],
        build_features(df.iloc[: T + 1]),
        check_exact=True,
    )


def test_feature_values_match_definitions():
    df = frame()
    row = build_features(df).iloc[T]
    power = df[POWER].to_numpy()
    for lag in (0, 1, 5, 15, 30, 59):
        assert row[f"{POWER}_lag_{lag}"] == power[T - lag]
    for name in ("Voltage", "Global_intensity", "Sub_metering_1",
                 "Sub_metering_2", "Sub_metering_3"):
        assert row[f"{name}_lag_0"] == df[name][T]
        assert row[f"{name}_lag_15"] == df[name][T - 15]
    for window in (15, 60):
        part = power[T - window + 1 : T + 1]
        assert row[f"{POWER}_mean_{window}"] == pytest.approx(part.mean())
        assert row[f"{POWER}_std_{window}"] == pytest.approx(part.std(ddof=1))


def test_target_is_exactly_15_minutes_ahead():
    df = frame()
    target = build_target(df)
    assert target.name == TARGET_NAME
    assert target.iloc[T] == df[POWER][T + 15]
    assert target.iloc[-15:].isna().all()
    assert list(target.index) == list(df["timestamp"])


def test_calendar_features():
    out = build_features(frame())
    friday = out.loc[pd.Timestamp("2007-01-05 23:59")]
    saturday = out.loc[pd.Timestamp("2007-01-06 00:00")]
    assert (friday["day_of_week"], friday["is_weekend"], friday["hour"]) == (4, 0, 23)
    assert (saturday["day_of_week"], saturday["is_weekend"], saturday["hour"]) == (5, 1, 0)
    assert saturday["hour_sin"] == 0 and saturday["hour_cos"] == 1


def test_valid_rows_at_the_edges():
    valid = build_dataset(frame()).valid.to_numpy()
    assert list(np.flatnonzero(valid)) == list(range(59, 185))


def test_missing_value_invalidates_exactly_the_affected_rows():
    df = frame()
    df.loc[T, POWER] = np.nan
    data = build_dataset(df)
    # Inputs: rows T..T+59. Target: row T-15. Nothing is filled.
    expected = set(range(59, 185)) - set(range(T, T + 60)) - {T - 15}
    assert set(np.flatnonzero(data.valid)) == expected
    for window in (15, 60):
        mean = data.features[f"{POWER}_mean_{window}"]
        assert mean.iloc[T : T + window].isna().all()
        assert np.isfinite(mean.iloc[T + window])
    assert np.isnan(data.features[f"{POWER}_lag_5"].iloc[T + 5])


def test_missing_other_column_only_affects_its_lags():
    df = frame()
    df.loc[T, "Voltage"] = np.nan
    invalid = set(range(59, 185)) - set(np.flatnonzero(build_dataset(df).valid))
    assert invalid == {T, T + 15}


def test_absent_row_is_not_bridged():
    df = frame().drop(index=T).reset_index(drop=True)
    data = build_dataset(df)
    at = data.features.index.get_loc
    stamps = frame()["timestamp"]
    assert np.isnan(data.features.loc[stamps[T + 1], f"{POWER}_lag_1"])
    assert np.isnan(data.target.loc[stamps[T - 15]])
    # Any span t-59..t+15 containing the absent minute is invalid.
    assert not data.valid.iloc[at(stamps[T - 15]) : at(stamps[T + 59]) + 1].any()
    assert data.valid.loc[stamps[T - 16]] and data.valid.loc[stamps[T + 60]]


def test_clean_keeps_alignment_and_input_is_untouched():
    df = frame()
    df.loc[T, POWER] = np.nan
    original = df.copy()
    features, target = build_dataset(df).clean()
    assert features.index.equals(target.index)
    assert np.isfinite(features.to_numpy(dtype="float64")).all()
    assert TARGET_NAME not in features.columns
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("bad", ["duplicate", "reversed"])
def test_bad_timestamps_are_rejected(bad):
    df = frame()
    df = pd.concat([df, df.tail(1)]) if bad == "duplicate" else df.iloc[::-1]
    with pytest.raises(ValueError):
        build_features(df)
