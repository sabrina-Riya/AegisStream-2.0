"""Streaming tests on small generated inputs, not real data."""

import numpy as np
import pandas as pd
import pytest

from src.data import schema
from src.features.feature_builder import build_features
from src.streaming.prediction_queue import PredictionQueue
from src.streaming.replay_engine import ReplayEngine
from src.streaming.stream_reader import Observation, StreamReader, to_minute
from src.streaming.stream_state import FEATURE_NAMES, StreamState

POWER = "Global_active_power"


def frame(rows=150):
    data = {"timestamp": pd.date_range("2007-01-05 23:00", periods=rows, freq="min")}
    noise = np.random.default_rng(0).random((rows, len(schema.MEASUREMENT_COLUMNS)))
    for position, name in enumerate(schema.MEASUREMENT_COLUMNS):
        data[name] = noise[:, position] + position
    return pd.DataFrame(data)


def last_value(features):
    return features[0]  # power at t


def replay(df, **options):
    return ReplayEngine(last_value).run(StreamReader(df), collect=True, **options)


def origins(result, df):
    first = to_minute(df["timestamp"].iloc[0])
    return [origin - first for origin, _, _ in result.records]


@pytest.mark.parametrize("dropped", [[], [70, 71], list(range(60, 130))])
def test_stream_features_match_batch_features(dropped):
    df = frame(250).drop(index=dropped).reset_index(drop=True)
    df.loc[20, "Voltage"] = np.nan
    df.loc[40, POWER] = np.nan
    batch = build_features(df)
    assert list(batch.columns) == list(FEATURE_NAMES)
    state = StreamState()
    for observation, (_, expected) in zip(StreamReader(df), batch.iterrows()):
        state.update(observation)
        np.testing.assert_allclose(
            state.features(), expected.to_numpy(dtype="float64"), rtol=0, atol=1e-9
        )


def test_sequential_processing_rejects_out_of_order():
    values = np.ones(6)
    for second in (10, 9):
        state = StreamState()
        state.update(Observation(10, values))
        with pytest.raises(ValueError):
            state.update(Observation(second, values))


def test_target_is_matched_exactly_15_minutes_later():
    df = frame()
    result = replay(df)
    power = df[POWER].to_numpy()
    for row, (_, predicted, actual) in zip(origins(result, df), result.records):
        assert predicted == power[row] and actual == power[row + 15]


def test_target_is_not_used_before_it_arrives():
    df = frame()
    for rows, resolved in ((74, 0), (75, 1)):  # first prediction is at row 59
        assert replay(df.iloc[:rows]).resolved == resolved
    changed = df.copy()
    changed.loc[100:, list(schema.MEASUREMENT_COLUMNS)] = 1e6
    before = [r for r, row in zip(replay(df).records, origins(replay(df), df)) if row + 15 < 100]
    assert replay(changed).records[: len(before)] == before


def test_missing_observation_is_not_invented():
    df = frame()
    df.loc[100, POWER] = np.nan
    result = replay(df)
    assert result.unresolved_missing == 1  # the prediction made at row 85
    assert 85 not in origins(result, df)
    assert all(np.isfinite(r[2]) for r in result.records)
    assert result.predictions == 150 - 59 - 50  # rows 100..149 have incomplete windows


def test_absent_row_leaves_prediction_unresolved():
    result = replay(frame().drop(index=100))
    assert result.unresolved_missing == 1


def test_end_of_stream_and_accounting():
    result = replay(frame())
    assert result.rows == 150 and result.skipped_incomplete == 59
    assert result.unresolved_end == 15 and result.max_queue_depth == 15
    assert result.predictions == (
        result.resolved + result.unresolved_missing + result.unresolved_end
    )
    assert replay(frame(0)).rows == 0


def test_prediction_window_limits():
    df = frame()
    stamps = df["timestamp"]
    result = replay(df, predict_from=to_minute(stamps[80]), predict_until=to_minute(stamps[90]))
    assert result.predictions == result.resolved == 11


def test_queue_order_and_overdue():
    queue = PredictionQueue()
    queue.push(0, 15, 1.0)
    queue.push(1, 16, 2.0)
    with pytest.raises(ValueError):
        queue.push(1, 16, 3.0)
    assert queue.pop_due(14) == ([], [])
    matched, overdue = queue.pop_due(16)
    assert [m.origin for m in matched] == [1] and [o.origin for o in overdue] == [0]
    assert len(queue) == 0


def test_backlog_and_recovery_with_a_fake_clock():
    now = [0.0]

    def sleep(seconds):
        now[0] += max(seconds, 1e-4)

    def slow(features):
        now[0] += 0.05  # capacity of 20 rows per second
        return 0.0

    engine = ReplayEngine(slow, clock=lambda: now[0], sleep=sleep)
    result = engine.run(StreamReader(frame(200)), rate=10, stall_at=100, stall_seconds=1.0)
    assert 9 <= result.max_backlog <= 11
    assert result.recovery_seconds == pytest.approx(1.0, abs=0.2)
    with pytest.raises(ValueError):
        engine.run(StreamReader(frame(5)), stall_at=1)


def test_draining_after_input_ends_is_not_recovery():
    now = [0.0]

    def sleep(seconds):
        now[0] += max(seconds, 1e-4)

    def too_slow(features):
        now[0] += 0.2  # capacity of 5 rows per second against 10 arriving
        return 0.0

    engine = ReplayEngine(too_slow, clock=lambda: now[0], sleep=sleep)
    result = engine.run(StreamReader(frame(200)), rate=10, stall_at=100, stall_seconds=1.0)
    assert result.recovery_seconds is None
