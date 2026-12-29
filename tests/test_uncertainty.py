"""Uncertainty tests on generated inputs, not real data."""

import math

import numpy as np
import pandas as pd
import pytest

from scripts.run_uncertainty_validation import IntervalReplay, replay
from src.data import schema
from src.uncertainty import metrics as M
from src.uncertainty.adaptive_conformal import ACIConfig, AdaptiveConformalPredictor
from src.uncertainty.split_conformal import (SplitConformalConfig, SplitConformalPredictor,
                                             calibration_split, conformal_quantile)

SCORES = np.arange(1.0, 100.0)  # 1 .. 99
ORIGINS = pd.date_range("2007-01-01", periods=9, freq="min")
LATER = pd.Timestamp("2008-01-01")


def calibrated(alpha, scores=range(1, 10)):
    scores = np.array(list(scores), float)
    return SplitConformalPredictor(SplitConformalConfig(alpha=alpha)).calibrate(
        scores, np.zeros(len(scores)), ORIGINS, test_start=LATER)


@pytest.mark.parametrize("alpha, expected", [(0.1, 9.0), (0.5, 5.0), (0.05, math.inf)])
def test_exact_quantile(alpha, expected):
    assert calibrated(alpha, [9, 1, 8, 2, 7, 3, 6, 4, 5]).q == expected


def test_quantile_extremes_and_symmetry():
    assert conformal_quantile(SCORES, 0.0) == math.inf
    assert conformal_quantile(SCORES, 1.0) == -math.inf
    lower, upper = calibrated(0.5).interval(2.0)
    assert (lower, upper) == (-3.0, 7.0) and upper - 2.0 == 2.0 - lower


def test_residuals_are_absolute():
    predictor = SplitConformalPredictor(SplitConformalConfig(alpha=0.5)).calibrate(
        np.zeros(9), np.array([-1.0, 1.0] * 4 + [-1.0]), ORIGINS, test_start=LATER)
    assert predictor.q == 1.0


@pytest.mark.parametrize("test_start", [ORIGINS[0], ORIGINS[-1],
                                        ORIGINS[-1] + pd.Timedelta(minutes=15)])
def test_calibration_on_test_period_is_rejected(test_start):
    predictor = SplitConformalPredictor()
    with pytest.raises(ValueError, match="test period"):
        predictor.calibrate(np.ones(9), np.zeros(9), ORIGINS, test_start=test_start)
    assert predictor.q is None


def test_calibration_comes_before_evaluation():
    index = pd.date_range("2007-01-01", periods=1000, freq="min")
    calibration, evaluation = calibration_split(index)
    assert len(calibration) == 500
    assert evaluation[0] - calibration[-1] == pd.Timedelta(minutes=75)
    assert evaluation[-1] == index[-1]


def test_coverage_and_width_metrics():
    times = pd.date_range("2007-01-01", periods=4, freq="min")
    out = M.summarise(times, [0, 1, 5, 1], [0, 0, 0, np.nan], [2, 2, 2, np.nan])
    assert out["coverage"] == 0.5 and out["mean_width_kw"] == 2.0
    assert out["empty_fraction"] == 0.25 and out["infinite_fraction"] == 0.0
    infinite = M.summarise(times[:2], [1, 9], [-np.inf, 0], [np.inf, 2])
    assert infinite["coverage"] == 0.5 and infinite["infinite_fraction"] == 0.5
    rolling = M.rolling_coverage(times, [1, 0, 1, 1], window="2min", min_count=2)
    assert list(rolling.dropna()) == [0.5, 0.5, 1.0]


def run_aci(actuals, config=ACIConfig(alpha=0.1, gamma=0.01)):
    predictor, widths = AdaptiveConformalPredictor(SCORES, config), []
    for origin, actual in enumerate(actuals):
        lower, upper = predictor.issue(origin, 0.0)
        widths.append(upper - lower)
        predictor.update(origin, origin + 15, actual)
    return predictor, widths


def test_misses_widen_and_hits_narrow():
    missed, widths = run_aci([1e9] * 8)
    assert missed.alpha_t == pytest.approx(0.1 + 8 * 0.01 * (0.1 - 1))
    assert widths == sorted(widths) and widths[-1] > widths[0]
    hit, widths = run_aci([0.0] * 50)
    assert hit.alpha_t == pytest.approx(0.1 + 50 * 0.01 * 0.1)
    assert widths == sorted(widths, reverse=True) and widths[-1] < widths[0]


def test_enough_misses_give_an_infinite_interval():
    predictor, widths = run_aci([1e9] * 40)
    first = widths.index(math.inf)
    assert first > 0 and predictor.alpha_t < ACIConfig().alpha
    # An infinite interval covers everything, so alpha_t recovers and widths return.
    assert any(math.isfinite(w) for w in widths[first + 1 :])


def test_no_update_without_the_target():
    predictor = AdaptiveConformalPredictor(SCORES)
    predictor.issue(0, 0.0)
    for arguments in ((0, 14, 1.0), (0, 15, np.nan), (1, 16, 1.0)):
        with pytest.raises(ValueError):
            predictor.update(*arguments)
    assert predictor.alpha_t == 0.1 and predictor.updates == 0


def test_replay_updates_alpha_only_after_the_target_arrives():
    """Errors jump at minute 400; alpha_t must first change at 400, not before."""
    df = pd.DataFrame({"timestamp": pd.date_range("1970-01-01", periods=600, freq="min")})
    for name in schema.MEASUREMENT_COLUMNS:
        df[name] = 1.0
    df.loc[400:, "Global_active_power"] = 9.0
    period = pd.DatetimeIndex(df["timestamp"].iloc[59:560])
    calibration, evaluation = calibration_split(period, SplitConformalConfig(
        calibration_fraction=0.3))
    intervals = IntervalReplay(calibration, evaluation, LATER, SplitConformalConfig(),
                               ACIConfig(gamma=0.01))
    replay(df, period, lambda minute, features: 1.0, intervals)
    frame = intervals.frame().set_index("timestamp")
    minute = lambda m: pd.Timestamp("1970-01-01") + pd.Timedelta(minutes=m)
    # The first miss has its target at 400, so it was issued at 385. Intervals
    # issued before minute 400 cannot know about it.
    before = frame.loc[: minute(399), "aci_alpha"]
    assert before.is_monotonic_increasing and len(before)
    assert frame.loc[minute(401), "aci_alpha"] < frame.loc[minute(400), "aci_alpha"]
    assert frame.loc[minute(400), "aci_alpha"] < before.iloc[-1]
