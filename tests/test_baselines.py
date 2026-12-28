"""Baseline tests on small generated inputs, not real data."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from scripts import train_baselines as script
from src.data import schema
from src.data.splitter import Split, chronological_split
from src.features.target_builder import build_dataset
from src.models import baselines as B

GRID = ({"learning_rate": 0.1, "max_leaf_nodes": 7, "max_iter": 10},)


@pytest.fixture(scope="module")
def setup():
    rows = 4000
    df = pd.DataFrame({"timestamp": pd.date_range("2007-01-01", periods=rows, freq="min")})
    noise = np.random.default_rng(0).random((rows, len(schema.MEASUREMENT_COLUMNS)))
    for position, name in enumerate(schema.MEASUREMENT_COLUMNS):
        df[name] = noise[:, position]
    dataset = build_dataset(df)
    splits = chronological_split(*dataset.clean())
    return df, splits, B.seasonal_values(df, dataset.features.index)


def test_persistence_predicts_value_at_t(setup):
    df, splits, _ = setup
    observed = df.set_index("timestamp")[B.POWER]
    X = splits.test.X
    np.testing.assert_array_equal(B.Persistence().predict(X), observed.loc[X.index])


def test_seasonal_is_exactly_1440_minutes_earlier(setup):
    df, _, seasonal = setup
    assert seasonal.iloc[:1440].isna().all()
    np.testing.assert_array_equal(seasonal.iloc[1440:], df[B.POWER].iloc[:-1440])


def test_seasonal_uses_time_not_row_position(setup):
    df = setup[0]
    gappy = df.drop(index=100)
    index = pd.DatetimeIndex(df["timestamp"].iloc[[1540, 1541]])
    values = B.seasonal_values(gappy, index)
    assert np.isnan(values.iloc[0]) and values.iloc[1] == df[B.POWER][101]


def test_missing_seasonal_value_removes_row_from_comparison(setup):
    _, splits, seasonal = setup
    part = splits.validation
    changed = seasonal.copy()
    changed.loc[part.X.index[3]] = np.nan
    kept, values = B.comparable_rows(part, changed)
    assert part.X.index[3] not in kept.X.index
    assert kept.X.index.equals(kept.y.index) and kept.X.index.equals(values.index)


def test_errors_by_hand():
    assert B.errors([1.0, 2.0], [2.0, 0.0]) == {"mae_kw": 1.5, "rmse_kw": pytest.approx(2.5**0.5)}


def test_scaler_is_fitted_on_training_only(setup):
    _, splits, _ = setup
    shifted = Split("validation", splits.validation.X.astype("float64") + 1000, splits.validation.y)
    model, _ = B.tune_ridge(splits.train, shifted, alphas=(1.0,))
    np.testing.assert_allclose(model.named_steps["scale"].mean_, splits.train.X.mean())


def test_test_period_cannot_affect_fitting_or_tuning(setup, tmp_path, monkeypatch):
    """Run the whole script twice; the second file has a different test period."""
    df, splits, _ = setup
    tune = B.tune_all
    monkeypatch.setattr(B, "tune_all", lambda a, b: tune(a, b, alphas=(0.1, 10.0), grid=GRID))
    monkeypatch.setattr(B, "measure_latency", lambda model, X: {
        "single_row_ms_median": 0.0, "single_row_ms_p95": 0.0, "batch_ms_median": 0.0})

    changed = df.copy()
    first_input = splits.test.X.index[0] - pd.Timedelta(minutes=59)
    changed.loc[changed["timestamp"] >= first_input, list(schema.MEASUREMENT_COLUMNS)] += 100

    results = []
    for name, data in (("original", df), ("changed", changed)):
        raw = data.drop(columns="timestamp")
        raw.insert(0, "Time", data["timestamp"].dt.strftime("%H:%M:%S"))
        raw.insert(0, "Date", data["timestamp"].dt.strftime("%d/%m/%Y"))
        path = tmp_path / f"{name}.txt"
        raw.to_csv(path, sep=";", index=False)
        root = tmp_path / name
        script.run(path, root)
        config = json.loads((root / "results/tables/baseline_configs.json").read_text())
        models = {
            key: pickle.loads((root / f"results/models/{key}.pkl").read_bytes())
            for key in ("ridge", "hist_gradient_boosting")
        }
        metrics = pd.read_csv(root / "results/tables/baseline_metrics.csv")
        results.append((config, models, metrics))

    (config_a, models_a, metrics_a), (config_b, models_b, metrics_b) = results
    for key, model in models_a.items():
        assert config_a["models"][key]["selected"] == config_b["models"][key]["selected"]
        np.testing.assert_array_equal(
            model.predict(splits.validation.X), models_b[key].predict(splits.validation.X)
        )
    columns = ["validation_mae_kw", "validation_rmse_kw"]
    pd.testing.assert_frame_equal(metrics_a[columns], metrics_b[columns])
    assert not np.allclose(metrics_a["test_mae_kw"], metrics_b["test_mae_kw"])


def test_boosting_has_no_random_holdout(setup):
    _, splits, _ = setup
    model, _ = B.tune_boosting(splits.train, splits.validation, grid=GRID)
    assert model.early_stopping is False and model.n_iter_ == 10
    assert list(model.feature_names_in_) == list(splits.train.X.columns)
    assert B.SEASONAL not in model.feature_names_in_
