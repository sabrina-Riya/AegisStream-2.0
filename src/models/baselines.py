"""Four baselines, their validation-only tuning, and measurement helpers.

Tuning functions receive training and validation data only; they cannot see test.
"""

import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.data import schema
from src.data.splitter import Split, Splits, scale_features

POWER = "Global_active_power"
LATEST = f"{POWER}_lag_0"
SEASONAL_MINUTES = 1440
SEASONAL = f"{POWER}_lag_{SEASONAL_MINUTES}"
RANDOM_STATE = 0
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
BOOSTING_GRID = (
    {"learning_rate": 0.1, "max_leaf_nodes": 31, "max_iter": 100},
    {"learning_rate": 0.1, "max_leaf_nodes": 31, "max_iter": 300},
    {"learning_rate": 0.05, "max_leaf_nodes": 63, "max_iter": 300},
    {"learning_rate": 0.1, "max_leaf_nodes": 63, "max_iter": 200},
)


class Persistence:
    """Predict that power at t+15 equals power at t."""

    def predict(self, X):
        return X[LATEST].to_numpy()


class SeasonalPersistence:
    """Predict the value observed 1,440 minutes before t."""

    def predict(self, X):
        return X[SEASONAL].to_numpy()


def seasonal_values(df, index):
    """Power at exactly t-1440 for each t in index; NaN where unobserved."""
    observed = df.set_index(schema.TIMESTAMP_COLUMN)[POWER]
    values = observed.reindex(index - pd.Timedelta(minutes=SEASONAL_MINUTES))
    return pd.Series(values.to_numpy(), index=index, name=SEASONAL)


def comparable_rows(part, seasonal):
    """Keep rows that every model can predict, so scores share one row set."""
    values = seasonal.loc[part.X.index]
    keep = np.isfinite(values.to_numpy())
    return Split(part.name, part.X[keep], part.y[keep], part.purged_rows), values[keep]


def errors(actual, predicted):
    difference = np.asarray(predicted) - np.asarray(actual)
    return {
        "mae_kw": float(np.abs(difference).mean()),
        "rmse_kw": float(np.sqrt(np.square(difference).mean())),
    }


def _search(candidates, fit, validation):
    """Fit each candidate; keep the one with the lowest validation RMSE."""
    trials, best = [], None
    for parameters in candidates:
        start = time.perf_counter()
        model = fit(parameters)
        seconds = time.perf_counter() - start
        score = errors(validation.y, model.predict(validation.X))
        trials.append({**parameters, **score, "train_seconds": seconds})
        if best is None or score["rmse_kw"] < best[0]:
            best = (score["rmse_kw"], model, parameters, seconds)
    _, model, parameters, seconds = best
    return model, {"selected": parameters, "train_seconds": seconds, "trials": trials}


def tune_ridge(train, validation, alphas=RIDGE_ALPHAS):
    start = time.perf_counter()
    scaler, X_train, *_ = scale_features(Splits(train, validation, validation))
    scaling_seconds = time.perf_counter() - start
    matrix = X_train.to_numpy()

    def fit(parameters):
        ridge = Ridge(**parameters).fit(matrix, train.y.to_numpy())
        return Pipeline([("scale", scaler), ("ridge", ridge)])

    model, info = _search([{"alpha": a} for a in alphas], fit, validation)
    info["train_seconds"] += scaling_seconds
    return model, info


def tune_boosting(train, validation, grid=BOOSTING_GRID):
    def fit(parameters):
        # early_stopping would otherwise hold out a RANDOM part of training data.
        model = HistGradientBoostingRegressor(
            early_stopping=False, random_state=RANDOM_STATE, **parameters
        )
        return model.fit(train.X, train.y)

    return _search(grid, fit, validation)


def tune_all(train, validation, alphas=RIDGE_ALPHAS, grid=BOOSTING_GRID):
    """Return {name: (model, info)} using only training and validation data."""
    fixed = {"selected": {}, "train_seconds": 0.0, "trials": []}
    return {
        "persistence": (Persistence(), fixed),
        "seasonal_persistence": (SeasonalPersistence(), fixed),
        "ridge": tune_ridge(train, validation, alphas),
        "hist_gradient_boosting": tune_boosting(train, validation, grid),
    }


def model_input(name, part, seasonal):
    """Only seasonal persistence sees the t-1440 column."""
    return seasonal.to_frame() if name == "seasonal_persistence" else part.X


def measure_latency(model, X, single_calls=300, batch_repeats=5):
    """Time predict() only; feature construction is not included."""
    single = []
    for position in np.linspace(0, len(X) - 1, single_calls).astype(int):
        row = X.iloc[[position]]
        start = time.perf_counter()
        model.predict(row)
        single.append(time.perf_counter() - start)
    batch = []
    for _ in range(batch_repeats):
        start = time.perf_counter()
        model.predict(X)
        batch.append(time.perf_counter() - start)
    return {
        "single_row_ms_median": 1000 * float(np.median(single)),
        "single_row_ms_p95": 1000 * float(np.percentile(single, 95)),
        "batch_ms_median": 1000 * float(np.median(batch)),
        "batch_rows": len(X),
    }


def serialized_bytes(model):
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
