"""Run one system configuration over one period, causally.

Models are trained on the training split with fixed hyperparameters. References
come from training, conformal calibration from validation. Nothing is fitted or
chosen on the test split.
"""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.data import schema
from src.data.splitter import Splits, chronological_split, scale_features
from src.features.target_builder import HORIZON_MINUTES, build_dataset
from src.features.feature_builder import build_features
from src.models.baselines import serialized_bytes
from src.monitoring.alert_manager import AlertManager
from src.monitoring.drift_detector import AdaptiveWindow, PageHinkley
from src.monitoring.error_monitor import ErrorMonitor, ErrorReference
from src.monitoring.input_monitor import InputMonitor, Reference
from src.routing.model_router import ModelRouter
from src.streaming.replay_engine import ReplayEngine, sklearn_predictor
from src.streaming.stream_reader import STREAM_COLUMNS, StreamReader, to_minute
from src.streaming.stream_state import FEATURE_NAMES
from src.uncertainty.adaptive_conformal import AdaptiveConformalPredictor
from src.uncertainty.split_conformal import SplitConformalPredictor, calibration_split

from . import metrics as M
from .config import SystemSpec

WARMUP = pd.Timedelta(minutes=59)
HORIZON = pd.Timedelta(minutes=HORIZON_MINUTES)


def minutes_of(index):
    return index.to_numpy().astype("datetime64[m]").astype("int64")


def stamps(minutes):
    return pd.to_datetime(np.asarray(minutes, dtype="int64") * 60, unit="s")


def train_models(train, validation, settings):
    """Fixed hyperparameters; same construction as the baseline training."""
    scaler, X_train, *_ = scale_features(Splits(train, validation, validation))
    ridge = Ridge(**settings["fast_net"]).fit(X_train.to_numpy(), train.y.to_numpy())
    robust = HistGradientBoostingRegressor(early_stopping=False, **settings["robust_net"])
    return {"fast": Pipeline([("scale", scaler), ("ridge", ridge)]),
            "robust": robust.fit(train.X, train.y)}


class Context:
    """Everything shared by the runs, built once from natural data."""

    def __init__(self, df, config):
        self.df, self.config = df, config
        data = config.data
        dataset = build_dataset(df)
        self.splits = chronological_split(
            *dataset.clean(), train_fraction=data["train_fraction"],
            validation_fraction=data["validation_fraction"],
            purge_minutes=data["purge_minutes"])
        self.test_start = self.splits.test.X.index[0]
        train = self.splits.train
        self.models = train_models(train, self.splits.validation, config.model)

        train_minutes = minutes_of(train.X.index) + HORIZON_MINUTES
        errors = np.abs(self.models["fast"].predict(train.X) - train.y.to_numpy())
        self.error_reference = ErrorReference.from_training(
            train_minutes, errors, config.error_monitor)
        daily = pd.Series(errors).groupby(train_minutes // 1440).agg(["mean", "count"])
        self.typical_mae = float(daily.loc[daily["count"] >= 720, "mean"].median())

        history = df[df[schema.TIMESTAMP_COLUMN] <= train.X.index[-1]]
        grid = history.set_index(schema.TIMESTAMP_COLUMN)[list(STREAM_COLUMNS)].asfreq("min")
        self.input_references = [Reference(grid[c].to_numpy(), config.input_monitor)
                                 for c in STREAM_COLUMNS]
        self.training_std = history[list(schema.MEASUREMENT_COLUMNS)].std().to_dict()
        self._calibration = {}

    def periods(self, split):
        """(calibration origins, evaluation origins) for 'test' or 'validation'."""
        validation = self.splits.validation.X.index
        if split == "test":
            return validation, self.splits.test.X.index
        if split == "validation":  # for trial runs that must not look at test
            return calibration_split(validation, self.config.split_conformal)
        raise ValueError(f"unknown split: {split}")

    def period_data(self, df, period):
        """Only the rows a replay of this period can read."""
        stamps_ = df[schema.TIMESTAMP_COLUMN]
        keep = (stamps_ >= period[0] - WARMUP) & (stamps_ <= period[-1] + HORIZON)
        return df[keep].reset_index(drop=True)

    def predictors(self, data, live):
        """{name: function(minute, features) -> kW}."""
        if live:
            wrapped = {n: sklearn_predictor(m) for n, m in self.models.items()}
            return {n: (lambda minute, f, p=p: p(f)) for n, p in wrapped.items()}
        X = build_features(data)[list(FEATURE_NAMES)].astype("float64").dropna()
        keys = minutes_of(X.index)
        out = {}
        for name, model in self.models.items():
            table = dict(zip(keys, model.predict(X)))
            out[name] = lambda minute, f, t=table: t[minute]
        return out

    def calibration_scores(self, spec, split):
        """Sorted absolute residuals of this system on the calibration period."""
        key = (spec.model, spec.error_monitor, split)
        if key not in self._calibration:
            period, evaluation = self.periods(split)
            if period[-1] + HORIZON >= evaluation[0]:
                raise ValueError("calibration overlaps evaluation")
            run = simulate(self, spec_without_extras(spec), self.df, period)
            resolved = run["records"]
            predictor = SplitConformalPredictor(self.config.split_conformal).calibrate(
                resolved["actual"], resolved["predicted"], resolved["timestamp"],
                test_start=self.test_start)
            self._calibration[key] = predictor
        return self._calibration[key]


def spec_without_extras(spec):
    return SystemSpec(spec.model, False, spec.error_monitor and spec.model == "router", False)


def simulate(context, spec, df, period, calibrator=None, live=False, rate=None,
             stall_seconds=0.0):
    """Replay `period` of `df` through one system. Returns results and logs."""
    config = context.config
    data = context.period_data(df, period)
    predict = context.predictors(data, live)
    alerts = AlertManager(config.alerts)
    current = [None]
    inputs = router = monitor = aci = None

    if spec.input_monitor:
        inputs = InputMonitor(STREAM_COLUMNS, context.input_references, alerts,
                              config.input_monitor)
    if spec.error_monitor:
        available = {"page_hinkley": lambda: PageHinkley(config.page_hinkley),
                     "adwin_style": lambda: AdaptiveWindow(config.adwin)}
        monitor = ErrorMonitor(
            context.error_reference, alerts, config.error_monitor,
            {n: available[n]() for n in config.monitoring["error_detectors"]})
    if spec.model == "router":
        settings = config.error_monitor
        # Without an error monitor the rolling-MAE trigger is disabled too.
        router = ModelRouter(
            lambda f: predict["fast"](current[0], f),
            lambda f: predict["robust"](current[0], f),
            alerts, context.error_reference.mae_threshold if spec.error_monitor else np.inf,
            config.policy(context.typical_mae), monitor,
            mae_window_minutes=settings.window_minutes,
            mae_min_samples=int(settings.min_coverage * settings.window_minutes))
    if spec.uncertainty:
        if calibrator is None:
            raise ValueError("uncertainty needs a calibrator")
        aci = AdaptiveConformalPredictor(calibrator.scores, config.aci)

    issued, intervals = {}, []

    def on_observation(minute, values):
        current[0] = minute
        if inputs is not None:
            inputs.update(minute, values)
        if router is not None:
            router.on_observation(minute, values)

    def predictor(features):
        value = (router.predict(features) if router is not None
                 else predict[spec.model](current[0], features))
        if aci is not None:
            origin = current[0]
            fixed = calibrator.interval(value)
            aci.issue(origin, value)
            aci.discard_before(origin - HORIZON_MINUTES)
            issued[origin] = fixed
        return value

    def on_resolved(origin, target, predicted, actual):
        if router is not None:
            router.on_resolved(origin, target, predicted, actual)
        elif monitor is not None:
            monitor.update(origin, target, predicted, actual)
        if aci is not None:
            adaptive = aci.update(origin, target, actual)
            intervals.append((origin, actual, *issued.pop(origin), *adaptive))

    reader = StreamReader(data)
    result = ReplayEngine(predictor).run(
        reader, to_minute(period[0]), to_minute(period[-1]), rate=rate,
        stall_at=len(reader) // 4 if stall_seconds else None, stall_seconds=stall_seconds,
        collect=True, on_observation=on_observation, on_resolved=on_resolved)

    origins = [r[0] for r in result.records]
    records = pd.DataFrame({"timestamp": stamps(origins),
                            "predicted": [r[1] for r in result.records],
                            "actual": [r[2] for r in result.records]})
    frame = pd.DataFrame(intervals, columns=["origin", "actual", "split_lower", "split_upper",
                                             "aci_lower", "aci_upper"])
    frame.insert(0, "timestamp", stamps(frame.pop("origin")))
    decisions = router.state.decision_frame() if router is not None else None
    return {"result": result, "records": records, "intervals": frame,
            "alerts": alerts.to_frame(), "decisions": decisions,
            "calls": dict(router.state.calls) if router is not None else None}


def accuracy_row(context, spec, run, period):
    """Accuracy, alert, routing and interval metrics (no timing)."""
    result, alerts, decisions = run["result"], run["alerts"], run["decisions"]
    switches = probes = 0
    if decisions is not None:
        switches = int((decisions["event"] == "switch").sum())
        probes = int((decisions["event"] == "probe_start").sum())
    robust_calls = run["calls"]["robust_net"] if run["calls"] else (
        result.predictions if spec.model == "robust" else 0)
    row = {
        "model": spec.model, "rows": result.rows, "predictions": result.predictions,
        "skipped_incomplete": result.skipped_incomplete,
        **M.point_errors(run["records"]["actual"], run["records"]["predicted"]),
        "input_alerts": int((alerts["drift_type"] == "input_drift").sum()),
        "error_alerts": int((alerts["drift_type"] == "error_drift").sum()),
        "probes": probes, "switches": switches,
        "switches_per_30_days": M.switching_frequency(switches, period[0], period[-1]),
        "robust_call_fraction": robust_calls / max(result.predictions, 1),
    }
    if spec.uncertainty:
        row.update(M.interval_summary(run["intervals"], "split"))
        row.update(M.interval_summary(run["intervals"], "aci"))
    return row


def performance_row(context, spec, period, calibrator):
    """Time live model calls on the first rows of the period."""
    settings = context.config.streaming
    part = period[: settings["benchmark_rows"]]
    for model in context.models.values():  # warm up outside timing
        sklearn_predictor(model)(np.zeros(len(FEATURE_NAMES)))
    started = time.perf_counter()
    full = simulate(context, spec, context.df, part, calibrator, live=True)["result"]
    rate = settings["paced_rate_rows_per_s"]
    paced_part = part[: min(len(part), int(rate * 10))]
    paced = simulate(context, spec, context.df, paced_part, calibrator, live=True, rate=rate,
                     stall_seconds=settings["stall_seconds"])["result"]
    measured, stressed = full.metrics(), paced.metrics()
    if measured["max_queue_depth"] > settings["max_queue_depth"]:
        raise RuntimeError("prediction queue exceeded the configured depth")
    used = ["fast", "robust"] if spec.model == "router" else [spec.model]
    return {
        "benchmark_rows": len(part),
        **{k: measured[k] for k in ("latency_median_ms", "latency_p95_ms",
                                    "throughput_rows_s", "peak_rss_mb", "max_queue_depth")},
        "model_kb": sum(serialized_bytes(context.models[n]) for n in used) / 1024,
        "paced_rate_rows_s": rate,
        "max_backlog_rows": stressed["max_backlog_rows"],
        "recovery_s": stressed["recovery_s"],
        "benchmark_seconds": time.perf_counter() - started,
    }
