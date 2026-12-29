"""Split conformal vs ACI on the later half of validation. Test is not used.

Run from the project root, after scripts.train_baselines:
    python -m scripts.run_uncertainty_validation
"""

import argparse
import pickle
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_routing_validation import training_references
from scripts.run_stream_benchmark import load_models, table
from src.data.loader import load_raw
from src.data.splitter import chronological_split
from src.features.target_builder import HORIZON_MINUTES, build_dataset
from src.monitoring.alert_manager import AlertManager
from src.monitoring.drift_detector import PageHinkley
from src.monitoring.error_monitor import ErrorMonitor, ErrorMonitorConfig
from src.routing.model_router import ModelRouter
from src.routing.switching_policy import SwitchingPolicyConfig
from src.streaming.replay_engine import ReplayEngine
from src.streaming.stream_reader import StreamReader, to_minute
from src.streaming.stream_state import FEATURE_NAMES
from src.uncertainty import metrics as M
from src.uncertainty.adaptive_conformal import ACIConfig, AdaptiveConformalPredictor
from src.uncertainty.split_conformal import (SplitConformalConfig, SplitConformalPredictor,
                                             calibration_split)

CONFIGURATIONS = ("fastnet", "robustnet", "adaptive_router")


def stamp(minutes):
    return pd.to_datetime(np.asarray(minutes, dtype="int64") * 60, unit="s")


class IntervalReplay:
    """Calibrate on the first slice, then issue and resolve intervals online."""

    def __init__(self, calibration, evaluation, test_start, split_config, aci_config):
        self.calibration_end = to_minute(calibration[-1])
        self.evaluation_start = to_minute(evaluation[0])
        self.test_start, self.aci_config = test_start, aci_config
        self.split = SplitConformalPredictor(split_config)
        self.aci = None
        self.residuals = []  # (origin, actual, predicted)
        self.issued = {}  # origin -> (prediction, split bounds, ACI alpha_t)
        self.rows = []
        self.seconds = {"calibration": 0.0, "split_issue": 0.0, "aci_issue": 0.0,
                        "aci_update": 0.0}
        self.count = 0

    def _timed(self, key, function, *args, **kwargs):
        start = time.perf_counter()
        value = function(*args, **kwargs)
        self.seconds[key] += time.perf_counter() - start
        return value

    def on_prediction(self, origin, prediction):
        if origin < self.evaluation_start:
            return
        if self.aci is None:  # every calibration target has resolved by now
            origins, actual, predicted = zip(*self.residuals)
            self._timed("calibration", self.split.calibrate, actual, predicted,
                        stamp(origins), test_start=self.test_start)
            self.aci = AdaptiveConformalPredictor(self.split.scores, self.aci_config)
        alpha = self.aci.alpha_t
        fixed = self._timed("split_issue", self.split.interval, prediction)
        self._timed("aci_issue", self.aci.issue, origin, prediction)
        self.aci.discard_before(origin - HORIZON_MINUTES)
        self.issued[origin] = (prediction, fixed, alpha)
        self.count += 1

    def on_resolved(self, origin, target, predicted, actual):
        if origin <= self.calibration_end:
            self.residuals.append((origin, actual, predicted))
        elif origin in self.issued:
            prediction, fixed, alpha = self.issued.pop(origin)
            adaptive = self._timed("aci_update", self.aci.update, origin, target, actual)
            self.rows.append((origin, prediction, actual, *fixed, *adaptive, alpha))

    def frame(self):
        out = pd.DataFrame(self.rows, columns=[
            "origin", "predicted", "actual", "split_lower", "split_upper",
            "aci_lower", "aci_upper", "aci_alpha"])
        out.insert(0, "timestamp", stamp(out.pop("origin")))
        return out


def replay(df, period, predict, intervals, router=None):
    """One causal pass over validation. `predict(minute, features)` returns kW."""
    current = [None]

    def on_observation(minute, values):
        current[0] = minute
        if router is not None:
            router.on_observation(minute, values)

    def predictor(features):
        value = predict(current[0], features)
        intervals.on_prediction(current[0], value)
        return value

    def on_resolved(*arguments):
        if router is not None:
            router.on_resolved(*arguments)
        intervals.on_resolved(*arguments)

    reader = StreamReader(df, period[0] - pd.Timedelta(minutes=59),
                          period[-1] + pd.Timedelta(minutes=HORIZON_MINUTES))
    return ReplayEngine(predictor).run(reader, to_minute(period[0]), to_minute(period[-1]),
                                       on_observation=on_observation, on_resolved=on_resolved)


def run(df, dataset, splits, models, split_config, aci_config):
    period = splits.validation.X.index
    test_start = splits.test.X.index[0]
    if period[-1] + pd.Timedelta(minutes=HORIZON_MINUTES) >= test_start:
        raise ValueError("validation targets reach the test period")
    calibration, evaluation = calibration_split(period, split_config)
    reference, typical, _ = training_references(df, splits.train, models["FastNet"])

    # Batch predictions for validation timestamps only, looked up by minute.
    X = dataset.features.loc[period[0]:period[-1], list(FEATURE_NAMES)].astype("float64").dropna()
    keys = X.index.to_numpy().astype("datetime64[m]").astype("int64")
    lookup = {name: dict(zip(keys, model.predict(X))) for name, model in models.items()}

    rows, levels, frames, decisions = [], [], {}, None
    for name in CONFIGURATIONS:
        print(f"{name}...", flush=True)
        intervals = IntervalReplay(calibration, evaluation, test_start, split_config, aci_config)
        router = None
        if name == "adaptive_router":
            now = [None]
            alerts, monitor = AlertManager(), ErrorMonitorConfig()
            router = ModelRouter(
                lambda f: lookup["FastNet"][now[0]], lambda f: lookup["RobustNet"][now[0]],
                alerts, reference.mae_threshold,
                SwitchingPolicyConfig(switch_back_mae_threshold=typical),
                ErrorMonitor(reference, alerts, monitor,
                             detectors={"page_hinkley": PageHinkley()}),
                mae_window_minutes=monitor.window_minutes,
                mae_min_samples=int(monitor.min_coverage * monitor.window_minutes))

            def predict(minute, features, router=router, now=now):
                now[0] = minute
                return router.predict(features)
        else:
            source = lookup["FastNet" if name == "fastnet" else "RobustNet"]

            def predict(minute, features, source=source):
                return source[minute]

        replay(df, period, predict, intervals, router)
        if router is not None:
            decisions = router.state.decision_frame()
        frame = intervals.frame()
        frames[name] = frame
        # Level boundaries come from calibration predictions only.
        edges = np.quantile([r[2] for r in intervals.residuals], [1 / 3, 2 / 3])
        for method in ("split", "aci"):
            lower, upper = frame[f"{method}_lower"], frame[f"{method}_upper"]
            issue = intervals.seconds[f"{method}_issue"]
            update = intervals.seconds["aci_update"] if method == "aci" else 0.0
            rows.append({
                "configuration": name, "method": method, "nominal": 1 - aci_config.alpha,
                **M.summarise(frame["timestamp"], frame["actual"], lower, upper),
                "mae_kw": float((frame["actual"] - frame["predicted"]).abs().mean()),
                "calibration_rows": len(intervals.residuals),
                "calibration_ms": 1000 * intervals.seconds["calibration"],
                "issue_us": 1e6 * issue / intervals.count,
                "update_us": 1e6 * update / max(len(frame), 1),
            })
            levels.append({"configuration": name, "method": method,
                           **M.coverage_by_level(frame["predicted"], frame["actual"],
                                                 lower, upper, edges)})
    slices = {"calibration": (calibration[0], calibration[-1]),
              "evaluation": (evaluation[0], evaluation[-1]), "test_start": test_start}
    return pd.DataFrame(rows), pd.DataFrame(levels), frames, decisions, slices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/household_power_consumption.txt")
    parser.add_argument("--models", default="results/models", type=Path)
    parser.add_argument("--root", default=".", type=Path)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--gamma", type=float, default=0.005)
    args = parser.parse_args()

    split_config = SplitConformalConfig(alpha=args.alpha)
    aci_config = ACIConfig(alpha=args.alpha, gamma=args.gamma)
    models = load_models(args.models)
    loaded = load_raw(args.input)
    dataset = build_dataset(loaded.dataframe)
    splits = chronological_split(*dataset.clean())
    summary, levels, _, decisions, slices = run(
        loaded.dataframe, dataset, splits, models, split_config, aci_config)

    tables, docs = args.root / "results/tables", args.root / "docs"
    tables.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables / "uncertainty_validation.csv", index=False)
    switches = 0 if decisions is None else int((decisions["event"] == "switch").sum())
    report = f"""# Uncertainty report (validation only)

Raw SHA-256: `{loaded.sha256}`

- Calibration: {slices['calibration'][0]} to {slices['calibration'][1]}
- Evaluation: {slices['evaluation'][0]} to {slices['evaluation'][1]}
- Test starts {slices['test_start']} and is not used.
- Target alpha {args.alpha} ({1 - args.alpha:.0%} nominal), ACI gamma {args.gamma}.

## Exchangeability limitation

**Split conformal prediction does not provide guaranteed {1 - args.alpha:.0%} coverage on this series.**
Its guarantee requires exchangeable calibration and future errors. Electricity use
is temporally dependent and non-stationary (daily cycles, seasons, changes in the
household's behaviour). The coverage below is an observation about one period.

ACI adjusts alpha_t after each resolved miss or hit. Feedback here is 15 minutes
late and the calibration scores are fixed, so the guarantee in Gibbs and Candes
(2021) is not claimed either. Long-run coverage says little about a given hour or day.

## Results

{table(summary[["configuration", "method", "rows", "mae_kw", "coverage", "mean_width_kw",
                "median_width_kw", "infinite_fraction", "empty_fraction"]])}

## Conditional and rolling coverage

{table(summary[["configuration", "method", "rolling_day_coverage_min",
                "rolling_day_coverage_p05", "hour_coverage_min", "hour_coverage_max"]])}

By predicted level (thirds of calibration predictions):

{table(levels)}

## Overhead

{table(summary[["configuration", "method", "calibration_ms", "issue_us", "update_us"]])}

## Notes

- Models were tuned on all of validation, including the evaluation slice, so
  residuals may be slightly optimistic.
- Point predictions are computed in batch and replayed in time order. RobustNet
  streamed predictions differ from batch on about 0.1% of rows.
- The router switched {switches} times here. With no switches it matches FastNet.
  After a switch, its single calibration set would mix two error distributions.
- Intervals are symmetric and not clipped, so lower bounds can be negative.
- Mean width excludes infinite and empty intervals; read it with those fractions.
"""
    (docs / "uncertainty_report.md").write_text(report, encoding="utf-8")
    print(summary.T.to_string())
    print(levels.to_string(index=False))
    print(slices, "switches", switches)


if __name__ == "__main__":
    main()
