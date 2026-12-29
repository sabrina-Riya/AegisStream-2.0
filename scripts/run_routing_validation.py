"""Compare FastNet only, RobustNet only and the adaptive router on validation.

Run from the project root, after scripts.train_baselines:
    python -m scripts.run_routing_validation
Use --max-rows 20000 for a quick check.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.run_stream_benchmark import load_models, table
from src.data import schema
from src.data.loader import load_raw
from src.data.splitter import chronological_split
from src.features.target_builder import HORIZON_MINUTES, build_dataset
from src.monitoring.alert_manager import AlertManager
from src.monitoring.error_monitor import ErrorMonitor, ErrorMonitorConfig, ErrorReference
from src.monitoring.input_monitor import InputMonitor
from src.monitoring.drift_detector import PageHinkley
from src.routing.model_router import ModelRouter
from src.routing.switching_policy import SwitchingPolicyConfig
from src.streaming.replay_engine import ReplayEngine, sklearn_predictor
from src.streaming.stream_reader import STREAM_COLUMNS, StreamReader, to_minute
from src.streaming.stream_state import FEATURE_NAMES


def training_references(df, train, fast_model):
    """Error reference and a typical daily MAE, from training data only."""
    minutes = train.X.index.to_numpy().astype("datetime64[m]").astype("int64") + HORIZON_MINUTES
    errors = np.abs(fast_model.predict(train.X) - train.y.to_numpy())
    reference = ErrorReference.from_training(minutes, errors)
    daily = pd.Series(errors).groupby(minutes // 1440).agg(["mean", "count"])
    typical = float(daily.loc[daily["count"] >= 720, "mean"].median())
    history = df[df[schema.TIMESTAMP_COLUMN] <= train.X.index[-1]]
    grid = history.set_index(schema.TIMESTAMP_COLUMN)[list(STREAM_COLUMNS)].asfreq("min")
    return reference, typical, grid.to_numpy()


def summarise(name, result, calls, seconds, decisions=None):
    metrics = result.metrics()
    events = [] if decisions is None else decisions
    return {
        "configuration": name,
        "resolved": result.resolved,
        "mae_kw": metrics["mae_kw"],
        "rmse_kw": metrics["rmse_kw"],
        "fast_calls": calls[0],
        "robust_calls": calls[1],
        "inference_seconds": sum(seconds),
        "inference_ms_per_prediction": 1000 * sum(seconds) / max(result.predictions, 1),
        "step_median_ms": metrics["latency_median_ms"],
        "step_p95_ms": metrics["latency_p95_ms"],
        "switches": sum(e["event"] == "switch" for e in events),
        "probes": sum(e["event"] == "probe_start" for e in events),
    }


def timed(predict):
    """Count calls and time spent inside one model."""
    import time

    stats = {"calls": 0, "seconds": 0.0}

    def wrapped(features):
        start = time.perf_counter()
        value = predict(features)
        stats["seconds"] += time.perf_counter() - start
        stats["calls"] += 1
        return value

    return wrapped, stats


def run(df, splits, dataset, models, max_rows=None, config=None, make_predictor=None):
    """Return (summary frame, decision log, alert log, references)."""
    make_predictor = make_predictor or (lambda name, model: sklearn_predictor(model))
    period = splits.validation.X.index
    if max_rows:
        period = period[:max_rows]
    reference, typical, training_grid = training_references(df, splits.train, models["FastNet"])
    config = config or SwitchingPolicyConfig(switch_back_mae_threshold=typical)

    def replay(predict, **callbacks):
        reader = StreamReader(df, period[0] - pd.Timedelta(minutes=59),
                              period[-1] + pd.Timedelta(minutes=HORIZON_MINUTES))
        return ReplayEngine(predict).run(
            reader, to_minute(period[0]), to_minute(period[-1]), **callbacks)

    rows = []
    for label, name, position in (("fastnet_only", "FastNet", 0),
                                  ("robustnet_only", "RobustNet", 1)):
        print(f"{label}...", flush=True)
        predict, stats = timed(make_predictor(name, models[name]))
        result = replay(predict)
        calls, seconds = [0, 0], [0.0, 0.0]
        calls[position], seconds[position] = stats["calls"], stats["seconds"]
        rows.append(summarise(label, result, calls, seconds))

    print("adaptive_router...", flush=True)
    alerts = AlertManager()
    monitor_config = ErrorMonitorConfig()
    errors = ErrorMonitor(reference, alerts, monitor_config,
                          detectors={"page_hinkley": PageHinkley()})
    inputs = InputMonitor.from_training(STREAM_COLUMNS, training_grid, alerts)
    router = ModelRouter(
        make_predictor("FastNet", models["FastNet"]),
        make_predictor("RobustNet", models["RobustNet"]),
        alerts, reference.mae_threshold, config, errors,
        mae_window_minutes=monitor_config.window_minutes,
        mae_min_samples=int(monitor_config.min_coverage * monitor_config.window_minutes))

    def on_observation(minute, values):
        inputs.update(minute, values)  # logged as context; never triggers a switch
        router.on_observation(minute, values)

    result = replay(router.predict, on_observation=on_observation,
                    on_resolved=router.on_resolved)
    state = router.state
    rows.append(summarise("adaptive_router", result,
                          [state.calls["fast_net"], state.calls["robust_net"]],
                          [state.seconds["fast_net"], state.seconds["robust_net"]],
                          state.decisions))
    settings = {**asdict(config), "fast_mae_trigger": reference.mae_threshold}
    return pd.DataFrame(rows), state.decision_frame(), alerts.to_frame(), settings, period


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/household_power_consumption.txt")
    parser.add_argument("--models", default="results/models", type=Path)
    parser.add_argument("--root", default=".", type=Path)
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()

    models = load_models(args.models)
    loaded = load_raw(args.input)
    dataset = build_dataset(loaded.dataframe)
    splits = chronological_split(*dataset.clean())
    with threadpool_limits(limits=1):
        for model in models.values():  # warm up outside timing
            sklearn_predictor(model)(np.zeros(len(FEATURE_NAMES)))
        summary, decisions, alerts, settings, period = run(
            loaded.dataframe, splits, dataset, models, args.max_rows)

    tables, logs, docs = args.root / "results/tables", args.root / "results/logs", args.root / "docs"
    for folder in (tables, logs, docs):
        folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables / "routing_validation.csv", index=False)
    decisions.to_csv(logs / "routing_decisions.csv", index=False)

    events = (decisions.groupby(["event", "reason"]).size().rename("count").reset_index()
              if len(decisions) else None)
    kinds = alerts.groupby(["drift_type", "monitor"]).size().rename("alerts").reset_index()
    report = f"""# Routing validation report

Validation only; the test period is not used. Historical replay is a simulation.

Period: {period[0]} to {period[-1]}{f" (first {args.max_rows:,} rows only)" if args.max_rows else ""}.
Raw SHA-256: `{loaded.sha256}`

## Comparison

{table(summary[["configuration", "resolved", "mae_kw", "rmse_kw", "fast_calls", "robust_calls"]])}

{table(summary[["configuration", "inference_seconds", "inference_ms_per_prediction",
                "step_median_ms", "step_p95_ms", "switches", "probes"]])}

## Decisions

{table(events) if events is not None else "The router made no probes or switches."}

The full log is in `results/logs/routing_decisions.csv`.

## Alerts seen by the router

{table(kinds) if len(kinds) else "None."}

Input alerts are context only. They cannot start a probe or a switch.

## Settings (fixed before this run, not tuned)

""" + "\n".join(f"- {k}: {v}" for k, v in settings.items()) + """

## How to read this

- The router only compares the two models after an error trigger. A steady
  RobustNet advantage that raises no trigger is not picked up, by design.
- Adaptive inference time includes both models while probing or on RobustNet.
- Step latency includes monitoring for the router but not for the single-model runs.
- One period and one setting: this does not show the settings are good in general.
- Probes re-check the threshold on every new pair, which favours chance passes.
"""
    (docs / "routing_report.md").write_text(report, encoding="utf-8")
    print(summary.T.to_string())
    print(decisions[["timestamp", "event", "reason", "samples", "fast_mae", "robust_mae"]]
          .to_string(index=False) if len(decisions) else "no decisions")
    print(settings)


if __name__ == "__main__":
    main()
