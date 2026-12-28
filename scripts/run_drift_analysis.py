"""Compare change detectors on synthetic data and monitor the validation stream.

Run from the project root, after scripts.train_baselines:
    python -m scripts.run_drift_analysis
"""

import argparse
import pickle
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import schema
from src.data.loader import load_raw
from src.data.splitter import chronological_split
from src.features.target_builder import HORIZON_MINUTES, build_dataset
from src.monitoring.alert_manager import AlertConfig, AlertManager
from src.monitoring.drift_detector import (AdaptiveWindow, AdwinConfig, PageHinkley,
                                           PageHinkleyConfig)
from src.monitoring.error_monitor import ErrorMonitor, ErrorMonitorConfig, ErrorReference
from src.monitoring.input_monitor import InputMonitor, InputMonitorConfig
from src.streaming.replay_engine import ReplayEngine, sklearn_predictor
from src.streaming.stream_reader import STREAM_COLUMNS, StreamReader, to_minute

LENGTH, CHANGE = 6000, 3000
# Three sensitivities each, fixed in advance, so one setting does not decide the result.
DETECTORS = {
    "page_hinkley(threshold=25)": lambda: PageHinkley(PageHinkleyConfig(threshold=25)),
    "page_hinkley(threshold=50)": lambda: PageHinkley(PageHinkleyConfig(threshold=50)),
    "page_hinkley(threshold=100)": lambda: PageHinkley(PageHinkleyConfig(threshold=100)),
    "adwin_style(delta=0.05)": lambda: AdaptiveWindow(AdwinConfig(delta=0.05)),
    "adwin_style(delta=0.002)": lambda: AdaptiveWindow(AdwinConfig(delta=0.002)),
    "adwin_style(delta=0.0001)": lambda: AdaptiveWindow(AdwinConfig(delta=0.0001)),
}


def noise(rng, phi):
    """Unit-variance noise; phi > 0 gives autocorrelation."""
    out = rng.standard_normal(LENGTH)
    for i in range(1, LENGTH):
        out[i] = phi * out[i - 1] + np.sqrt(1 - phi**2) * out[i]
    return out


def scenario(name, seed):
    """Return (signal, change step or None)."""
    rng = np.random.default_rng(seed)
    signal = noise(rng, 0.9 if name.startswith("correlated") else 0.0)
    after = np.arange(LENGTH) >= CHANGE
    if name.endswith("stationary"):
        return signal, None
    if name == "small_shift":
        signal = signal + 0.25 * after
    elif name == "gradual_shift":
        signal = signal + np.clip((np.arange(LENGTH) - CHANGE) / 1000, 0, 1)
    elif name == "variance_only":
        signal = np.where(after, 2 * signal, signal)
    else:  # sudden_shift and correlated_sudden_shift
        signal = signal + 1.0 * after
    return signal, CHANGE


SCENARIOS = ("stationary", "sudden_shift", "small_shift", "gradual_shift", "variance_only",
             "correlated_stationary", "correlated_sudden_shift")


def evaluate(make, signal, change):
    detector, alarms, spent = make(), [], np.empty(len(signal))
    for step, value in enumerate(signal):
        start = time.perf_counter()
        fired = detector.update(float(value))
        spent[step] = time.perf_counter() - start
        if fired:
            alarms.append(step)
    false = sum(1 for a in alarms if change is None or a < change)
    delay = next((a - change for a in alarms if change is not None and a >= change), None)
    return false, delay, 1000 * spent


def compare(seeds, scenarios=SCENARIOS, detectors=DETECTORS):
    rows = []
    for name in scenarios:
        streams = [scenario(name, seed) for seed in range(seeds)]
        for label, make in detectors.items():
            results = [evaluate(make, *stream) for stream in streams]
            changed = streams[0][1] is not None
            delays = [d for _, d, _ in results if d is not None]
            spent = np.concatenate([s for _, _, s in results])
            rows.append({
                "data": "synthetic", "scenario": name, "detector": label, "runs": seeds,
                "false_alarms_per_run": np.mean([f for f, _, _ in results]),
                "missed_changes": seeds - len(delays) if changed else np.nan,
                "median_delay_steps": np.median(delays) if delays else np.nan,
                "mean_ms_per_step": spent.mean(),
                "p95_ms_per_step": np.percentile(spent, 95),
            })
    return pd.DataFrame(rows)


def linear_predictor(pipeline):
    """Same arithmetic as the Ridge pipeline, without per-row DataFrame overhead."""
    scaler, ridge = pipeline.named_steps["scale"], pipeline.named_steps["ridge"]
    mean, scale, coef = scaler.mean_, scaler.scale_, ridge.coef_
    return lambda x: float((x - mean) / scale @ coef + ridge.intercept_)


def monitor_stream(df, dataset, splits, model, predict, alerts, max_rows=None):
    """Replay validation with both monitors. References come from training only."""
    train, period = splits.train, splits.validation.X.index
    if max_rows:
        period = period[:max_rows]
    history = df[df[schema.TIMESTAMP_COLUMN] <= train.X.index[-1]]
    grid = history.set_index(schema.TIMESTAMP_COLUMN)[list(STREAM_COLUMNS)].asfreq("min")
    inputs = InputMonitor.from_training(STREAM_COLUMNS, grid.to_numpy(), alerts)

    # Training errors, stamped with the minute at which each would have resolved.
    minutes = train.X.index.to_numpy().astype("datetime64[m]").astype("int64") + HORIZON_MINUTES
    reference = ErrorReference.from_training(minutes, model.predict(train.X) - train.y.to_numpy())
    detectors = {"page_hinkley": PageHinkley(), "adwin_style": AdaptiveWindow()}
    errors = ErrorMonitor(reference, alerts, detectors=detectors)

    resolved = []  # absolute errors, for the offline detector comparison

    def on_resolved(origin, target, predicted, actual):
        errors.update(origin, target, predicted, actual)
        resolved.append(abs(predicted - actual))

    reader = StreamReader(df, period[0] - pd.Timedelta(minutes=59),
                          period[-1] + pd.Timedelta(minutes=HORIZON_MINUTES))
    result = ReplayEngine(predict).run(
        reader, to_minute(period[0]), to_minute(period[-1]),
        on_observation=inputs.update, on_resolved=on_resolved)
    return result, reference, np.array(resolved), inputs


def stream_comparison(errors, reference, block):
    """Alarm counts and cost on real errors. No ground truth: no delay or misses."""
    usable = len(errors) // block * block
    blocks = errors[:usable].reshape(-1, block).mean(axis=1)
    signal = (blocks - reference.block_mean) / reference.block_std
    rows = []
    for label, make in DETECTORS.items():
        alarms, _, spent = evaluate(make, signal, None)
        rows.append({"data": "validation_errors", "scenario": f"{block}_error_blocks",
                     "detector": label, "runs": 1, "steps": len(signal), "alarms": alarms,
                     "mean_ms_per_step": spent.mean(), "p95_ms_per_step": np.percentile(spent, 95)})
    return pd.DataFrame(rows)


def table(frame):
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "-" if np.isnan(value) else f"{value:,.4g}"
        return str(value)

    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(map(cell, r)) + " |" for r in frame.itertuples(index=False)]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/household_power_consumption.txt")
    parser.add_argument("--models", default="results/models", type=Path)
    parser.add_argument("--root", default=".", type=Path)
    parser.add_argument("--model", choices=("fastnet", "robustnet"), default="fastnet")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()

    stem = "ridge" if args.model == "fastnet" else "hist_gradient_boosting"
    path = args.models / f"{stem}.pkl"
    if not path.is_file():
        raise SystemExit(f"{path} not found: run python -m scripts.train_baselines first")
    model = pickle.loads(path.read_bytes())  # written locally by our own script

    print("Synthetic benchmarks...", flush=True)
    synthetic = compare(args.seeds)

    print("Replaying validation...", flush=True)
    df = load_raw(args.input).dataframe
    dataset = build_dataset(df)
    splits = chronological_split(*dataset.clean())
    predict = linear_predictor(model) if args.model == "fastnet" else sklearn_predictor(model)
    alerts = AlertManager()
    result, reference, errors, inputs = monitor_stream(
        df, dataset, splits, model, predict, alerts, args.max_rows)

    real = pd.concat([stream_comparison(errors, reference, b) for b in (60, 1440)])
    comparison = pd.concat([synthetic, real], ignore_index=True)
    log = alerts.to_frame()
    tables, docs = args.root / "results/tables", args.root / "docs"
    tables.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(tables / "drift_comparison.csv", index=False)
    log.to_csv(tables / "drift_alerts.csv", index=False)

    counts = log.groupby(["drift_type", "monitor"]).size().rename("alerts").reset_index()
    days = {kind: set(log.loc[log["drift_type"] == kind, "timestamp"].dt.date)
            for kind in ("input_drift", "error_drift")}
    by_signal = (log[log["drift_type"] == "input_drift"].groupby("signal").size()
                 .sort_values(ascending=False).rename("alerts").reset_index())
    overlap = pd.DataFrame([
        ("days with an input alert", len(days["input_drift"])),
        ("days with an error alert", len(days["error_drift"])),
        ("days with both", len(days["input_drift"] & days["error_drift"])),
    ], columns=["measure", "value"])
    settings = {
        "input monitor": asdict(InputMonitorConfig()), "error monitor": asdict(ErrorMonitorConfig()),
        "alerts": asdict(AlertConfig()), "page_hinkley": asdict(PageHinkleyConfig()),
        "adwin_style": asdict(AdwinConfig()),
    }
    columns = ["scenario", "detector", "false_alarms_per_run", "missed_changes",
               "median_delay_steps", "mean_ms_per_step"]
    report = f"""# Drift monitoring report

Model: {args.model}. Alerts are observations only: no routing or retraining.

## Two separate monitors

- `input_drift`: recent readings differ from training. It does not show the model is worse.
- `error_drift`: resolved 15-minute-ahead errors are higher than usual, or changed.
  It updates only after the target arrives.

## Synthetic benchmarks ({args.seeds} seeds, {LENGTH} steps, change at step {CHANGE})

Noise has unit variance. Sudden shift +1.0, small +0.25, gradual +1.0 over 1,000 steps,
variance-only doubles the spread. `correlated_*` uses AR(1) noise with coefficient 0.9.
Delay counts from the change to the first later alarm. A run with no later alarm is a miss.

{table(synthetic[columns])}

## Validation stream

{result.resolved:,} resolved predictions; {inputs.checks:,} input checks.
Error window threshold: {reference.mae_threshold:.3f} kW MAE.

{table(counts) if len(counts) else "No alerts."}

Input alerts by signal:

{table(by_signal)}

{table(overlap)}

Same-day overlap is descriptive; it does not show that one caused the other.

Detectors on validation errors. There are **no labelled change points**, so delay,
misses and false alarms cannot be measured here; alarm counts are not accuracy.

{table(real[["scenario", "detector", "steps", "alarms", "mean_ms_per_step"]])}

## Settings

""" + "\n".join(f"- {name}: {value}" for name, value in settings.items()) + """

## Limitations

- References come from training. Model errors there are in-sample, which is optimistic,
  especially for RobustNet.
- Training covers all seasons, so ordinary seasonal weather can still trigger alerts.
- With 6 columns and 3 tests each, some input alerts are expected by chance.
- Synthetic results do not transfer directly to real, seasonal, skewed error streams.
- Timing covers one `update` call and depends on the machine.
"""
    (docs / "drift_report.md").write_text(report, encoding="utf-8")
    print(table(synthetic[columns]))
    print(counts.to_string(index=False))
    print(by_signal.to_string(index=False))
    print(overlap.to_string(index=False))
    print(real[["scenario", "detector", "steps", "alarms", "mean_ms_per_step"]].to_string(index=False))
    print("resolved", result.resolved, "mae", result.absolute_error / result.resolved,
          "threshold", reference.mae_threshold)


if __name__ == "__main__":
    main()
