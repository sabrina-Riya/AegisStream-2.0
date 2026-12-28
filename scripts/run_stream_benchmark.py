"""Replay validation and test periods through FastNet and RobustNet.

Run from the project root, after scripts.train_baselines:
    python -m scripts.run_stream_benchmark
Use --max-rows 5000 for a quick run.
"""

import argparse
import os
import pickle
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import sklearn
from threadpoolctl import threadpool_limits

from src.data.loader import load_raw
from src.data.splitter import chronological_split
from src.features.target_builder import HORIZON_MINUTES, build_dataset
from src.streaming.replay_engine import ReplayEngine, sklearn_predictor
from src.streaming.stream_reader import StreamReader, to_minute
from src.streaming.stream_state import FEATURE_NAMES

MODELS = {"FastNet": "ridge", "RobustNet": "hist_gradient_boosting"}
SELECTED = {
    "FastNet": {"alpha": 0.01},
    "RobustNet": {"learning_rate": 0.05, "max_leaf_nodes": 63, "max_iter": 300},
}


def load_models(folder):
    models = {}
    for name, stem in MODELS.items():
        path = folder / f"{stem}.pkl"
        if not path.is_file():
            raise SystemExit(f"{path} not found: run python -m scripts.train_baselines first")
        model = pickle.loads(path.read_bytes())  # local files written by our own script
        parameters = (model.named_steps["ridge"] if name == "FastNet" else model).get_params()
        wrong = {k: parameters[k] for k, v in SELECTED[name].items() if parameters[k] != v}
        if wrong:
            raise SystemExit(f"{name}: saved model differs from the selection: {wrong}")
        models[name] = model
    return models


def reader_for(df, index):
    """Rows for one split, plus warm-up history and the rows that resolve targets."""
    return StreamReader(df, index[0] - pd.Timedelta(minutes=59),
                        index[-1] + pd.Timedelta(minutes=HORIZON_MINUTES))


def check_parity(model, features, result):
    """Largest difference between streamed and batch predictions."""
    origins = pd.to_datetime([r[0] * 60 for r in result.records], unit="s")
    batch = model.predict(features.loc[origins, list(FEATURE_NAMES)])
    return float(np.abs(batch - np.array([r[1] for r in result.records])).max())


def table(frame):
    def cell(value):
        if isinstance(value, float):
            return "-" if np.isnan(value) else f"{value:,.4g}"
        return str(value)

    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/household_power_consumption.txt")
    parser.add_argument("--models", default="results/models", type=Path)
    parser.add_argument("--root", default=".", type=Path)
    parser.add_argument("--max-rows", type=int, help="limit prediction rows per split")
    parser.add_argument("--rates", type=float, nargs="*", default=[100, 500, 2000],
                        help="arrival rates in rows per second")
    parser.add_argument("--rate-seconds", type=float, default=8.0)
    parser.add_argument("--stall-seconds", type=float, default=1.0)
    args = parser.parse_args()

    models = load_models(args.models)
    loaded = load_raw(args.input)
    df = loaded.dataframe
    dataset = build_dataset(df)
    splits = chronological_split(*dataset.clean())
    periods = {"validation": splits.validation.X.index, "test": splits.test.X.index}
    if args.max_rows:
        periods = {name: index[: args.max_rows] for name, index in periods.items()}

    rows = []
    # One thread: single-row prediction gains nothing from a thread pool.
    with threadpool_limits(limits=1):
        for name, model in models.items():
            engine = ReplayEngine(sklearn_predictor(model))
            engine.predict(np.zeros(len(FEATURE_NAMES)))  # warm up outside timing
            for split, index in periods.items():
                print(f"{name} {split}: unthrottled...", flush=True)
                result = engine.run(reader_for(df, index), to_minute(index[0]),
                                    to_minute(index[-1]), collect=True)
                rows.append({"model": name, "split": split, "mode": "unthrottled",
                             **result.metrics(),
                             "max_batch_difference_kw": check_parity(model, dataset.features, result)})
            index = periods["validation"]
            for rate in args.rates:
                print(f"{name} validation: {rate:g} rows/s...", flush=True)
                count = int(rate * args.rate_seconds)
                part = index[:count]
                reader = reader_for(df, part)
                result = engine.run(reader, to_minute(part[0]), to_minute(part[-1]), rate=rate,
                                    stall_at=len(reader) // 4, stall_seconds=args.stall_seconds)
                rows.append({"model": name, "split": "validation", "mode": "paced",
                             "target_rows_s": rate, "speed_x_real_time": rate * 60,
                             "stall_s": args.stall_seconds, **result.metrics()})

    metrics = pd.DataFrame(rows)
    tables, docs = args.root / "results/tables", args.root / "docs"
    tables.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(tables / "streaming_metrics.csv", index=False)

    hardware = "\n".join(f"- {k}: {v}" for k, v in {
        "Platform": platform.platform(),
        "Processor": platform.processor() or "not reported",
        "CPUs (physical / logical)": f"{psutil.cpu_count(logical=False)} / {os.cpu_count()}",
        "RAM (GB)": round(psutil.virtual_memory().total / 1024**3, 1),
        "Python": platform.python_version(),
        "scikit-learn / numpy / pandas": f"{sklearn.__version__} / {np.__version__} / {pd.__version__}",
        "Prediction threads": 1,
        "Raw SHA-256": loaded.sha256,
    }.items())
    full = metrics[metrics["mode"] == "unthrottled"]
    paced = metrics[metrics["mode"] == "paced"]
    scope = f"first {args.max_rows:,} prediction rows of each split" if args.max_rows else "full splits"
    report = f"""# Streaming benchmark

**This is a simulation:** historical data replayed from memory. The real source
produces 1 row per minute, so every faster rate is simulated. No network, disk
ingestion or sensor delay is included. No drift detection or routing.

## Hardware and software

{hardware}

## Unthrottled replay ({scope})

{table(full[["model", "split", "rows", "resolved", "skipped_incomplete", "unresolved_missing",
             "unresolved_end", "mae_kw", "rmse_kw"]])}

{table(full[["model", "split", "throughput_rows_s", "latency_median_ms", "latency_p95_ms",
             "peak_rss_mb", "max_queue_depth", "max_batch_difference_kw"]])}

## Paced replay with a {args.stall_seconds:g} s simulated delay (validation)

{table(paced[["model", "target_rows_s", "speed_x_real_time", "rows", "throughput_rows_s",
              "latency_median_ms", "latency_p95_ms", "max_backlog_rows", "recovery_s"]]) if len(paced) else "Not run."}

## Definitions

- Latency: state update, resolving, feature building and prediction for one row.
- Throughput: rows divided by elapsed time. In paced runs it cannot usefully exceed the target.
- Queue depth: predictions awaiting their target (at most {HORIZON_MINUTES}).
- Backlog: rows arrived but not yet started.
- Recovery: time from the end of the delay until backlog is first zero. A dash in
  `recovery_s` means it did not recover before the run ended.
- Peak memory: sampled process RSS, including the loaded dataset and libraries.
  It is not the memory a deployed model would need.
- Errors cover predictions whose target arrived. They include rows without a
  `t-1440` value, so they differ slightly from the baseline report.
"""
    (docs / "streaming_report.md").write_text(report, encoding="utf-8")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
