"""Train, tune and evaluate the four baselines.

Run from the project root:  python -m scripts.train_baselines
"""

import argparse
import json
import os
import pickle
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src.data.loader import load_raw
from src.data.splitter import PURGE_MINUTES, chronological_split
from src.features.target_builder import build_dataset
from src.models import baselines as B


def table(frame):
    def cell(value):
        return f"{value:,.4f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def run(input_path, root):
    loaded = load_raw(input_path)
    dataset = build_dataset(loaded.dataframe)
    splits = chronological_split(*dataset.clean())
    seasonal = B.seasonal_values(loaded.dataframe, dataset.features.index)

    # Training keeps every row; validation and test keep rows all models can predict.
    validation, validation_seasonal = B.comparable_rows(splits.validation, seasonal)
    test, test_seasonal = B.comparable_rows(splits.test, seasonal)

    print("Tuning on validation...", flush=True)
    models = B.tune_all(splits.train, validation)

    print("Choices fixed. Evaluating test...", flush=True)
    rows, predictions = [], pd.DataFrame({"actual_kw": test.y})
    for name, (model, info) in models.items():
        X_validation = B.model_input(name, validation, validation_seasonal)
        X_test = B.model_input(name, test, test_seasonal)
        predictions[name] = model.predict(X_test)
        row = {"model": name}
        for label, part, X in (("validation", validation, X_validation), ("test", test, X_test)):
            score = B.errors(part.y, model.predict(X))
            row.update({f"{label}_{key}": value for key, value in score.items()})
        row["train_seconds"] = info["train_seconds"]
        row.update(B.measure_latency(model, X_test))
        row["model_kb"] = B.serialized_bytes(model) / 1024
        rows.append(row)
    metrics = pd.DataFrame(rows)

    tables, outputs = root / "results/tables", root / "results/predictions"
    stored, docs = root / "results/models", root / "docs"
    for folder in (tables, outputs, stored, docs):
        folder.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(tables / "baseline_metrics.csv", index=False)
    predictions.to_csv(outputs / "baseline_test_predictions.csv", index_label="timestamp")
    for name, (model, _) in models.items():
        (stored / f"{name}.pkl").write_bytes(pickle.dumps(model))

    counts = {
        "train": len(splits.train.X),
        "validation": len(validation.X),
        "validation_excluded_no_t_minus_1440": len(splits.validation.X) - len(validation.X),
        "test": len(test.X),
        "test_excluded_no_t_minus_1440": len(splits.test.X) - len(test.X),
    }
    environment = {
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
        "platform": platform.platform(), "logical_cpus": os.cpu_count(),
    }
    config = {
        "raw_sha256": loaded.sha256,
        "selection_metric": "validation RMSE",
        "purge_minutes": PURGE_MINUTES,
        "random_state": B.RANDOM_STATE,
        "features": list(splits.train.X.columns),
        "row_counts": counts,
        "environment": environment,
        "models": {name: info for name, (_, info) in models.items()},
    }
    (tables / "baseline_configs.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    accuracy = metrics[["model", "validation_mae_kw", "validation_rmse_kw", "test_mae_kw", "test_rmse_kw"]]
    cost = metrics[["model", "train_seconds", "single_row_ms_median", "single_row_ms_p95",
                    "batch_ms_median", "model_kb"]]
    selected = "\n".join(f"- `{n}`: {i['selected'] or 'no parameters'}" for n, (_, i) in models.items())
    report = f"""# Baseline report

Target: `Global_active_power` 15 minutes ahead. No model is selected here.

## Rows

""" + "\n".join(f"- {k}: {v:,}" for k, v in counts.items()) + f"""

## Accuracy (kW, lower is better)

{table(accuracy)}

## Cost

{table(cost)}

Batch size: {len(test.X):,} rows. Environment: {environment['platform']}, {environment['logical_cpus']} logical CPUs.

## Selected settings (validation RMSE)

{selected}

## How to read these numbers

- All models are scored on the same rows. Training uses every training row.
- Models are fitted on training data only and are not refitted on validation.
- Latency times `predict()` only, not feature construction. Timings depend on the machine.
- `model_kb` is the pickled size, including Ridge's scaler. It excludes libraries,
  runtime memory and history buffers (seasonal persistence needs 1,440 minutes).
- `train_seconds` is one fit of the selected setting, not the whole search.
- Seasonal persistence uses `t-1440`, which is 24 h 15 min before the target time.
- Validation scores are optimistic for tuned models, which were chosen on them.
- One test period from one household, without December to March.
"""
    (docs / "baseline_report.md").write_text(report, encoding="utf-8")
    print(accuracy.to_string(index=False))
    print(cost.to_string(index=False))
    print(counts)
    print({n: i["selected"] for n, (_, i) in models.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/household_power_consumption.txt")
    parser.add_argument("--root", default=".", type=Path, help="where results/ and docs/ go")
    args = parser.parse_args()
    run(args.input, args.root)


if __name__ == "__main__":
    main()
