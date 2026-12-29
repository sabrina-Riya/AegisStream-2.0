"""Run E1-E5, ablations and controlled disturbances from the YAML configs.

    python -m scripts.run_experiments                       # final: test split
    python -m scripts.run_experiments --split validation --max-rows 20000   # trial

Trial or limited runs are written under results/partial and docs/partial, so
they cannot overwrite final results.
"""

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from scripts.run_drift_analysis import compare
from src.data.loader import load_raw
from src.evaluation import experiments as X
from src.evaluation import metrics as M
from src.evaluation.config import load_config
from src.evaluation.disturbances import apply_disturbance
from src.monitoring.drift_detector import AdaptiveWindow, PageHinkley

NATURAL, SYNTHETIC = "natural_historical", "synthetically_disturbed"


def run_all(context, split, max_rows=None, benchmark=True, log=print):
    """Return (natural, ablation, disturbance) tables and the logs."""
    config = context.config
    _, period = context.periods(split)
    if max_rows:
        period = period[:max_rows]
    cache, logs = {}, {}

    def calibrator_for(spec):
        return context.calibration_scores(spec, split) if spec.uncertainty else None

    def natural_run(spec):
        if spec.key not in cache:
            cache[spec.key] = X.simulate(context, spec, context.df, period, calibrator_for(spec),
                                         live=config.streaming["inference"] == "live")
        return cache[spec.key]

    def tables(section):
        rows = []
        for name, spec in config.specs(section).items():
            log(f"{section} {name}...")
            run = natural_run(spec)
            logs[f"{section}_{name}"] = run
            rows.append({"experiment": name, "data_kind": NATURAL, "split": split,
                         **X.accuracy_row(context, spec, run, period)})
        return rows

    natural = tables("experiments")
    if benchmark:
        for row, (name, spec) in zip(natural, config.specs("experiments").items()):
            log(f"timing {name}...")
            row.update(X.performance_row(context, spec, period, calibrator_for(spec)))
    ablation = tables("ablations")

    settings = config.experiments["disturbances"]
    onset = period[int(len(period) * settings["onset_fraction"])]
    clean = context.df.set_index("timestamp")["Global_active_power"]
    data = context.period_data(context.df, period)
    disturbed_rows = []
    for number, (scenario, parameters) in enumerate(settings["scenarios"].items()):
        changed = apply_disturbance(data, onset, parameters, settings["seed"] + number,
                                    context.training_std)
        for name in settings["run_experiments"]:
            log(f"disturbance {scenario} {name}...")
            spec = config.specs("experiments")[name]
            baseline = natural_run(spec)
            run = X.simulate(context, spec, changed, period, calibrator_for(spec),
                             live=config.streaming["inference"] == "live")
            records = run["records"]
            after = records[records["timestamp"] >= onset]
            truth = clean.reindex(after["timestamp"] + X.HORIZON).to_numpy()
            reference = baseline["records"].set_index("timestamp")
            same = reference.reindex(after["timestamp"])
            row = {"scenario": scenario, "experiment": name, "data_kind": SYNTHETIC,
                   "split": split, "onset": onset,
                   **X.accuracy_row(context, spec, run, period)}
            observed = M.point_errors(after["actual"], after["predicted"])
            against_clean = M.point_errors(truth, after["predicted"])
            row.update({
                "after_onset_scored": observed["scored"],
                "after_onset_mae_vs_disturbed_kw": observed["mae_kw"],
                "after_onset_mae_vs_clean_kw": against_clean["mae_kw"],
                "natural_same_rows_mae_kw": M.point_errors(same["actual"],
                                                           same["predicted"])["mae_kw"],
            })
            if spec.uncertainty:
                late = run["intervals"][run["intervals"]["timestamp"] >= onset]
                row["aci_coverage_after_onset"] = M.interval_summary(late, "aci")["aci_coverage"]
            if spec.input_monitor or spec.error_monitor:
                row.update(M.detection(run["alerts"], baseline["alerts"], onset,
                                       settings["detection_window_minutes"]))
            disturbed_rows.append(row)
    return pd.DataFrame(natural), pd.DataFrame(ablation), pd.DataFrame(disturbed_rows), logs


def detector_benchmark(config):
    """Labelled SYNTHETIC change points: the only source of false-alarm rates."""
    detectors = {"page_hinkley": lambda: PageHinkley(config.page_hinkley),
                 "adwin_style": lambda: AdaptiveWindow(config.adwin)}
    out = compare(config.experiments["detector_benchmark"]["seeds"], detectors=detectors)
    out["data"] = "synthetic_signal"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", default="configs")
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args()

    config = load_config(args.configs)
    loaded = load_raw(config.data["dataset_path"])
    if loaded.sha256 != config.data["expected_sha256"]:
        raise SystemExit(f"Dataset hash {loaded.sha256} differs from configs/data.yaml")

    partial = args.split != "test" or args.max_rows is not None or args.skip_timing
    results = Path("results/partial" if partial else "results")
    tables, logs_folder = results / "tables", results / "logs"
    tables.mkdir(parents=True, exist_ok=True)
    logs_folder.mkdir(parents=True, exist_ok=True)
    (tables / "run_manifest.json").unlink(missing_ok=True)  # written only on success

    with threadpool_limits(limits=config.streaming["threads"]):
        print("Training models with fixed hyperparameters...", flush=True)
        context = X.Context(loaded.dataframe, config)
        natural, ablation, disturbed, logs = run_all(
            context, args.split, args.max_rows, not args.skip_timing,
            lambda m: print(m, flush=True))
    print("Synthetic detector benchmark...", flush=True)

    natural.to_csv(tables / "final_experiments_natural.csv", index=False)
    ablation.to_csv(tables / "ablation_results.csv", index=False)
    disturbed.to_csv(tables / "final_experiments_disturbances.csv", index=False)
    detector_benchmark(config).to_csv(tables / "detector_benchmark.csv", index=False)
    for name, run in logs.items():
        run["alerts"].to_csv(logs_folder / f"{name}_alerts.csv", index=False)
        if run["decisions"] is not None:
            run["decisions"].to_csv(logs_folder / f"{name}_decisions.csv", index=False)

    splits = context.splits
    manifest = {
        "partial_run": partial, "split": args.split, "max_rows": args.max_rows,
        "raw_sha256": loaded.sha256, "config_sha256": config.digest,
        "splits": splits.summary().astype(str).to_dict(orient="records"),
        "research_questions": config.experiments["research_questions"],
        "conformal": config.experiments["conformal"],
        "policy": asdict(config.policy(context.typical_mae)),
        "inference": config.streaming["inference"],
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "pandas": pd.__version__,
                        "scikit_learn": sklearn.__version__},
    }
    (tables / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done. Tables in {tables}")


if __name__ == "__main__":
    main()
