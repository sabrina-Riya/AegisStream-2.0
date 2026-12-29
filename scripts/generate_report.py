"""Build docs/experimental_report.md from the result CSVs, and nothing else.

    python -m scripts.generate_report            # final results
    python -m scripts.generate_report --partial  # trial results
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

NEEDED = ("final_experiments_natural.csv", "final_experiments_disturbances.csv",
          "ablation_results.csv", "detector_benchmark.csv", "run_manifest.json")


def cell(value):
    if isinstance(value, (float, np.floating)):
        return "-" if np.isnan(value) else f"{value:,.4g}"
    return str(value)


def table(frame, columns):
    columns = [c for c in columns if c in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(map(cell, row)) + " |"
              for row in frame[columns].itertuples(index=False)]
    return "\n".join(lines)


def compare(a, b, name_a, name_b, column, unit):
    """One measured sentence; no judgement about significance."""
    x, y = a[column], b[column]
    if pd.isna(x) or pd.isna(y):
        return f"`{column}` was not measured for both {name_a} and {name_b}."
    if np.isclose(x, y, rtol=0, atol=1e-12):
        return f"{name_a} and {name_b} had the same `{column}` ({cell(float(x))} {unit})."
    word = "lower" if x < y else "higher"
    return (f"{name_a} had {word} `{column}` than {name_b}: {cell(float(x))} against "
            f"{cell(float(y))} {unit}.")


def build(tables):
    missing = [n for n in NEEDED if not (tables / n).is_file()]
    if missing:
        raise SystemExit(f"Missing in {tables}: {missing}. Run scripts.run_experiments first.")
    natural = pd.read_csv(tables / NEEDED[0])
    disturbed = pd.read_csv(tables / NEEDED[1])
    ablation = pd.read_csv(tables / NEEDED[2])
    detectors = pd.read_csv(tables / NEEDED[3])
    manifest = json.loads((tables / NEEDED[4]).read_text(encoding="utf-8"))
    questions = manifest["research_questions"]
    e = natural.set_index("experiment")
    lines = lambda items: "\n".join(f"- {i}" for i in items)

    rq1 = [compare(e.loc["E2"], e.loc["E1"], "RobustNet (E2)", "FastNet (E1)", c, u)
           for c, u in (("mae_kw", "kW"), ("rmse_kw", "kW"), ("latency_median_ms", "ms"),
                        ("model_kb", "KB"))]
    rq2 = [f"E3 raised {int(e.loc['E3', 'input_alerts'])} input alerts and "
           f"{int(e.loc['E3', 'error_alerts'])} error alerts on natural data. There are no labelled "
           "change points there, so their correctness is unknown.",
           compare(e.loc["E3"], e.loc["E1"], "E3 (monitored)", "E1", "latency_median_ms", "ms")]
    rq3 = [compare(e.loc["E4"], e.loc[o], "Routing (E4)", n, "mae_kw", "kW")
           for o, n in (("E1", "FastNet only"), ("E2", "RobustNet only"))]
    rq3.append(f"E4 made {int(e.loc['E4', 'probes'])} probes and {int(e.loc['E4', 'switches'])} "
               f"switches; RobustNet was called on {e.loc['E4', 'robust_call_fraction']:.2%} "
               "of predictions.")
    nominal = 1 - manifest["conformal"]["alpha"]
    rq4 = []
    for method, name in (("split", "Split conformal"), ("aci", "ACI")):
        row = e.loc["E5"]
        rq4.append(f"{name} covered {row[f'{method}_coverage']:.2%} against {nominal:.0%} nominal, "
                   f"mean finite width {row[f'{method}_mean_width_kw']:.3f} kW, "
                   f"{row[f'{method}_infinite_fraction']:.2%} infinite intervals, lowest 24-hour "
                   f"coverage {row[f'{method}_rolling_day_coverage_min']:.2%}.")

    warning = ("\n> **PARTIAL TRIAL RUN. These are not final results.**\n"
               if manifest["partial_run"] else "")
    return f"""# AegisStream experimental report
{warning}
Generated from the CSV files in `{tables.as_posix()}`. Split evaluated: **{manifest['split']}**.
Raw SHA-256 `{manifest['raw_sha256']}`; config digest `{manifest['config_sha256']}`.
Historical replay is a simulation. No significance tests were run.

## RQ1. {questions['RQ1']}

{lines(rq1)}

## RQ2. {questions['RQ2']}

{lines(rq2)}

Labelled **synthetic signals** (not the household data):

{table(detectors, ["scenario", "detector", "runs", "false_alarms_per_run", "missed_changes",
                   "median_delay_steps", "mean_ms_per_step"])}

## RQ3. {questions['RQ3']}

{lines(rq3)}

## RQ4. {questions['RQ4']}

{lines(rq4)}

Coverage is observed, not guaranteed: these errors are not exchangeable.

## Natural historical results (E1-E5)

{table(natural, ["experiment", "predictions", "scored", "mae_kw", "rmse_kw", "input_alerts",
                 "error_alerts", "probes", "switches", "switches_per_30_days"])}

{table(natural, ["experiment", "latency_median_ms", "latency_p95_ms", "throughput_rows_s",
                 "peak_rss_mb", "model_kb", "max_queue_depth", "max_backlog_rows",
                 "recovery_s"])}

Timing uses live model calls on the first rows only. A dash in `recovery_s` means no
recovery was observed. Peak memory includes the loaded dataset.

## Ablations (natural data)

{table(ablation, ["experiment", "mae_kw", "rmse_kw", "input_alerts", "error_alerts",
                  "switches", "robust_call_fraction", "aci_coverage", "aci_mean_width_kw"])}

The input monitor only logs, so removing it cannot change predictions.

## Controlled disturbances (SYNTHETIC, not historical observations)

{table(disturbed, ["scenario", "experiment", "after_onset_scored",
                   "after_onset_mae_vs_clean_kw", "after_onset_mae_vs_disturbed_kw",
                   "natural_same_rows_mae_kw", "aci_coverage_after_onset"])}

{table(disturbed, ["scenario", "experiment", "input_drift_delay_min", "input_drift_missed",
                   "error_drift_delay_min", "error_drift_missed", "alerts_before_onset"])}

Delay is from the injected onset to the first alert that the undisturbed run did not
raise. `aci_coverage_after_onset` is measured against the disturbed values.
Missing values mainly remove predictions (see `after_onset_scored`): a prediction is
made only when its inputs are complete.
For step and drift, the disturbed series is the scenario's truth; for missing values
and noise (sensor faults), the clean series is.

## Limitations

- One household, one test period without December to March.
- Exploration in earlier steps covered the whole dataset, including test.
- Model hyperparameters were chosen on validation; routing and monitor settings are untuned.
- Disturbance sizes are chosen for stress testing, not estimated from real faults.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    tables = Path("results/partial/tables" if args.partial else "results/tables")
    docs = Path("docs/partial" if args.partial else "docs")
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "experimental_report.md").write_text(build(tables), encoding="utf-8")
    log = docs / "research_log.md"
    if not log.exists():  # never overwrite the researcher's notes
        log.write_text(f"# Research log\n\n## {date.today()}\n\n- Log created.\n\n"
                       "Record: question, change made, data split used, result file, decision.\n",
                       encoding="utf-8")
    print(f"Report: {docs / 'experimental_report.md'}")


if __name__ == "__main__":
    main()
