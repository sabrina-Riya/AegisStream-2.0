"""Config and experiment tests on small generated data, not the UCI file."""

import json
import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import generate_report
from scripts.run_experiments import NATURAL, SYNTHETIC, detector_benchmark, run_all
from src.data import schema
from src.evaluation import experiments as X
from src.evaluation import metrics as M
from src.evaluation.config import FILES, load_config
from src.evaluation.disturbances import apply_disturbance


def small_config():
    base = load_config("configs")
    monitoring = {**base.monitoring,
                  "input_monitor": {**base.monitoring["input_monitor"], "window_minutes": 200,
                                    "stride_minutes": 20},
                  "error_monitor": {**base.monitoring["error_monitor"], "window_minutes": 100,
                                    "stride_minutes": 10, "detector_block": 10}}
    model = {**base.model, "robust_net": {**base.model["robust_net"], "max_iter": 10}}
    routing = {**base.routing, "probe_window": 60, "min_resolved_samples": 30,
               "cooldown_minutes": 60}
    streaming = {**base.streaming, "benchmark_rows": 100, "stall_seconds": 0.05,
                 "paced_rate_rows_per_s": 200}
    experiments = {**base.experiments, "detector_benchmark": {"seeds": 1}}
    return replace(base, monitoring=monitoring, model=model, routing=routing,
                   streaming=streaming, experiments=experiments)


def frame(rows=6000):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"timestamp": pd.date_range("2007-01-01", periods=rows, freq="min")})
    wave = 1 + np.sin(np.arange(rows) / 50)
    for name in schema.MEASUREMENT_COLUMNS:
        df[name] = wave + rng.random(rows)
    df["Voltage"] += 240
    return df


@pytest.fixture(scope="module")
def outputs():
    df = frame()
    context = X.Context(df.copy(), small_config())
    return df, context, run_all(context, "test", benchmark=False, log=lambda m: None)


def test_repository_configs_load_and_hold_the_selected_values():
    config = load_config("configs")
    assert config.model["fast_net"]["alpha"] == 0.01
    assert config.model["robust_net"]["max_leaf_nodes"] == 63
    assert config.data["purge_minutes"] == 75 and len(config.data["expected_sha256"]) == 64
    assert list(config.specs("experiments")) == ["E1", "E2", "E3", "E4", "E5"]
    assert config.aci.alpha == 0.10 and config.aci.gamma == 0.005


@pytest.mark.parametrize("name, key, value", [
    ("data", "horizon_minutes", 30), ("data", "train_fraction", 0.9),
    ("routing", "switch_back_margin", 1.0), ("streaming", "typo", 1)])
def test_bad_config_is_rejected(tmp_path, name, key, value):
    for file in FILES:
        shutil.copy(f"configs/{file}.yaml", tmp_path)
    path = tmp_path / f"{name}.yaml"
    content = yaml.safe_load(path.read_text())
    content[key] = value
    path.write_text(yaml.safe_dump(content))
    with pytest.raises((ValueError, TypeError)):
        load_config(tmp_path)


def test_metric_calculations():
    out = M.point_errors([1, 2, np.nan], [2, 0, 5])
    assert out == {"scored": 2, "mae_kw": 1.5, "rmse_kw": pytest.approx(2.5**0.5)}
    onset = pd.Timestamp("2007-01-02")
    alert = lambda t, kind: {"timestamp": t, "drift_type": kind, "monitor": "m", "signal": "s"}
    natural = pd.DataFrame([alert(onset + pd.Timedelta("5min"), "input_drift")])
    run = pd.DataFrame([alert(onset + pd.Timedelta("5min"), "input_drift"),
                        alert(onset + pd.Timedelta("30min"), "input_drift")])
    out = M.detection(run, natural, onset, 60)
    assert out["input_drift_delay_min"] == 30 and not out["input_drift_missed"]
    assert out["error_drift_missed"] and np.isnan(out["error_drift_delay_min"])
    assert M.switching_frequency(2, onset, onset + pd.Timedelta("60D")) == 1.0


@pytest.mark.parametrize("name", ["missing_values", "sensor_noise", "step_shift",
                                  "gradual_drift"])
def test_disturbances_change_only_a_copy_after_onset(name):
    df = frame(3000)
    original = df.copy(deep=True)
    spec = load_config("configs").experiments["disturbances"]["scenarios"][name]
    onset = df["timestamp"][1500]
    std = df[list(schema.MEASUREMENT_COLUMNS)].std().to_dict()
    changed = apply_disturbance(df, onset, spec, 0, std)
    pd.testing.assert_frame_equal(df, original)
    pd.testing.assert_frame_equal(changed.iloc[:1500], original.iloc[:1500])
    assert not changed.iloc[1500:].equals(original.iloc[1500:])
    pd.testing.assert_frame_equal(changed, apply_disturbance(df, onset, spec, 0, std))


def test_natural_and_disturbed_results_are_separate(outputs):
    df, context, (natural, ablation, disturbed, _) = outputs
    pd.testing.assert_frame_equal(context.df, df)
    assert set(natural["data_kind"]) == set(ablation["data_kind"]) == {NATURAL}
    assert set(disturbed["data_kind"]) == {SYNTHETIC} and "scenario" not in natural
    assert len(natural) == 5 and len(ablation) == 5 and len(disturbed) == 12
    assert disturbed.loc[disturbed["experiment"] == "E5", "aci_coverage_after_onset"].notna().all()


def test_monitoring_and_routing_ablations_are_consistent(outputs):
    _, _, (natural, ablation, disturbed, _) = outputs
    e, a = natural.set_index("experiment"), ablation.set_index("experiment")
    assert e.loc["E1", "mae_kw"] == e.loc["E3", "mae_kw"]  # monitors only observe
    assert e.loc["E4", "mae_kw"] == e.loc["E5", "mae_kw"]  # intervals only observe
    assert a.loc["full_system", "mae_kw"] == a.loc["without_input_monitor", "mae_kw"]
    assert a.loc["without_error_monitor", "probes"] == 0
    assert (disturbed["alerts_before_onset"].dropna() >= 0).all()


def test_runs_are_reproducible(outputs):
    df, _, first = outputs
    second = run_all(X.Context(df.copy(), small_config()), "test", benchmark=False,
                     log=lambda m: None)
    for one, two in zip(first[:3], second[:3]):
        pd.testing.assert_frame_equal(one, two)


@pytest.mark.parametrize("name", ["E1", "E2", "E3", "E4", "E5"])
def test_no_leakage_from_later_test_rows(outputs, name):
    df, context, (*_, logs) = outputs
    test = context.splits.test.X.index
    cut = test[len(test) // 2]
    changed = df.copy()
    changed.loc[changed["timestamp"] > cut, list(schema.MEASUREMENT_COLUMNS)] += 50
    other = X.Context(changed, context.config)
    spec = context.config.specs("experiments")[name]
    calibrator = other.calibration_scores(spec, "test") if spec.uncertainty else None
    after = X.simulate(other, spec, changed, test, calibrator)
    before = logs[f"experiments_{name}"]
    resolved = lambda r, key: r[key][r[key]["timestamp"] <= cut - X.HORIZON].reset_index(drop=True)
    pd.testing.assert_frame_equal(resolved(after, "records")[["timestamp", "predicted"]],
                                  resolved(before, "records")[["timestamp", "predicted"]])
    early = lambda r: r["alerts"][r["alerts"]["timestamp"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(early(after), early(before))
    if spec.uncertainty:
        pd.testing.assert_frame_equal(resolved(after, "intervals"), resolved(before, "intervals"))


def test_timing_and_report_from_tables(outputs, tmp_path):
    _, context, (natural, ablation, disturbed, _) = outputs
    _, period = context.periods("test")
    specs = context.config.specs("experiments")
    timing = [X.performance_row(
        context, s, period, context.calibration_scores(s, "test") if s.uncertainty else None)
        for s in specs.values()]
    natural = pd.concat([natural, pd.DataFrame(timing)], axis=1)
    with pytest.raises(SystemExit):
        generate_report.build(tmp_path)
    natural.to_csv(tmp_path / "final_experiments_natural.csv", index=False)
    disturbed.to_csv(tmp_path / "final_experiments_disturbances.csv", index=False)
    ablation.to_csv(tmp_path / "ablation_results.csv", index=False)
    detector_benchmark(context.config).to_csv(tmp_path / "detector_benchmark.csv", index=False)
    (tmp_path / "run_manifest.json").write_text(json.dumps({
        "partial_run": True, "split": "test", "raw_sha256": "x", "config_sha256": "y",
        "conformal": {"alpha": 0.1},
        "research_questions": context.config.experiments["research_questions"]}))
    report = generate_report.build(tmp_path)
    assert "PARTIAL TRIAL RUN" in report and "SYNTHETIC" in report
    assert all(f"## RQ{i}." in report for i in range(1, 5))
