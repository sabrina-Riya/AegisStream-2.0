"""Load the YAML files. Unknown or missing settings are errors."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.features.feature_builder import HISTORY_MINUTES
from src.features.target_builder import HORIZON_MINUTES
from src.monitoring.alert_manager import AlertConfig
from src.monitoring.drift_detector import AdwinConfig, PageHinkleyConfig
from src.monitoring.error_monitor import ErrorMonitorConfig
from src.monitoring.input_monitor import InputMonitorConfig
from src.routing.switching_policy import SwitchingPolicyConfig
from src.uncertainty.adaptive_conformal import ACIConfig
from src.uncertainty.split_conformal import SplitConformalConfig

FILES = ("data", "model", "streaming", "monitoring", "routing", "experiments")


@dataclass(frozen=True)
class SystemSpec:
    model: str
    input_monitor: bool
    error_monitor: bool
    uncertainty: bool
    label: str = ""

    def __post_init__(self):
        if self.model not in ("fast", "robust", "router"):
            raise ValueError(f"unknown model: {self.model}")

    @property
    def key(self):
        return (self.model, self.input_monitor, self.error_monitor, self.uncertainty)


def _keys(mapping, expected, name):
    if set(mapping) != set(expected):
        raise ValueError(f"{name}: expected keys {sorted(expected)}, got {sorted(mapping)}")
    return mapping


@dataclass(frozen=True)
class Config:
    data: dict
    model: dict
    streaming: dict
    monitoring: dict
    routing: dict
    experiments: dict
    digest: str  # SHA-256 over the six files

    def specs(self, section):
        return {name: SystemSpec(**value) for name, value in self.experiments[section].items()}

    @property
    def alerts(self):
        return AlertConfig(**self.monitoring["alerts"])

    @property
    def input_monitor(self):
        return InputMonitorConfig(**self.monitoring["input_monitor"])

    @property
    def error_monitor(self):
        return ErrorMonitorConfig(**self.monitoring["error_monitor"])

    @property
    def page_hinkley(self):
        return PageHinkleyConfig(**self.monitoring["page_hinkley"])

    @property
    def adwin(self):
        return AdwinConfig(**self.monitoring["adwin_style"])

    def policy(self, typical_mae):
        values = dict(self.routing)
        if values["switch_back_mae_threshold"] is None:
            values["switch_back_mae_threshold"] = typical_mae
        return SwitchingPolicyConfig(**values)

    @property
    def split_conformal(self):
        return SplitConformalConfig(alpha=self.experiments["conformal"]["alpha"],
                                    purge_minutes=self.data["purge_minutes"])

    @property
    def aci(self):
        return ACIConfig(**self.experiments["conformal"])


def load_config(folder="configs"):
    digest, parts = hashlib.sha256(), {}
    for name in FILES:
        raw = (Path(folder) / f"{name}.yaml").read_bytes()
        digest.update(raw.replace(b"\r\n", b"\n"))  # same digest on Windows and Linux
        parts[name] = yaml.safe_load(raw.decode("utf-8"))
    data = _keys(parts["data"], ("dataset_path", "expected_sha256", "horizon_minutes",
                                 "window_minutes", "train_fraction", "validation_fraction",
                                 "test_fraction", "purge_minutes"), "data.yaml")
    if (data["horizon_minutes"], data["window_minutes"]) != (HORIZON_MINUTES, HISTORY_MINUTES):
        raise ValueError(f"the feature code supports only horizon {HORIZON_MINUTES} "
                         f"and window {HISTORY_MINUTES}")
    total = data["train_fraction"] + data["validation_fraction"] + data["test_fraction"]
    if abs(total - 1) > 1e-9:
        raise ValueError("split fractions must sum to 1")
    _keys(parts["model"], ("fast_net", "robust_net"), "model.yaml")
    _keys(parts["streaming"], ("inference", "threads", "max_queue_depth", "benchmark_rows",
                               "paced_rate_rows_per_s", "stall_seconds"), "streaming.yaml")
    if parts["streaming"]["inference"] not in ("precomputed", "live"):
        raise ValueError("inference must be precomputed or live")
    unknown = set(parts["monitoring"]["error_detectors"]) - {"page_hinkley", "adwin_style"}
    if unknown:
        raise ValueError(f"unknown detectors: {unknown}")
    config = Config(**parts, digest=digest.hexdigest())
    # Build every typed object once so that bad values fail at load time.
    config.alerts, config.input_monitor, config.error_monitor, config.page_hinkley
    config.adwin, config.policy(0.0), config.split_conformal, config.aci
    config.specs("experiments"), config.specs("ablations")
    return config
