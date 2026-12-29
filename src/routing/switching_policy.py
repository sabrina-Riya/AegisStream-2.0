"""Thresholds and the pure decision rules. MAE values are in kW."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SwitchingPolicyConfig:
    probe_window: int = 240  # most recent paired errors compared; a probe ends here
    min_resolved_samples: int = 120
    min_mae_improvement: float = 0.02  # RobustNet must be this much better to take over
    switch_back_margin: float = 0.005  # return once its advantage is this small
    switch_back_mae_threshold: float | None = None  # or FastNet's MAE is this low
    cooldown_minutes: int = 720  # between switches, and between probes
    error_alert_lookback_minutes: int = 60

    def __post_init__(self):
        if not 0 < self.min_resolved_samples <= self.probe_window:
            raise ValueError("need 0 < min_resolved_samples <= probe_window")
        if not self.switch_back_margin < self.min_mae_improvement:
            raise ValueError("hysteresis needs switch_back_margin < min_mae_improvement")
        if self.cooldown_minutes < 0 or self.error_alert_lookback_minutes < 0:
            raise ValueError("times cannot be negative")


def should_use_robust(config, samples, fast_mae, robust_mae):
    return (samples >= config.min_resolved_samples
            and fast_mae - robust_mae >= config.min_mae_improvement)


def switch_back_reason(config, samples, fast_mae, robust_mae):
    """Why to return to FastNet, or None to stay on RobustNet."""
    if samples < config.min_resolved_samples:
        return None
    if fast_mae - robust_mae <= config.switch_back_margin:
        return "robust_advantage_gone"
    limit = config.switch_back_mae_threshold
    if limit is not None and fast_mae <= limit:
        return "fast_mae_recovered"
    return None
