# Routing validation report

Validation only; the test period is not used. Historical replay is a simulation.

Period: 2009-09-13 19:46:00 to 2010-04-18 21:19:00.
Raw SHA-256: `4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7`

## Comparison

| configuration | resolved | mae_kw | rmse_kw | fast_calls | robust_calls |
|---|---|---|---|---|---|
| fastnet_only | 306717 | 0.3876 | 0.6797 | 306758 | 0 |
| robustnet_only | 306717 | 0.3476 | 0.6087 | 0 | 306758 |
| adaptive_router | 306717 | 0.3876 | 0.6797 | 306758 | 254 |

| configuration | inference_seconds | inference_ms_per_prediction | step_median_ms | step_p95_ms | switches | probes |
|---|---|---|---|---|---|---|
| fastnet_only | 288.2 | 0.9394 | 0.923 | 1.516 | 0 | 0 |
| robustnet_only | 1,107 | 3.61 | 3.629 | 4.239 | 0 | 0 |
| adaptive_router | 315.7 | 1.029 | 0.9918 | 2.09 | 0 | 1 |

## Decisions

| event | reason | count |
|---|---|---|
| probe_end | insufficient_improvement | 1 |
| probe_start | error_drift_alert | 1 |

The full log is in `results/logs/routing_decisions.csv`.

## Alerts seen by the router

| drift_type | monitor | alerts |
|---|---|---|
| error_drift | page_hinkley | 1 |
| input_drift | input_monitor | 64 |

Input alerts are context only. They cannot start a probe or a switch.

## Settings (fixed before this run, not tuned)

- probe_window: 240
- min_resolved_samples: 120
- min_mae_improvement: 0.02
- switch_back_margin: 0.005
- switch_back_mae_threshold: 0.3768875956829135
- cooldown_minutes: 720
- error_alert_lookback_minutes: 60
- fast_mae_trigger: 0.7734785395613827

## How to read this

- The router only compares the two models after an error trigger. A steady
  RobustNet advantage that raises no trigger is not picked up, by design.
- Adaptive inference time includes both models while probing or on RobustNet.
- Step latency includes monitoring for the router but not for the single-model runs.
- One period and one setting: this does not show the settings are good in general.
- Probes re-check the threshold on every new pair, which favours chance passes.
