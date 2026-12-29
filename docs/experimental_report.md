# AegisStream experimental report

Generated from the CSV files in `results/tables`. Split evaluated: **test**.
Raw SHA-256 `4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7`; config digest `823c6df45f3c6430d7222a764f978c5aa45d616e5377836cc27d84e68751702e`.
Historical replay is a simulation. No significance tests were run.

## RQ1. How do changing input patterns affect prediction performance?

- RobustNet (E2) had lower `mae_kw` than FastNet (E1): 0.3191 against 0.3589 kW.
- RobustNet (E2) had lower `rmse_kw` than FastNet (E1): 0.5336 against 0.5919 kW.
- RobustNet (E2) had higher `latency_median_ms` than FastNet (E1): 3.709 against 1.239 ms.
- RobustNet (E2) had higher `model_kb` than FastNet (E1): 2,122 against 2.236 KB.

## RQ2. Does monitoring prediction errors help identify model degradation?

- E3 raised 25 input alerts and 3 error alerts on natural data. There are no labelled change points there, so their correctness is unknown.
- E3 (monitored) had lower `latency_median_ms` than E1: 0.9789 against 1.239 ms.

Labelled **synthetic signals** (not the household data):

| scenario | detector | runs | false_alarms_per_run | missed_changes | median_delay_steps | mean_ms_per_step |
|---|---|---|---|---|---|---|
| stationary | page_hinkley | 20 | 0 | - | - | 0.0009388 |
| stationary | adwin_style | 20 | 0 | - | - | 0.009286 |
| sudden_shift | page_hinkley | 20 | 0 | 0 | 45.5 | 0.000766 |
| sudden_shift | adwin_style | 20 | 0 | 0 | 119 | 0.5558 |
| small_shift | page_hinkley | 20 | 0 | 0 | 228 | 0.001579 |
| small_shift | adwin_style | 20 | 0 | 0 | 769 | 0.01061 |
| gradual_shift | page_hinkley | 20 | 0 | 0 | 350.5 | 0.0007869 |
| gradual_shift | adwin_style | 20 | 0 | 0 | 589 | 0.007883 |
| variance_only | page_hinkley | 20 | 0 | 1 | 620 | 0.0008209 |
| variance_only | adwin_style | 20 | 0 | 20 | - | 0.008991 |
| correlated_stationary | page_hinkley | 20 | 29.45 | - | - | 0.0007675 |
| correlated_stationary | adwin_style | 20 | 0.15 | - | - | 0.008263 |
| correlated_sudden_shift | page_hinkley | 20 | 15.15 | 0 | 47.5 | 0.0007848 |
| correlated_sudden_shift | adwin_style | 20 | 0 | 0 | 194 | 0.008241 |

## RQ3. Does adaptive model routing improve performance compared with a fixed model?

- Routing (E4) had lower `mae_kw` than FastNet only: 0.3587 against 0.3589 kW.
- Routing (E4) had higher `mae_kw` than RobustNet only: 0.3587 against 0.3191 kW.
- E4 made 3 probes and 4 switches; RobustNet was called on 0.64% of predictions.

## RQ4. What is the trade-off between prediction coverage, accuracy and computational cost?

- Split conformal covered 92.52% against 90% nominal, mean finite width 2.057 kW, 0.00% infinite intervals, lowest 24-hour coverage 73.68%.
- ACI covered 90.00% against 90% nominal, mean finite width 1.873 kW, 1.19% infinite intervals, lowest 24-hour coverage 84.93%.

Coverage is observed, not guaranteed: these errors are not exchangeable.

## Natural historical results (E1-E5)

| experiment | predictions | scored | mae_kw | rmse_kw | input_alerts | error_alerts | probes | switches | switches_per_30_days |
|---|---|---|---|---|---|---|---|---|---|
| E1 | 306693 | 306658 | 0.3589 | 0.5919 | 0 | 0 | 0 | 0 | 0 |
| E2 | 306693 | 306658 | 0.3191 | 0.5336 | 0 | 0 | 0 | 0 | 0 |
| E3 | 306693 | 306658 | 0.3589 | 0.5919 | 25 | 3 | 0 | 0 | 0 |
| E4 | 306693 | 306658 | 0.3587 | 0.5916 | 25 | 3 | 3 | 4 | 0.5407 |
| E5 | 306693 | 306658 | 0.3587 | 0.5916 | 25 | 3 | 3 | 4 | 0.5407 |

| experiment | latency_median_ms | latency_p95_ms | throughput_rows_s | peak_rss_mb | model_kb | max_queue_depth | max_backlog_rows | recovery_s |
|---|---|---|---|---|---|---|---|---|
| E1 | 1.239 | 2.655 | 703.7 | 287.8 | 2.236 | 15 | 100 | 0.1653 |
| E2 | 3.709 | 5.628 | 251.5 | 272.9 | 2,122 | 15 | 100 | 0.6463 |
| E3 | 0.9789 | 1.516 | 880.4 | 273.9 | 2.236 | 15 | 100 | 0.1194 |
| E4 | 1.02 | 1.685 | 850.8 | 274 | 2,124 | 15 | 100 | 0.1157 |
| E5 | 1.028 | 1.795 | 832.9 | 278.8 | 2,124 | 15 | 100 | 0.1244 |

Timing uses live model calls on the first rows only. A dash in `recovery_s` means no
recovery was observed. Peak memory includes the loaded dataset.

## Ablations (natural data)

| experiment | mae_kw | rmse_kw | input_alerts | error_alerts | switches | robust_call_fraction | aci_coverage | aci_mean_width_kw |
|---|---|---|---|---|---|---|---|---|
| full_system | 0.3587 | 0.5916 | 25 | 3 | 4 | 0.006401 | 0.9 | 1.873 |
| without_input_monitor | 0.3587 | 0.5916 | 0 | 3 | 4 | 0.006401 | 0.9 | 1.873 |
| without_error_monitor | 0.3589 | 0.5919 | 25 | 0 | 0 | 0 | 0.9 | 1.873 |
| without_routing | 0.3589 | 0.5919 | 25 | 3 | 0 | 0 | 0.9 | 1.873 |
| without_uncertainty | 0.3587 | 0.5916 | 25 | 3 | 4 | 0.006401 | - | - |

The input monitor only logs, so removing it cannot change predictions.

## Controlled disturbances (SYNTHETIC, not historical observations)

| scenario | experiment | after_onset_scored | after_onset_mae_vs_clean_kw | after_onset_mae_vs_disturbed_kw | natural_same_rows_mae_kw | aci_coverage_after_onset |
|---|---|---|---|---|---|---|
| missing_values | E1 | 115851 | 0.3669 | 0.3669 | 0.3669 | - |
| missing_values | E2 | 115851 | 0.3244 | 0.3244 | 0.3244 | - |
| missing_values | E5 | 115851 | 0.3659 | 0.3659 | 0.3667 | 0.8998 |
| sensor_noise | E1 | 153329 | 0.3775 | 0.3925 | 0.3635 | - |
| sensor_noise | E2 | 153329 | 0.5616 | 0.5732 | 0.3211 | - |
| sensor_noise | E5 | 153329 | 0.3785 | 0.3935 | 0.3633 | 0.8999 |
| step_shift | E1 | 153329 | 1.075 | 0.356 | 0.3635 | - |
| step_shift | E2 | 153329 | 1.002 | 0.3388 | 0.3211 | - |
| step_shift | E5 | 153329 | 1.075 | 0.3559 | 0.3633 | 0.9 |
| gradual_drift | E1 | 153329 | 0.9717 | 0.3574 | 0.3635 | - |
| gradual_drift | E2 | 153329 | 0.9055 | 0.3413 | 0.3211 | - |
| gradual_drift | E5 | 153329 | 0.9709 | 0.3572 | 0.3633 | 0.8999 |

| scenario | experiment | input_drift_delay_min | input_drift_missed | error_drift_delay_min | error_drift_missed | alerts_before_onset |
|---|---|---|---|---|---|---|
| missing_values | E1 | - | - | - | - | - |
| missing_values | E2 | - | - | - | - | - |
| missing_values | E5 | - | True | - | True | 11 |
| sensor_noise | E1 | - | - | - | - | - |
| sensor_noise | E2 | - | - | - | - | - |
| sensor_noise | E5 | 773 | False | - | True | 11 |
| step_shift | E1 | - | - | - | - | - |
| step_shift | E2 | - | - | - | - | - |
| step_shift | E5 | - | True | - | True | 11 |
| gradual_drift | E1 | - | - | - | - | - |
| gradual_drift | E2 | - | - | - | - | - |
| gradual_drift | E5 | - | True | - | True | 11 |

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
