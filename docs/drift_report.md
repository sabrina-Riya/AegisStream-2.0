# Drift monitoring report

Model: fastnet. Alerts are observations only: no routing or retraining.

## Two separate monitors

- `input_drift`: recent readings differ from training. It does not show the model is worse.
- `error_drift`: resolved 15-minute-ahead errors are higher than usual, or changed.
  It updates only after the target arrives.

## Synthetic benchmarks (20 seeds, 6000 steps, change at step 3000)

Noise has unit variance. Sudden shift +1.0, small +0.25, gradual +1.0 over 1,000 steps,
variance-only doubles the spread. `correlated_*` uses AR(1) noise with coefficient 0.9.
Delay counts from the change to the first later alarm. A run with no later alarm is a miss.

| scenario | detector | false_alarms_per_run | missed_changes | median_delay_steps | mean_ms_per_step |
|---|---|---|---|---|---|
| stationary | page_hinkley(threshold=25) | 1.3 | - | - | 0.0008613 |
| stationary | page_hinkley(threshold=50) | 0 | - | - | 0.0007837 |
| stationary | page_hinkley(threshold=100) | 0 | - | - | 0.0008159 |
| stationary | adwin_style(delta=0.05) | 0 | - | - | 0.008423 |
| stationary | adwin_style(delta=0.002) | 0 | - | - | 0.008572 |
| stationary | adwin_style(delta=0.0001) | 0 | - | - | 0.00841 |
| sudden_shift | page_hinkley(threshold=25) | 0.55 | 0 | 19.5 | 0.0008282 |
| sudden_shift | page_hinkley(threshold=50) | 0 | 0 | 45.5 | 0.0008055 |
| sudden_shift | page_hinkley(threshold=100) | 0 | 0 | 105 | 0.0007975 |
| sudden_shift | adwin_style(delta=0.05) | 0 | 0 | 69 | 0.007263 |
| sudden_shift | adwin_style(delta=0.002) | 0 | 0 | 119 | 0.007391 |
| sudden_shift | adwin_style(delta=0.0001) | 0 | 0 | 159 | 0.007394 |
| small_shift | page_hinkley(threshold=25) | 0.55 | 0 | 91.5 | 0.0008058 |
| small_shift | page_hinkley(threshold=50) | 0 | 0 | 228 | 0.0008295 |
| small_shift | page_hinkley(threshold=100) | 0 | 0 | 666.5 | 0.0008009 |
| small_shift | adwin_style(delta=0.05) | 0 | 0 | 364 | 0.007525 |
| small_shift | adwin_style(delta=0.002) | 0 | 0 | 769 | 0.007616 |
| small_shift | adwin_style(delta=0.0001) | 0 | 0 | 1,174 | 0.007697 |
| gradual_shift | page_hinkley(threshold=25) | 0.55 | 0 | 254.5 | 0.0008073 |
| gradual_shift | page_hinkley(threshold=50) | 0 | 0 | 350.5 | 0.0008071 |
| gradual_shift | page_hinkley(threshold=100) | 0 | 0 | 528.5 | 0.0008232 |
| gradual_shift | adwin_style(delta=0.05) | 0 | 0 | 454 | 0.007786 |
| gradual_shift | adwin_style(delta=0.002) | 0 | 0 | 589 | 0.00738 |
| gradual_shift | adwin_style(delta=0.0001) | 0 | 0 | 669 | 0.00754 |
| variance_only | page_hinkley(threshold=25) | 0.55 | 0 | 91.5 | 0.0008012 |
| variance_only | page_hinkley(threshold=50) | 0 | 1 | 620 | 0.000823 |
| variance_only | page_hinkley(threshold=100) | 0 | 19 | 2,658 | 0.0008211 |
| variance_only | adwin_style(delta=0.05) | 0 | 18 | 694 | 0.0082 |
| variance_only | adwin_style(delta=0.002) | 0 | 20 | - | 0.008374 |
| variance_only | adwin_style(delta=0.0001) | 0 | 20 | - | 0.008584 |
| correlated_stationary | page_hinkley(threshold=25) | 71.65 | - | - | 0.000729 |
| correlated_stationary | page_hinkley(threshold=50) | 29.45 | - | - | 0.0007586 |
| correlated_stationary | page_hinkley(threshold=100) | 8.3 | - | - | 0.0008083 |
| correlated_stationary | adwin_style(delta=0.05) | 2.45 | - | - | 0.007436 |
| correlated_stationary | adwin_style(delta=0.002) | 0.15 | - | - | 0.008257 |
| correlated_stationary | adwin_style(delta=0.0001) | 0.05 | - | - | 0.008177 |
| correlated_sudden_shift | page_hinkley(threshold=25) | 34.5 | 0 | 19.5 | 0.0007272 |
| correlated_sudden_shift | page_hinkley(threshold=50) | 15.15 | 0 | 47.5 | 0.0007566 |
| correlated_sudden_shift | page_hinkley(threshold=100) | 3.7 | 0 | 71.5 | 0.000824 |
| correlated_sudden_shift | adwin_style(delta=0.05) | 1 | 1 | 119 | 0.007162 |
| correlated_sudden_shift | adwin_style(delta=0.002) | 0 | 0 | 194 | 0.008325 |
| correlated_sudden_shift | adwin_style(delta=0.0001) | 0 | 0 | 274 | 0.007435 |

## Validation stream

306,717 resolved predictions; 5,187 input checks.
Error window threshold: 0.773 kW MAE.

| drift_type | monitor | alerts |
|---|---|---|
| error_drift | page_hinkley | 1 |
| input_drift | input_monitor | 64 |

Input alerts by signal:

| signal | alerts |
|---|---|
| Sub_metering_3:ks | 25 |
| Sub_metering_3:mean_z | 14 |
| Sub_metering_1:ks | 7 |
| Sub_metering_1:mean_z | 5 |
| Sub_metering_2:mean_z | 5 |
| Voltage:mean_z | 4 |
| Sub_metering_2:std_z | 1 |
| Sub_metering_1:std_z | 1 |
| Voltage:ks | 1 |
| Voltage:std_z | 1 |

| measure | value |
|---|---|
| days with an input alert | 44 |
| days with an error alert | 1 |
| days with both | 0 |

Same-day overlap is descriptive; it does not show that one caused the other.

Detectors on validation errors. There are **no labelled change points**, so delay,
misses and false alarms cannot be measured here; alarm counts are not accuracy.

| scenario | detector | steps | alarms | mean_ms_per_step |
|---|---|---|---|---|
| 60_error_blocks | page_hinkley(threshold=25) | 5111 | 6 | 0.0007805 |
| 60_error_blocks | page_hinkley(threshold=50) | 5111 | 1 | 0.0007825 |
| 60_error_blocks | page_hinkley(threshold=100) | 5111 | 0 | 0.0008171 |
| 60_error_blocks | adwin_style(delta=0.05) | 5111 | 0 | 0.007885 |
| 60_error_blocks | adwin_style(delta=0.002) | 5111 | 0 | 0.008874 |
| 60_error_blocks | adwin_style(delta=0.0001) | 5111 | 0 | 0.007952 |
| 1440_error_blocks | page_hinkley(threshold=25) | 212 | 0 | 0.0007792 |
| 1440_error_blocks | page_hinkley(threshold=50) | 212 | 0 | 0.0007698 |
| 1440_error_blocks | page_hinkley(threshold=100) | 212 | 0 | 0.0007726 |
| 1440_error_blocks | adwin_style(delta=0.05) | 212 | 0 | 0.005113 |
| 1440_error_blocks | adwin_style(delta=0.002) | 212 | 0 | 0.004924 |
| 1440_error_blocks | adwin_style(delta=0.0001) | 212 | 0 | 0.009689 |

## Settings

- input monitor: {'window_minutes': 1440, 'stride_minutes': 60, 'min_coverage': 0.9, 'z_threshold': 3.0, 'ks_quantile': 0.99, 'reference_samples': 20000}
- error monitor: {'window_minutes': 1440, 'stride_minutes': 60, 'min_coverage': 0.5, 'mae_quantile': 0.99, 'detector_block': 60}
- alerts: {'cooldown_minutes': 1440}
- page_hinkley: {'delta': 0.1, 'threshold': 50.0, 'min_samples': 30}
- adwin_style: {'delta': 0.002, 'block': 10, 'max_blocks': 500, 'min_blocks': 3, 'clip': 5.0}

## Limitations

- References come from training. Model errors there are in-sample, which is optimistic,
  especially for RobustNet.
- Training covers all seasons, so ordinary seasonal weather can still trigger alerts.
- With 6 columns and 3 tests each, some input alerts are expected by chance.
- Synthetic results do not transfer directly to real, seasonal, skewed error streams.
- Timing covers one `update` call and depends on the machine.
