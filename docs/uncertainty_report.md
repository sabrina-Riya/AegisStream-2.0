# Uncertainty report (validation only)

Raw SHA-256: `4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7`

- Calibration: 2009-09-13 19:46:00 to 2009-12-29 11:51:00
- Evaluation: 2009-12-29 13:06:00 to 2010-04-18 21:19:00
- Test starts 2010-04-18 22:34:00 and is not used.
- Target alpha 0.1 (90% nominal), ACI gamma 0.005.

## Exchangeability limitation

**Split conformal prediction does not provide guaranteed 90% coverage on this series.**
Its guarantee requires exchangeable calibration and future errors. Electricity use
is temporally dependent and non-stationary (daily cycles, seasons, changes in the
household's behaviour). The coverage below is an observation about one period.

ACI adjusts alpha_t after each resolved miss or hit. Feedback here is 15 minutes
late and the calibration scores are fixed, so the guarantee in Gibbs and Candes
(2021) is not claimed either. Long-run coverage says little about a given hour or day.

## Results

| configuration | method | rows | mae_kw | coverage | mean_width_kw | median_width_kw | infinite_fraction | empty_fraction |
|---|---|---|---|---|---|---|---|---|
| fastnet | split | 153285 | 0.365 | 0.9132 | 2.128 | 2.128 | 0 | 0 |
| fastnet | aci | 153285 | 0.365 | 0.9001 | 1.938 | 1.745 | 0.02216 | 0 |
| robustnet | split | 153285 | 0.3297 | 0.9161 | 1.959 | 1.959 | 0 | 0 |
| robustnet | aci | 153285 | 0.3297 | 0.9001 | 1.704 | 1.522 | 0.01644 | 0 |
| adaptive_router | split | 153285 | 0.365 | 0.9132 | 2.128 | 2.128 | 0 | 0 |
| adaptive_router | aci | 153285 | 0.365 | 0.9001 | 1.938 | 1.745 | 0.02216 | 0 |

## Conditional and rolling coverage

| configuration | method | rolling_day_coverage_min | rolling_day_coverage_p05 | hour_coverage_min | hour_coverage_max |
|---|---|---|---|---|---|
| fastnet | split | 0.7736 | 0.8417 | 0.8157 | 0.998 |
| fastnet | aci | 0.8396 | 0.8778 | 0.7299 | 0.9748 |
| robustnet | split | 0.7611 | 0.846 | 0.7946 | 0.9896 |
| robustnet | aci | 0.8514 | 0.8778 | 0.6734 | 0.9791 |
| adaptive_router | split | 0.7736 | 0.8417 | 0.8157 | 0.998 |
| adaptive_router | aci | 0.8396 | 0.8778 | 0.7299 | 0.9748 |

By predicted level (thirds of calibration predictions):

| configuration | method | low | middle | high |
|---|---|---|---|---|
| fastnet | split | 0.9677 | 0.9385 | 0.8454 |
| fastnet | aci | 0.9479 | 0.8957 | 0.8663 |
| robustnet | split | 0.9747 | 0.9441 | 0.8427 |
| robustnet | aci | 0.9668 | 0.8955 | 0.8546 |
| adaptive_router | split | 0.9677 | 0.9385 | 0.8454 |
| adaptive_router | aci | 0.9479 | 0.8957 | 0.8663 |

## Overhead

| configuration | method | calibration_ms | issue_us | update_us |
|---|---|---|---|---|
| fastnet | split | 13.13 | 1.105 | 0 |
| fastnet | aci | 13.13 | 2.227 | 3.163 |
| robustnet | split | 15.05 | 1.131 | 0 |
| robustnet | aci | 15.05 | 2.358 | 3.139 |
| adaptive_router | split | 23.3 | 0.8524 | 0 |
| adaptive_router | aci | 23.3 | 2.066 | 2.772 |

## Notes

- Models were tuned on all of validation, including the evaluation slice, so
  residuals may be slightly optimistic.
- Point predictions are computed in batch and replayed in time order. RobustNet
  streamed predictions differ from batch on about 0.1% of rows.
- The router switched 0 times here. With no switches it matches FastNet.
  After a switch, its single calibration set would mix two error distributions.
- Intervals are symmetric and not clipped, so lower bounds can be negative.
- Mean width excludes infinite and empty intervals; read it with those fractions.
