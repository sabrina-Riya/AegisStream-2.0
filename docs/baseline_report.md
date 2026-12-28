# Baseline report

Target: `Global_active_power` 15 minutes ahead. No model is selected here.

## Rows

- train: 1,431,414
- validation: 303,943
- validation_excluded_no_t_minus_1440: 2,774
- test: 303,891
- test_excluded_no_t_minus_1440: 2,767

## Accuracy (kW, lower is better)

| model | validation_mae_kw | validation_rmse_kw | test_mae_kw | test_rmse_kw |
|---|---|---|---|---|
| persistence | 0.4201 | 0.7855 | 0.3820 | 0.6888 |
| seasonal_persistence | 0.8210 | 1.2354 | 0.6735 | 1.0249 |
| ridge | 0.3878 | 0.6799 | 0.3594 | 0.5927 |
| hist_gradient_boosting | 0.3479 | 0.6092 | 0.3196 | 0.5343 |

## Cost

| model | train_seconds | single_row_ms_median | single_row_ms_p95 | batch_ms_median | model_kb |
|---|---|---|---|---|---|
| persistence | 0.0000 | 0.0319 | 0.1006 | 0.0205 | 0.0527 |
| seasonal_persistence | 0.0000 | 0.0200 | 0.0364 | 0.0133 | 0.0605 |
| ridge | 3.0191 | 0.9983 | 2.1613 | 79.1116 | 2.2363 |
| hist_gradient_boosting | 24.3498 | 5.0160 | 5.6749 | 1,556.2156 | 2,121.7617 |

Batch size: 303,891 rows. Environment: Windows-11-10.0.26300-SP0, 8 logical CPUs.

## Selected settings (validation RMSE)

- `persistence`: no parameters
- `seasonal_persistence`: no parameters
- `ridge`: {'alpha': 0.01}
- `hist_gradient_boosting`: {'learning_rate': 0.05, 'max_leaf_nodes': 63, 'max_iter': 300}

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
