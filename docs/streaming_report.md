# Streaming benchmark

**This is a simulation:** historical data replayed from memory. The real source
produces 1 row per minute, so every faster rate is simulated. No network, disk
ingestion or sensor delay is included. No drift detection or routing.

## Hardware and software

- Platform: Windows-11-10.0.26300-SP0
- Processor: AMD64 Family 23 Model 160 Stepping 0, AuthenticAMD
- CPUs (physical / logical): 4 / 8
- RAM (GB): 7.2
- Python: 3.12.15
- scikit-learn / numpy / pandas: 1.10.0 / 2.5.5 / 3.1.2
- Prediction threads: 1
- Raw SHA-256: 4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7

## Unthrottled replay (first 10,000 prediction rows of each split)

| model | split | rows | resolved | skipped_incomplete | unresolved_missing | unresolved_end | mae_kw | rmse_kw |
|---|---|---|---|---|---|---|---|---|
| FastNet | validation | 10074 | 10000 | 0 | 0 | 0 | 0.4095 | 0.7069 |
| FastNet | test | 10074 | 10000 | 0 | 0 | 0 | 0.3128 | 0.5193 |
| RobustNet | validation | 10074 | 10000 | 0 | 0 | 0 | 0.3535 | 0.6127 |
| RobustNet | test | 10074 | 10000 | 0 | 0 | 0 | 0.2958 | 0.4874 |

| model | split | throughput_rows_s | latency_median_ms | latency_p95_ms | peak_rss_mb | max_queue_depth | max_batch_difference_kw |
|---|---|---|---|---|---|---|---|
| FastNet | validation | 700.1 | 1.203 | 2.612 | 1,141 | 15 | 1.936e-11 |
| FastNet | test | 589.9 | 1.558 | 2.811 | 1,071 | 15 | 7.953e-08 |
| RobustNet | validation | 222.1 | 4.168 | 6.129 | 329.2 | 15 | 0.009256 |
| RobustNet | test | 229.3 | 3.996 | 6.184 | 184.8 | 15 | 0.02693 |

## Paced replay with a 1 s simulated delay (validation)

| model | target_rows_s | speed_x_real_time | rows | throughput_rows_s | latency_median_ms | latency_p95_ms | max_backlog_rows | recovery_s |
|---|---|---|---|---|---|---|---|---|
| FastNet | 100 | 6,000 | 874 | 100.1 | 2.313 | 4.086 | 100 | 0.1533 |
| FastNet | 500 | 3e+04 | 4074 | 434.4 | 1.695 | 3.482 | 978 | - |
| FastNet | 2,000 | 1.2e+05 | 10074 | 658.6 | 1.171 | 2.572 | 7277 | - |
| RobustNet | 100 | 6,000 | 874 | 100.1 | 5.455 | 7.442 | 100 | 1.297 |
| RobustNet | 500 | 3e+04 | 4074 | 224.5 | 3.918 | 5.744 | 2398 | - |
| RobustNet | 2,000 | 1.2e+05 | 10074 | 225.7 | 3.928 | 6.151 | 8843 | - |

## Definitions

- Latency: state update, resolving, feature building and prediction for one row.
- Throughput: rows divided by elapsed time. In paced runs it cannot usefully exceed the target.
- Queue depth: predictions awaiting their target (at most 15).
- Backlog: rows arrived but not yet started.
- Recovery: time from the end of the delay until backlog is first zero. A dash in
  `recovery_s` means it did not recover before the run ended.
- Peak memory: sampled process RSS, including the loaded dataset and libraries.
  It is not the memory a deployed model would need.
- Errors cover predictions whose target arrived. They include rows without a
  `t-1440` value, so they differ slightly from the baseline report.
