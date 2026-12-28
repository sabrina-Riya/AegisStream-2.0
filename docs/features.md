# Feature definitions

Prediction time is `t`. The target is `Global_active_power` at `t + 15 min`.
Inputs come only from `t-59` to `t`. `lag_k` means the value at `t - k` minutes.

| Feature | Definition |
|---|---|
| `Global_active_power_lag_{0,1,5,15,30,59}` | Active power (kW) at the lag |
| `Voltage_lag_{0,15}` | Voltage (V) |
| `Global_intensity_lag_{0,15}` | Current (A) |
| `Sub_metering_{1,2,3}_lag_{0,15}` | Sub-meter energy (Wh in that minute) |
| `Global_active_power_mean_{15,60}` | Mean over the window `t-w+1 .. t` |
| `Global_active_power_std_{15,60}` | Sample standard deviation (ddof=1), same window |
| `hour` | 0 to 23 |
| `hour_sin`, `hour_cos` | sin/cos of `2*pi*(minute of day)/1440` |
| `day_of_week` | Monday = 0 |
| `is_weekend` | 1 on Saturday and Sunday |

## Missing data

A rolling feature needs every minute in its window. Nothing is interpolated or
filled. `build_dataset(df).valid` is True only when all features and the target
are finite and every minute from `t-59` to `t+15` exists. Values strictly
between `t` and `t+15` are not used and may be missing.

## Assumption

The reading stamped `t` is taken to be available when predicting at `t`.
It is a one-minute average, so in a live system it may arrive up to a minute later.
