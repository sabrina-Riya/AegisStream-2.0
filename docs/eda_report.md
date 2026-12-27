# Exploratory data analysis

## Source

*Purpose: Ties results to one exact file.*

- File: `household_power_consumption.txt`
- SHA-256: `4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7`

## Dimensions and types

*Purpose: Confirms what was loaded.*

2,075,259 rows, 8 columns.

| column | dtype |
|---|---|
| timestamp | datetime64[us] |
| Global_active_power | float64 |
| Global_reactive_power | float64 |
| Voltage | float64 |
| Global_intensity | float64 |
| Sub_metering_1 | float64 |
| Sub_metering_2 | float64 |
| Sub_metering_3 | float64 |

## Time coverage

*Purpose: Lag and window features assume a regular, ordered index.*

2006-12-16 17:24:00 to 2010-11-26 21:02:00 (timezone-naive).

Duplicate timestamps: 0

| interval | count |
|---|---|
| 0 days 00:01:00 | 2075258 |

## Missing values

*Purpose: Gap length decides what can be filled and what must be skipped.*

| name | missing | percent |
|---|---|---|
| Global_active_power | 25979 | 1.252 |
| Global_reactive_power | 25979 | 1.252 |
| Voltage | 25979 | 1.252 |
| Global_intensity | 25979 | 1.252 |
| Sub_metering_1 | 25979 | 1.252 |
| Sub_metering_2 | 25979 | 1.252 |
| Sub_metering_3 | 25979 | 1.252 |

| length | gaps | minutes |
|---|---|---|
| 1 min | 38 | 38 |
| 2-5 min | 17 | 38 |
| 6-60 min | 7 | 212 |
| 1-24 h | 3 | 1044 |
| over 24 h | 6 | 24647 |

Longest gaps:

| start | end | rows |
|---|---|---|
| 2010-08-17 21:02:00 | 2010-08-22 21:27:00 | 7226 |
| 2010-09-25 03:56:00 | 2010-09-28 19:12:00 | 5237 |
| 2007-04-28 00:21:00 | 2007-04-30 14:23:00 | 3723 |
| 2009-06-13 00:30:00 | 2009-06-15 07:34:00 | 3305 |
| 2010-01-12 14:53:00 | 2010-01-14 19:01:00 | 3129 |
| 2010-03-20 03:52:00 | 2010-03-21 13:38:00 | 2027 |
| 2009-08-13 05:00:00 | 2009-08-13 19:50:00 | 891 |
| 2007-07-15 16:49:00 | 2007-07-15 18:11:00 | 83 |
| 2008-12-10 10:48:00 | 2008-12-10 11:57:00 | 70 |
| 2007-07-15 18:21:00 | 2007-07-15 19:07:00 | 47 |

![](../results/figures/missing_by_month.png)

## Descriptive statistics

*Purpose: Shows scale and spread. Missing values are excluded.*

| name | count | mean | std | min | 0.1% | 25% | 50% | 75% | 99.9% | max |
|---|---|---|---|---|---|---|---|---|---|---|
| Global_active_power | 2,049,280.000 | 1.092 | 1.057 | 0.076 | 0.080 | 0.308 | 0.602 | 1.528 | 6.790 | 11.122 |
| Global_reactive_power | 2,049,280.000 | 0.124 | 0.113 | 0.000 | 0.000 | 0.048 | 0.100 | 0.194 | 0.698 | 1.390 |
| Voltage | 2,049,280.000 | 240.840 | 3.240 | 223.200 | 228.550 | 238.990 | 241.010 | 242.890 | 250.630 | 254.150 |
| Global_intensity | 2,049,280.000 | 4.628 | 4.444 | 0.200 | 0.200 | 1.400 | 2.600 | 6.400 | 29.000 | 48.400 |
| Sub_metering_1 | 2,049,280.000 | 1.122 | 6.153 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 44.000 | 88.000 |
| Sub_metering_2 | 2,049,280.000 | 1.299 | 5.822 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 71.000 | 80.000 |
| Sub_metering_3 | 2,049,280.000 | 6.458 | 8.437 | 0.000 | 0.000 | 0.000 | 1.000 | 17.000 | 30.000 | 31.000 |

## Distributions

*Purpose: Shows skew, multiple modes and rare values.*

![](../results/figures/distributions.png)

## Representative day

*Purpose: Shows minute-level behaviour. Chosen as the fully observed day whose mean is closest to the median; its shape need not be typical.*

![](../results/figures/representative_day.png)

## Daily, weekly and monthly consumption

*Purpose: Shows cycles and long-term change. Periods under 90% observed are left blank. Mean kW x hours = kWh for observed time.*

![](../results/figures/consumption_over_time.png)

![](../results/figures/weekday_hour_profile.png)

| weekday | mean_kw |
|---|---|
| Mon | 1.000 |
| Tue | 1.070 |
| Wed | 1.083 |
| Thu | 0.982 |
| Fri | 1.043 |
| Sat | 1.248 |
| Sun | 1.220 |

## Stable periods

*Purpose: Finds quiet, flat stretches: every centred 60-minute window varies by at most 0.1 kW. The level may drift over a long stretch.*

30 periods found. Longest ten:

| start | end | minutes | min_kw | mean_kw | max_kw |
|---|---|---|---|---|---|
| 2008-10-06 09:56:00 | 2008-10-06 16:56:00 | 421 | 0.260 | 0.358 | 0.364 |
| 2009-02-28 00:30:00 | 2009-02-28 03:32:00 | 183 | 0.354 | 0.389 | 0.442 |
| 2007-07-04 20:23:00 | 2007-07-04 23:00:00 | 158 | 0.338 | 0.397 | 0.410 |
| 2009-02-28 03:36:00 | 2009-02-28 06:12:00 | 157 | 0.348 | 0.375 | 0.440 |
| 2008-02-01 01:54:00 | 2008-02-01 04:27:00 | 154 | 0.414 | 0.448 | 0.504 |
| 2010-10-11 02:12:00 | 2010-10-11 04:42:00 | 151 | 0.414 | 0.440 | 0.510 |
| 2008-02-01 09:31:00 | 2008-02-01 11:26:00 | 116 | 0.406 | 0.446 | 0.500 |
| 2010-10-11 00:10:00 | 2010-10-11 01:59:00 | 110 | 0.416 | 0.450 | 0.512 |
| 2010-10-10 02:13:00 | 2010-10-10 03:59:00 | 107 | 0.412 | 0.438 | 0.502 |
| 2010-10-10 05:22:00 | 2010-10-10 06:52:00 | 91 | 0.396 | 0.432 | 0.486 |

## Sustained low consumption

*Purpose: Finds runs of days with mean power under 0.4 kW, which the minute-level rule misses when small loads cycle. The data does not say why use was low.*

| start | end | days |
|---|---|---|
| 2008-08-06 00:00:00 | 2008-08-30 00:00:00 | 25 |
| 2010-08-04 00:00:00 | 2010-08-14 00:00:00 | 11 |
| 2009-08-02 00:00:00 | 2009-08-08 00:00:00 | 7 |
| 2007-02-25 00:00:00 | 2007-03-02 00:00:00 | 6 |
| 2010-07-29 00:00:00 | 2010-08-02 00:00:00 | 5 |
| 2008-02-25 00:00:00 | 2008-02-28 00:00:00 | 4 |
| 2007-04-12 00:00:00 | 2007-04-14 00:00:00 | 3 |
| 2009-07-24 00:00:00 | 2009-07-26 00:00:00 | 3 |
| 2007-06-22 00:00:00 | 2007-06-23 00:00:00 | 2 |
| 2008-08-02 00:00:00 | 2008-08-03 00:00:00 | 2 |

## Unusual observations

*Purpose: Lists candidates for inspection. A flag is not proof of error, and percentile rules flag some rows by construction. Nothing is removed.*

| flag | rule | minutes | percent |
|---|---|---|---|
| negative | any measurement below 0 | 0 | 0.0000 |
| sub_exceeds_total | sub-meters exceed total active energy by > 0.1 Wh | 988 | 0.0476 |
| power_mismatch | V*I differs from sqrt(P^2+Q^2) by > 0.5 kVA and > 10% | 346 | 0.0167 |
| voltage_band | voltage outside 230 V +/- 10% (207 to 253 V) | 57 | 0.0027 |
| high_power | active power above its 99.9th percentile | 2048 | 0.0987 |
| large_step | 1-minute power change above the 99.99th percentile | 205 | 0.0099 |
| flat_voltage | identical voltage for 60+ consecutive minutes | 400 | 0.0193 |

Rows are in `results/tables/unusual_observations.csv`.
