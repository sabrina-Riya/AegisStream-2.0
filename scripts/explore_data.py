"""Exploratory analysis of the UCI household power data.

Run from the project root:  python -m scripts.explore_data

Uses the validated loader output. Nothing is filled, removed or written back.
Flags mark observations worth a look; they do not mean a value is wrong.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import schema
from src.data.loader import load_raw
from src.data.validator import validate

COLUMNS = list(schema.MEASUREMENT_COLUMNS)
TARGET = "Global_active_power"
MIN_COVERAGE = 0.90  # daily/weekly/monthly values below this are not shown
STABLE_WINDOW = 60  # minutes
STABLE_RANGE_KW = 0.1
LOW_DAY_KW = 0.4  # daily mean below this counts as a low-use day
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def runs(mask):
    """Contiguous True runs of a boolean Series: start, end, length in rows."""
    flags = mask.to_numpy(dtype=bool)
    edges = np.diff(np.concatenate(([False], flags, [False])).astype(np.int8))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return pd.DataFrame(
        {"start": mask.index[starts], "end": mask.index[stops - 1], "rows": stops - starts}
    )


def period_summary(power, freq, minutes):
    """Mean kW per period, blank where too few minutes were observed."""
    grouped = power.resample(freq)
    out = pd.DataFrame({"mean_kw": grouped.mean(), "observed": grouped.count()})
    expected = minutes(out.index) if callable(minutes) else minutes
    out["coverage"] = out["observed"] / expected
    out.loc[out["coverage"] < MIN_COVERAGE, "mean_kw"] = np.nan
    return out


def representative_day(power):
    """The fully observed day whose mean power is closest to the median such day."""
    daily = power.resample("D").agg(["mean", "count"])
    complete = daily.loc[daily["count"] == 1440, "mean"]
    return (complete - complete.median()).abs().idxmin()


def stable_periods(power, window=STABLE_WINDOW, limit=STABLE_RANGE_KW):
    """Stretches where every centred window varies by at most `limit` kW."""
    rolling = power.rolling(window, center=True, min_periods=window)
    found = runs((rolling.max() - rolling.min()) <= limit + 1e-9)
    before, after = window // 2, (window - 1) // 2
    rows = []
    for item in found.itertuples():
        start = item.start - pd.Timedelta(minutes=before)
        end = item.end + pd.Timedelta(minutes=after)
        part = power.loc[start:end]
        rows.append((start, end, len(part), part.min(), part.mean(), part.max()))
    out = pd.DataFrame(rows, columns=["start", "end", "minutes", "min_kw", "mean_kw", "max_kw"])
    return out.sort_values("minutes", ascending=False)


def unusual_flags(data):
    """Rule-based flags as (name, rule, boolean Series)."""
    power = data[TARGET]
    subs = data[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].sum(axis=1, min_count=3)
    unmetered = power * 1000 / 60 - subs
    apparent = np.hypot(power, data["Global_reactive_power"])
    from_current = data["Voltage"] * data["Global_intensity"] / 1000
    step = power.diff().abs()
    voltage = data["Voltage"]
    same = voltage.eq(voltage.shift())
    stuck = same.groupby((~same).cumsum()).transform("sum") >= 59
    flags = [
        ("negative", "any measurement below 0", (data[COLUMNS] < 0).any(axis=1)),
        ("sub_exceeds_total", "sub-meters exceed total active energy by > 0.1 Wh", unmetered < -0.1),
        ("power_mismatch", "V*I differs from sqrt(P^2+Q^2) by > 0.5 kVA and > 10%",
         ((from_current - apparent).abs() > 0.5) & ((from_current - apparent).abs() > 0.1 * apparent)),
        ("voltage_band", "voltage outside 230 V +/- 10% (207 to 253 V)", (voltage < 207) | (voltage > 253)),
        ("high_power", "active power above its 99.9th percentile", power > power.quantile(0.999)),
        ("large_step", "1-minute power change above the 99.99th percentile", step > step.quantile(0.9999)),
        ("flat_voltage", "identical voltage for 60+ consecutive minutes", stuck),
    ]
    return flags


def table(frame, index=True):
    """Minimal Markdown table, avoiding an extra dependency."""
    if index:
        frame = frame.rename_axis(frame.index.name or "name").reset_index()

    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else f"{value:,.3f}"
        return str(value).replace("|", "\\|")

    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def save(figure, folder, name):
    figure.tight_layout()
    figure.savefig(folder / name, dpi=130)
    plt.close(figure)


def explore(input_path, figures, docs, tables):
    for folder in (figures, docs, tables):
        folder.mkdir(parents=True, exist_ok=True)

    result = load_raw(input_path)
    check = validate(result.dataframe)
    if not check.is_valid:
        raise SystemExit(f"Validation failed: {check.errors}")
    df = result.dataframe
    data = df.set_index(schema.TIMESTAMP_COLUMN)
    power = data[TARGET]

    # Distributions (log counts keep rare values visible)
    fig, axes = plt.subplots(4, 2, figsize=(12, 13))
    for ax, name in zip(axes.flat, COLUMNS):
        values = data[name].dropna()
        # Sub-meter readings are whole Wh: one bin per value avoids false gaps.
        bins = np.arange(-0.5, values.max() + 1) if name.startswith("Sub_") else 100
        ax.hist(values, bins=bins)
        ax.set(title=name, xlabel=schema.UNITS[name], ylabel="minutes (log)", yscale="log")
    axes.flat[-1].axis("off")
    save(fig, figures, "distributions.png")

    day = representative_day(power)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(data.loc[day.strftime("%Y-%m-%d"), TARGET], linewidth=0.8)
    ax.set(title=f"Global active power on {day:%A %d %B %Y}", ylabel="kW")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    save(fig, figures, "representative_day.png")

    daily = period_summary(power, "D", 1440)
    weekly = period_summary(power, "W-SUN", 7 * 1440)
    monthly = period_summary(power, "MS", lambda index: index.days_in_month * 1440)
    for name, frame in (("daily", daily), ("weekly", weekly), ("monthly", monthly)):
        frame.to_csv(tables / f"{name}_summary.csv", index_label="period")

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ax, (name, frame) in zip(axes, (("Daily", daily), ("Weekly", weekly), ("Monthly", monthly))):
        ax.plot(frame["mean_kw"], linewidth=0.9, marker="." if name == "Monthly" else None)
        ax.set(title=f"{name} mean active power", ylabel="kW")
    save(fig, figures, "consumption_over_time.png")

    profile = power.groupby([power.index.day_of_week, power.index.hour]).mean().unstack()
    fig, ax = plt.subplots(figsize=(12, 4))
    image = ax.imshow(profile, aspect="auto")
    ax.set(title="Mean active power by weekday and hour", xlabel="hour", xticks=range(24))
    ax.set_yticks(range(7), DAYS)
    fig.colorbar(image, ax=ax, label="kW")
    save(fig, figures, "weekday_hour_profile.png")
    weekday = power.groupby(power.index.day_of_week).mean()
    weekday.index = pd.Index(DAYS, name="weekday")

    # Missing data
    missing = pd.DataFrame({"missing": df[COLUMNS].isna().sum()})
    missing["percent"] = 100 * missing["missing"] / len(df)
    gaps = runs(data[COLUMNS].isna().all(axis=1)).sort_values("rows", ascending=False)
    gaps.to_csv(tables / "missing_gaps.csv", index=False)
    bins = [0, 1, 5, 60, 1440, np.inf]
    labels = ["1 min", "2-5 min", "6-60 min", "1-24 h", "over 24 h"]
    grouped = gaps.groupby(pd.cut(gaps["rows"], bins, labels=labels), observed=False)["rows"]
    gap_sizes = pd.DataFrame({"gaps": grouped.count(), "minutes": grouped.sum()})
    gap_sizes.index.name = "length"
    monthly_missing = 100 * power.isna().resample("MS").mean()
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.bar(monthly_missing.index, monthly_missing, width=25)
    ax.set(title="Missing minutes by month (share of rows present)", ylabel="%")
    save(fig, figures, "missing_by_month.png")

    stable = stable_periods(power)
    stable.to_csv(tables / "stable_periods.csv", index=False)

    low = runs(daily["mean_kw"] < LOW_DAY_KW).sort_values("rows", ascending=False)
    low = low.rename(columns={"rows": "days"})
    low.to_csv(tables / "low_use_runs.csv", index=False)

    flags = unusual_flags(data)
    flag_frame = pd.DataFrame({name: mask for name, _, mask in flags})
    flagged = flag_frame.any(axis=1)
    pd.concat([data[flagged], flag_frame[flagged]], axis=1).to_csv(tables / "unusual_observations.csv")
    flag_table = pd.DataFrame(
        [(name, rule, int(mask.sum()), f"{100 * mask.sum() / len(df):.4f}") for name, rule, mask in flags],
        columns=["flag", "rule", "minutes", "percent"],
    )

    intervals = df[schema.TIMESTAMP_COLUMN].diff().dropna().value_counts()
    intervals = pd.DataFrame({"interval": intervals.index.astype(str), "count": intervals.to_numpy()})
    stats = data[COLUMNS].describe(percentiles=[0.001, 0.25, 0.5, 0.75, 0.999]).T
    dtypes = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).to_numpy()})

    sections = [
        ("Source", "Ties results to one exact file.",
         f"- File: `{result.path.name}`\n- SHA-256: `{result.sha256}`"),
        ("Dimensions and types", "Confirms what was loaded.",
         f"{len(df):,} rows, {df.shape[1]} columns.\n\n" + table(dtypes, index=False)),
        ("Time coverage", "Lag and window features assume a regular, ordered index.",
         f"{check.start} to {check.end} (timezone-naive).\n\nDuplicate timestamps: {check.duplicate_timestamps}\n\n"
         + table(intervals, index=False)),
        ("Missing values", "Gap length decides what can be filled and what must be skipped.",
         table(missing) + "\n\n" + table(gap_sizes) + "\n\nLongest gaps:\n\n"
         + table(gaps.head(10), index=False) + "\n\n![](../results/figures/missing_by_month.png)"),
        ("Descriptive statistics", "Shows scale and spread. Missing values are excluded.", table(stats)),
        ("Distributions", "Shows skew, multiple modes and rare values.",
         "![](../results/figures/distributions.png)"),
        ("Representative day", "Shows minute-level behaviour. Chosen as the fully observed day whose "
         "mean is closest to the median; its shape need not be typical.",
         "![](../results/figures/representative_day.png)"),
        ("Daily, weekly and monthly consumption", "Shows cycles and long-term change. Periods under "
         f"{MIN_COVERAGE:.0%} observed are left blank. Mean kW x hours = kWh for observed time.",
         "![](../results/figures/consumption_over_time.png)\n\n![](../results/figures/weekday_hour_profile.png)\n\n"
         + table(weekday.rename("mean_kw").to_frame())),
        ("Stable periods", f"Finds quiet, flat stretches: every centred {STABLE_WINDOW}-minute window "
         f"varies by at most {STABLE_RANGE_KW} kW. The level may drift over a long stretch.",
         f"{len(stable):,} periods found. Longest ten:\n\n" + table(stable.head(10), index=False)),
        ("Sustained low consumption", f"Finds runs of days with mean power under {LOW_DAY_KW} kW, which the "
         "minute-level rule misses when small loads cycle. The data does not say why use was low.",
         table(low.head(10), index=False)),
        ("Unusual observations", "Lists candidates for inspection. A flag is not proof of error, and "
         "percentile rules flag some rows by construction. Nothing is removed.",
         table(flag_table, index=False) + "\n\nRows are in `results/tables/unusual_observations.csv`."),
    ]
    report = "# Exploratory data analysis\n\n" + "\n\n".join(
        f"## {title}\n\n*Purpose: {purpose}*\n\n{body}" for title, purpose, body in sections
    )
    (docs / "eda_report.md").write_text(report + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/household_power_consumption.txt")
    parser.add_argument("--figures", default="results/figures", type=Path)
    parser.add_argument("--docs", default="docs", type=Path)
    parser.add_argument("--tables", default="results/tables", type=Path)
    args = parser.parse_args()
    explore(args.input, args.figures, args.docs, args.tables)
    print(f"Report: {args.docs / 'eda_report.md'}")


if __name__ == "__main__":
    main()
