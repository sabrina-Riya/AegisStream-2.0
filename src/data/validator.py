"""Validate a loaded DataFrame and print a summary. Data is never modified."""

import argparse
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import schema
from .loader import load_raw


@dataclass
class ValidationReport:
    row_count: int = 0
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    duplicate_timestamps: int = 0
    out_of_order: int = 0
    irregular_intervals: int = 0
    missing_counts: dict = field(default_factory=dict)
    rows_all_missing: int = 0
    rows_partly_missing: int = 0
    longest_all_missing_run: int = 0
    negative_counts: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)

    @property
    def is_valid(self):
        return not self.errors


def validate(df):
    report = ValidationReport(row_count=len(df))
    if list(df.columns) != list(schema.LOADED_COLUMNS):
        report.errors.append(f"Unexpected columns: {list(df.columns)}")
        return report
    if df.empty:
        report.errors.append("DataFrame is empty")
        return report

    stamps = df[schema.TIMESTAMP_COLUMN]
    if not pd.api.types.is_datetime64_dtype(stamps.dtype):
        report.errors.append("timestamp must be a timezone-naive datetime column")
    wrong = [c for c in schema.MEASUREMENT_COLUMNS if df[c].dtype != "float64"]
    if wrong:
        report.errors.append(f"Columns not float64: {wrong}")
    if report.errors:
        return report

    if stamps.isna().any():
        report.errors.append(f"Missing timestamps: {int(stamps.isna().sum())}")

    report.start, report.end = stamps.min(), stamps.max()
    steps = stamps.diff().iloc[1:]
    report.duplicate_timestamps = int(stamps.duplicated().sum())
    report.out_of_order = int((steps < pd.Timedelta(0)).sum())
    report.irregular_intervals = int((steps != schema.EXPECTED_INTERVAL).sum())
    if report.duplicate_timestamps:
        report.errors.append(f"Duplicate timestamps: {report.duplicate_timestamps}")
    if report.out_of_order:
        report.errors.append(f"Out-of-order steps: {report.out_of_order}")
    if report.irregular_intervals:
        report.errors.append(f"Steps other than 1 minute: {report.irregular_intervals}")

    values = df[list(schema.MEASUREMENT_COLUMNS)]
    missing = values.isna()
    report.missing_counts = {k: int(v) for k, v in missing.sum().items()}
    all_missing = missing.all(axis=1)
    report.rows_all_missing = int(all_missing.sum())
    report.rows_partly_missing = int((missing.any(axis=1) & ~all_missing).sum())
    # Run length in rows; equals minutes only when the intervals are regular.
    runs = all_missing.groupby((~all_missing).cumsum()).sum()
    report.longest_all_missing_run = int(runs.max())
    report.negative_counts = {k: int(v) for k, v in (values < 0).sum().items()}

    if np.isinf(values.to_numpy()).any():
        report.errors.append("Infinite measurement values present")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", nargs="?", default="data/raw/household_power_consumption.txt"
    )
    args = parser.parse_args(argv)

    result = load_raw(args.path)
    df = result.dataframe
    report = validate(df)

    print(f"File: {result.path}\nBytes: {result.size_bytes}\nSHA-256: {result.sha256}")
    print(f"\nShape: {df.shape}\n\nDtypes:\n{df.dtypes.to_string()}")
    print(f"\nFirst rows:\n{df.head().to_string()}")
    print(f"\nSummary (missing values excluded):\n{df.describe().to_string()}")
    print(f"\nTimestamp range: {report.start} to {report.end}")
    print("\nMissing values per column:")
    for name, count in report.missing_counts.items():
        print(f"  {name}: {count}")
    print(f"Rows with all measurements missing: {report.rows_all_missing}")
    print(f"Rows with some measurements missing: {report.rows_partly_missing}")
    print(f"Longest all-missing run (rows): {report.longest_all_missing_run}")
    print(f"Negative values: {report.negative_counts}")
    print(f"Duplicate timestamps: {report.duplicate_timestamps}")
    print(f"Out-of-order steps: {report.out_of_order}")
    print(f"Steps other than 1 minute: {report.irregular_intervals}")
    print(f"\nValidation: {'PASS' if report.is_valid else 'FAIL'}")
    for error in report.errors:
        print(f"  {error}")
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
