"""Chronological train/validation/test split with purged boundaries.

Run from the project root:  python -m src.data.splitter
See docs/split_strategy.md.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
HORIZON_MINUTES = 15
HISTORY_MINUTES = 60
# Smallest gap at which rows on two sides of a boundary share no observation:
# one row uses t-59 .. t+15, so the next period must start at t+75 or later.
PURGE_MINUTES = HISTORY_MINUTES + HORIZON_MINUTES


@dataclass(frozen=True)
class Split:
    name: str
    X: pd.DataFrame
    y: pd.Series
    purged_rows: int = 0  # valid rows removed just before this split


@dataclass(frozen=True)
class Splits:
    train: Split
    validation: Split
    test: Split

    def summary(self):
        rows, previous_end = [], None
        for part in (self.train, self.validation, self.test):
            start, end = part.X.index[0], part.X.index[-1]
            gap = None if previous_end is None else (start - previous_end) / pd.Timedelta(minutes=1)
            rows.append({
                "split": part.name,
                "start": start,
                "end": end,
                "rows": len(part.X),
                "gap_minutes_before": gap,
                "rows_purged_before": part.purged_rows,
                "target_mean_kw": part.y.mean(),
                "target_std_kw": part.y.std(),
            })
            previous_end = end
        return pd.DataFrame(rows)


def _check_inputs(X, y):
    if not isinstance(X.index, pd.DatetimeIndex) or not X.index.equals(y.index):
        raise ValueError("X and y must share the same timestamp index")
    if X.empty or not (X.index.is_monotonic_increasing and X.index.is_unique):
        raise ValueError("timestamps must be non-empty, unique and increasing")
    if not (np.isfinite(X.to_numpy(dtype="float64")).all() and np.isfinite(y.to_numpy()).all()):
        raise ValueError("X and y must be finite: pass build_dataset(df).clean()")


def chronological_split(X, y, train_fraction=TRAIN_FRACTION,
                        validation_fraction=VALIDATION_FRACTION,
                        purge_minutes=PURGE_MINUTES):
    """Split by row share, then purge the start of validation and of test.

    Fractions apply to valid rows before purging. Nothing is shuffled.
    """
    _check_inputs(X, y)
    if not (0 < train_fraction and 0 < validation_fraction
            and train_fraction + validation_fraction < 1):
        raise ValueError("fractions must be positive and leave room for a test set")
    if purge_minutes <= HORIZON_MINUTES:
        raise ValueError(f"purge_minutes must exceed the {HORIZON_MINUTES}-minute horizon")

    index, gap = X.index, pd.Timedelta(minutes=purge_minutes)
    train_stop = round(len(X) * train_fraction)
    validation_stop = round(len(X) * (train_fraction + validation_fraction))

    def first_allowed(stop):
        # First row at least `gap` after the last row of the preceding period.
        if stop < 1:
            raise ValueError("not enough rows for every split")
        return int(index.searchsorted(index[stop - 1] + gap, side="left"))

    validation_start = first_allowed(train_stop)
    if validation_start >= validation_stop:
        raise ValueError("validation set is empty after purging")
    test_start = first_allowed(validation_stop)
    if test_start >= len(X):
        raise ValueError("test set is empty after purging")

    def part(name, start, stop, purged=0):
        return Split(name, X.iloc[start:stop].copy(), y.iloc[start:stop].copy(), purged)

    return Splits(
        part("train", 0, train_stop),
        part("validation", validation_start, validation_stop, validation_start - train_stop),
        part("test", test_start, len(X), test_start - validation_stop),
    )


def scale_features(splits):
    """Fit StandardScaler on training features only; apply it to all three.

    Returns (scaler, X_train, X_validation, X_test). Targets stay in kW.
    """
    scaler = StandardScaler().fit(splits.train.X)

    def apply(X):
        return pd.DataFrame(scaler.transform(X), index=X.index, columns=X.columns)

    return scaler, apply(splits.train.X), apply(splits.validation.X), apply(splits.test.X)


def main(argv=None):
    from src.data.loader import load_raw
    from src.features.target_builder import build_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/household_power_consumption.txt")
    parser.add_argument("--output", default="results/tables/split_boundaries.csv", type=Path)
    args = parser.parse_args(argv)

    loaded = load_raw(args.input)
    splits = chronological_split(*build_dataset(loaded.dataframe).clean())
    summary = splits.summary()
    print(f"Raw SHA-256: {loaded.sha256}")
    print(f"Required purge gap: {PURGE_MINUTES} minutes\n")
    print(summary.to_string(index=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.assign(raw_sha256=loaded.sha256).to_csv(args.output, index=False)
    print(f"\nRecorded in {args.output}")


if __name__ == "__main__":
    main()
