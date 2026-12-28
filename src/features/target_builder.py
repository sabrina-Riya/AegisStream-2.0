"""Future target, and the only place where features and target are combined.

Run from the project root to inspect samples:
    python -m src.features.target_builder
"""

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import schema
from src.data.loader import load_raw

from .feature_builder import (
    HISTORY_MINUTES,
    TARGET_SOURCE,
    build_features,
    check_timestamps,
    minute_grid,
)

HORIZON_MINUTES = 15
TARGET_NAME = f"target_{TARGET_SOURCE}_t_plus_{HORIZON_MINUTES}"


def build_target(df):
    """Value observed at exactly t+15 minutes, looked up by timestamp."""
    index = check_timestamps(df)
    observed = pd.Series(df[TARGET_SOURCE].to_numpy(), index=index)
    future = observed.reindex(index + pd.Timedelta(minutes=HORIZON_MINUTES))
    return pd.Series(future.to_numpy(), index=index.rename(schema.TIMESTAMP_COLUMN),
                     name=TARGET_NAME)


@dataclass(frozen=True)
class Dataset:
    features: pd.DataFrame
    target: pd.Series
    valid: pd.Series  # True where the row is safe to use

    def clean(self):
        """Valid rows only, with features and target still aligned on t."""
        return self.features[self.valid], self.target[self.valid]


def build_dataset(df):
    """All rows plus a validity mask.

    A row is valid when every feature and the target are finite, and every
    minute from t-59 to t+15 exists in the data. Values at t+1 .. t+14 are
    not inputs or targets, so they are allowed to be missing.
    """
    features = build_features(df)
    target = build_target(df)

    index = features.index
    present = pd.Series(1.0, index=index).reindex(minute_grid(index))
    span = HISTORY_MINUTES + HORIZON_MINUTES
    complete = present.rolling(span, min_periods=span).count().shift(-HORIZON_MINUTES)
    complete = complete.reindex(index).eq(span)

    finite = np.isfinite(features.to_numpy(dtype="float64")).all(axis=1)
    valid = complete & finite & np.isfinite(target.to_numpy())
    return Dataset(features, target, valid.rename("valid"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/household_power_consumption.txt")
    parser.add_argument(
        "--at",
        nargs="+",
        default=[
            "2006-12-16 18:22", "2006-12-16 18:23", "2007-04-28 00:05",
            "2007-04-28 00:06", "2007-04-30 15:22", "2007-04-30 15:23",
        ],
        help="timestamps to inspect, as 'YYYY-MM-DD HH:MM'",
    )
    args = parser.parse_args(argv)

    df = load_raw(args.input).dataframe
    data = build_dataset(df)
    total, usable = len(data.valid), int(data.valid.sum())
    print(f"Features: {data.features.shape[1]}")
    print(f"Rows: {total:,}  valid: {usable:,}  invalid: {total - usable:,}")

    observed = df.set_index(schema.TIMESTAMP_COLUMN)[TARGET_SOURCE]
    for text in args.at:
        t = pd.Timestamp(text)
        if t not in data.features.index:
            print(f"\n{t}: not in the data")
            continue
        later = t + pd.Timedelta(minutes=HORIZON_MINUTES)
        row = data.features.loc[t]
        print(f"\nt = {t}  valid = {bool(data.valid.loc[t])}")
        for name in ("lag_0", "lag_59", "mean_15", "mean_60", "std_60"):
            print(f"  {name:8} {row[f'{TARGET_SOURCE}_{name}']:.6f}")
        print(f"  target   {data.target.loc[t]:.6f}")
        print(f"  raw at {later}: {observed.get(later, np.nan):.6f}")


if __name__ == "__main__":
    main()
