"""Read-only loader for the raw dataset. Never sorts, drops or fills rows."""

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema


class DataLoadError(ValueError):
    """The raw file cannot be loaded without losing or guessing information."""


@dataclass(frozen=True)
class LoadResult:
    dataframe: pd.DataFrame
    path: Path
    sha256: str
    size_bytes: int


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_structure(path):
    """Check header and field counts; pandas would silently pad short rows."""
    expected = len(schema.RAW_COLUMNS)
    delimiter = schema.DELIMITER.encode()
    with open(path, "rb") as handle:
        header = handle.readline().decode("utf-8-sig", errors="replace").rstrip("\r\n")
        if header.split(schema.DELIMITER) != list(schema.RAW_COLUMNS):
            raise DataLoadError(f"Unexpected header: {header[:200]!r}")
        for number, line in enumerate(handle, start=2):
            found = line.count(delimiter) + 1
            if found != expected:
                raise DataLoadError(
                    f"Line {number}: expected {expected} fields, found {found}"
                )


def _convert_chunk(chunk, first_line):
    stamps = pd.to_datetime(
        chunk[schema.DATE_COLUMN] + " " + chunk[schema.TIME_COLUMN],
        format=schema.TIMESTAMP_FORMAT,
        errors="coerce",
    )
    bad = stamps.isna().to_numpy()
    if bad.any():
        position = int(np.flatnonzero(bad)[0])
        row = chunk.iloc[position]
        raise DataLoadError(
            f"Line {first_line + position}: invalid timestamp "
            f"{row[schema.DATE_COLUMN]!r} {row[schema.TIME_COLUMN]!r}"
        )

    columns = {schema.TIMESTAMP_COLUMN: stamps}
    for name in schema.MEASUREMENT_COLUMNS:
        raw = chunk[name]
        values = pd.to_numeric(raw, errors="coerce").astype("float64")
        # A value that was present but did not become a finite number is an error.
        bad = (raw.notna() & ~np.isfinite(values)).to_numpy()
        if bad.any():
            position = int(np.flatnonzero(bad)[0])
            raise DataLoadError(
                f"Line {first_line + position}: invalid value "
                f"{raw.iloc[position]!r} in column {name}"
            )
        columns[name] = values
    return pd.DataFrame(columns)


def load_raw(path, chunksize=200_000):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    digest = file_sha256(path)
    _check_structure(path)

    frames = []
    first_line = 2  # line 1 is the header
    with pd.read_csv(
        path,
        sep=schema.DELIMITER,
        dtype=str,
        keep_default_na=False,
        na_values=list(schema.MISSING_TOKENS),
        quoting=csv.QUOTE_NONE,
        skip_blank_lines=False,
        encoding="utf-8-sig",
        chunksize=chunksize,
    ) as reader:
        for chunk in reader:
            frames.append(_convert_chunk(chunk, first_line))
            first_line += len(chunk)

    if not frames or first_line == 2:
        raise DataLoadError("File has a header but no data rows")
    if file_sha256(path) != digest:
        raise DataLoadError("File changed while it was being loaded")

    return LoadResult(
        dataframe=pd.concat(frames, ignore_index=True),
        path=path,
        sha256=digest,
        size_bytes=path.stat().st_size,
    )
