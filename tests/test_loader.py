"""Loader tests. All rows here are hand-written test inputs, not real data."""

import pandas as pd
import pytest

from src.data import schema
from src.data.loader import DataLoadError, file_sha256, load_raw

HEADER = ";".join(schema.RAW_COLUMNS)
GOOD = "1/2/2007;00:00:00;1.0;0.1;230.0;4.0;0.000;1.000;2.000"
MISSING = "01/02/2007;00:01:00;?;?;?;?;?;?;"


def write(tmp_path, *rows, header=HEADER, newline="\n"):
    path = tmp_path / "power.txt"
    path.write_bytes((newline.join([header, *rows]) + newline).encode())
    return path


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_loads_types_dates_and_missing(tmp_path, newline):
    df = load_raw(write(tmp_path, GOOD, MISSING, newline=newline)).dataframe
    assert list(df.columns) == list(schema.LOADED_COLUMNS)
    assert list(df["timestamp"]) == [
        pd.Timestamp("2007-02-01 00:00"),
        pd.Timestamp("2007-02-01 00:01"),
    ]
    assert df["timestamp"].dt.tz is None
    assert all(df[c].dtype == "float64" for c in schema.MEASUREMENT_COLUMNS)
    assert df.iloc[1][list(schema.MEASUREMENT_COLUMNS)].isna().all()
    assert df.loc[0, "Sub_metering_1"] == 0.0


def test_chunking_does_not_change_result(tmp_path):
    path = write(tmp_path, GOOD, MISSING)
    pd.testing.assert_frame_equal(
        load_raw(path, chunksize=1).dataframe, load_raw(path).dataframe
    )


def test_hash_recorded_and_file_untouched(tmp_path):
    path = write(tmp_path, GOOD)
    before = path.read_bytes()
    result = load_raw(path)
    assert result.sha256 == file_sha256(path)
    assert result.size_bytes == len(before)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "row, message",
    [
        (GOOD.replace("230.0", "abc"), "Voltage"),
        (GOOD.replace("230.0", "nan"), "Voltage"),
        (GOOD.replace("230.0", "inf"), "Voltage"),
        (GOOD.replace("1/2/2007", "31/2/2007"), "timestamp"),
        (GOOD + ";9", "fields"),
        (GOOD.rsplit(";", 1)[0], "fields"),
        ("", "fields"),
    ],
)
def test_bad_rows_raise_with_line_number(tmp_path, row, message):
    with pytest.raises(DataLoadError, match=f"Line 3.*{message}"):
        load_raw(write(tmp_path, GOOD, row), chunksize=1)


def test_wrong_header(tmp_path):
    with pytest.raises(DataLoadError, match="header"):
        load_raw(write(tmp_path, GOOD, header=HEADER.replace("Voltage", "Volts")))


def test_header_only(tmp_path):
    with pytest.raises(DataLoadError, match="no data"):
        load_raw(write(tmp_path))


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "absent.txt")
