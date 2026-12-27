"""Expected structure of the raw UCI household power consumption file."""

import pandas as pd

DELIMITER = ";"
MISSING_TOKENS = ("?", "")
DATE_COLUMN = "Date"
TIME_COLUMN = "Time"
TIMESTAMP_COLUMN = "timestamp"
# %d and %m also accept single-digit values when parsing.
TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M:%S"
EXPECTED_INTERVAL = pd.Timedelta(minutes=1)

# Units as given in the UCI dataset documentation.
UNITS = {
    "Global_active_power": "kW",
    "Global_reactive_power": "kW",
    "Voltage": "V",
    "Global_intensity": "A",
    "Sub_metering_1": "Wh",
    "Sub_metering_2": "Wh",
    "Sub_metering_3": "Wh",
}
MEASUREMENT_COLUMNS = tuple(UNITS)
RAW_COLUMNS = (DATE_COLUMN, TIME_COLUMN, *MEASUREMENT_COLUMNS)
LOADED_COLUMNS = (TIMESTAMP_COLUMN, *MEASUREMENT_COLUMNS)
