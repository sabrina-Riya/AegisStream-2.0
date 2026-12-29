"""Coverage, width and conditional coverage of issued intervals."""

import numpy as np
import pandas as pd


def covered(actual, lower, upper):
    actual, lower, upper = (np.asarray(v, float) for v in (actual, lower, upper))
    return (actual >= lower) & (actual <= upper)  # False for empty (nan) intervals


def rolling_coverage(times, hits, window="1D", min_count=720):
    """Coverage over a trailing clock window; NaN where too few rows exist."""
    series = pd.Series(np.asarray(hits, float), index=pd.DatetimeIndex(times))
    return series.rolling(window, min_periods=min_count).mean()


def summarise(times, actual, lower, upper):
    hits = covered(actual, lower, upper)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    width = upper - lower
    finite = np.isfinite(width)
    rolling = rolling_coverage(times, hits).dropna()
    hourly = pd.Series(hits).groupby(pd.DatetimeIndex(times).hour).mean()
    return {
        "rows": len(hits),
        "coverage": float(hits.mean()),
        "mean_width_kw": float(width[finite].mean()) if finite.any() else np.nan,
        "median_width_kw": float(np.median(width[finite])) if finite.any() else np.nan,
        "infinite_fraction": float(np.isinf(width).mean()),
        "empty_fraction": float(np.isnan(width).mean()),
        "rolling_day_coverage_min": float(rolling.min()) if len(rolling) else np.nan,
        "rolling_day_coverage_p05": float(rolling.quantile(0.05)) if len(rolling) else np.nan,
        "hour_coverage_min": float(hourly.min()),
        "hour_coverage_max": float(hourly.max()),
    }


def coverage_by_level(predicted, actual, lower, upper, edges):
    """Coverage for low, middle and high predictions (known when issuing)."""
    group = np.digitize(np.asarray(predicted, float), edges)
    hits = covered(actual, lower, upper)
    return {name: float(hits[group == i].mean()) if (group == i).any() else np.nan
            for i, name in enumerate(("low", "middle", "high"))}
