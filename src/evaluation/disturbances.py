"""SYNTHETIC perturbations for stress tests. Results are never real observations.

Every function returns a modified copy and leaves its input unchanged. Changes
apply from `onset` to the end of the data.
"""

import numpy as np
import pandas as pd

from src.data import schema

COLUMNS = list(schema.MEASUREMENT_COLUMNS)


def apply_disturbance(df, onset, spec, seed, training_std=None):
    """spec: {'kind': missing|noise|step|drift, ...parameters}."""
    spec = dict(spec)
    kind = spec.pop("kind")
    out = df.copy(deep=True)
    after = (out[schema.TIMESTAMP_COLUMN] >= onset).to_numpy()
    rows = np.flatnonzero(after)
    rng = np.random.default_rng(seed)

    if kind == "missing":
        block = int(spec.pop("block_minutes"))
        count = int(round(spec.pop("fraction") * len(rows) / block))
        starts = rng.choice(max(len(rows) // block, 1), size=min(count, len(rows) // block),
                            replace=False) * block
        hit = rows[np.concatenate([np.arange(s, s + block) for s in starts])] if count else []
        out.iloc[hit, [out.columns.get_loc(c) for c in COLUMNS]] = np.nan
    elif kind == "noise":
        fraction = spec.pop("std_fraction")
        for name in COLUMNS:
            noisy = out.loc[after, name] + rng.normal(0, fraction * training_std[name], len(rows))
            out.loc[after, name] = noisy.clip(lower=0)  # NaN stays NaN
    elif kind in ("step", "drift"):
        offset = spec.pop("offset_kw")
        ramp = np.ones(len(rows))
        if kind == "drift":
            elapsed = (out.loc[after, schema.TIMESTAMP_COLUMN] - onset) / pd.Timedelta(days=1)
            ramp = np.clip(elapsed.to_numpy() / spec.pop("ramp_days"), 0, 1)
        extra = offset * ramp
        # Added load also draws current; sub-meters are left unchanged.
        out.loc[after, "Global_intensity"] += extra * 1000 / out.loc[after, "Voltage"]
        out.loc[after, "Global_active_power"] += extra
    else:
        raise ValueError(f"unknown disturbance kind: {kind}")
    if spec:
        raise ValueError(f"unused disturbance settings: {sorted(spec)}")
    return out
