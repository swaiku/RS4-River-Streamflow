"""Feature helpers shared by the analysis and the models."""

import numpy as np
import pandas as pd

from src.camels import load_timeseries

SWE = "snow_depth_water_equivalent_mean"


def seasonal_anomaly(df, train_end="2013-12-31"):
    """Standardised anomaly of 16-day series: (x - mean) / std of the same 16-day slot of the year.

    `df`: one column per basin, index = end dates of the MODIS 16-day periods.
    Mean and std come from train years only (no leakage). A slot with std 0 (e.g. a dry river) gives NaN.
    """
    slot = pd.Index((df.index.day_of_year - 1) // 16)  # MODIS periods start on the same day each year: 0..22
    train = df.index <= pd.Timestamp(train_end)
    grouped = df[train].groupby(slot[train])
    mean = grouped.mean().reindex(slot).to_numpy()
    std = grouped.std().replace(0, np.nan).reindex(slot).to_numpy()
    return (df - mean) / std


def snow_features(ds="camelses"):
    """Daily ERA5-Land snow per (gauge_id, date): `swe` (mm), and `melt7` / `melt30` = SWE lost over the past 7 / 30 days (< 0: snow built up)."""
    swe = load_timeseries([SWE], ds)[SWE]
    past = swe.groupby(level="gauge_id")
    return pd.DataFrame({"swe": swe, "melt7": past.shift(7) - swe, "melt30": past.shift(30) - swe})
