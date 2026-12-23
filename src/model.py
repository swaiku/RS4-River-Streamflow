"""B week 1: data pipeline, year-based splits, NSE/KGE, meteo-only LightGBM baseline.

Run in notebooks/04_baseline_es.py (marimo).
One global model over all kept basins (needed later for the Spain -> Switzerland transfer).
Target: streamflow on day t (mm/day), from meteo up to day t. No past streamflow as input,
otherwise the model just copies yesterday's flow and NDVI can't show any gain.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.camels import RAW, load_attributes, load_timeseries
from src.features import seasonal_anomaly

NDVI_FILE = RAW.parent / "processed/ndvi_camels_es_modis.csv"  # A's MODIS NDVI: gauge_id, date, ndvi, valid_pixel_fraction
SPLITS = {"train": ("2000", "2013"), "val": ("2014", "2016"), "test": ("2017", "2020")}
TARGET = "streamflow"
# ERA5-Land only (same source in Spain and Switzerland). Snow (SWE) is added by C, see plan week 1.
METEO = [
    "total_precipitation_sum",
    "temperature_2m_mean",
    "temperature_2m_min",
    "temperature_2m_max",
    "potential_evaporation_sum_FAO_PENMAN_MONTEITH",
    "surface_net_solar_radiation_mean",
]
SUMS = {"total_precipitation_sum": [3, 7, 30, 90, 180, 365]}  # rolling sums: catchment memory
MEANS = {c: [7, 30, 90] for c in ["temperature_2m_mean", "potential_evaporation_sum_FAO_PENMAN_MONTEITH"]}
STATIC = ["area", "p_mean", "pet_mean_FAO_PM", "aridity_FAO_PM", "frac_snow", "seasonality_FAO_PM", "high_prec_freq", "low_prec_freq"]
MAX_MISSING = 0.20  # shortcut: placeholder criterion from README, replace with C's basin list once fixed


def nse(obs, sim):
    return 1 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2)


def kge(obs, sim):
    r = np.corrcoef(obs, sim)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2)


def build_dataset(ds="camelses"):
    """(gauge_id, date) table with target, meteo, rolling features, day of year and static attributes."""
    ts = load_timeseries([TARGET, *METEO], ds)
    g = ts.groupby(level="gauge_id")
    feats = [ts]
    for c, wins in SUMS.items():
        feats += [g[c].transform(lambda s, w=w: s.rolling(w, min_periods=w).sum()).rename(f"{c}_sum{w}") for w in wins]
    for c, wins in MEANS.items():
        feats += [g[c].transform(lambda s, w=w: s.rolling(w, min_periods=w).mean()).rename(f"{c}_mean{w}") for w in wins]
    df = pd.concat(feats, axis=1)  # rolling windows look backwards only -> no leakage into the past splits

    doy = df.index.get_level_values("date").day_of_year
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df = df.join(load_attributes(ds)[STATIC], on="gauge_id")
    return df.loc[(slice(None), slice(SPLITS["train"][0], SPLITS["test"][1])), :]


def keep_basins(df):
    missing = df[TARGET].isna().groupby(level="gauge_id").mean()
    return df[df.index.get_level_values("gauge_id").isin(missing.index[missing < MAX_MISSING])]


def split(df):
    dates = df.index.get_level_values("date")
    return {k: df[(dates >= a) & (dates <= f"{b}-12-31")] for k, (a, b) in SPLITS.items()}  # by year, never random


def add_ndvi(df, path=NDVI_FILE, min_valid=0.5):
    """Join A's NDVI to the daily table: each value is used from its `date` (end of its 16-day period) until the next one.

    Backward as-of join only, so a day never sees an NDVI value from its future. Before the first MODIS date: NaN.
    Adds `ndvi_anom`: C's seasonal anomaly (src/features.py, train-years climatology per 16-day slot),
    computed on dates where the satellite saw at least `min_valid` of the basin, as in C's notebook 05.
    """
    ndvi = pd.read_csv(path, parse_dates=["date"])
    wide = ndvi.pivot(index="date", columns="gauge_id", values="ndvi")
    seen = ndvi.pivot(index="date", columns="gauge_id", values="valid_pixel_fraction") >= min_valid
    anom = seasonal_anomaly(wide.where(seen), train_end=f"{SPLITS['train'][1]}-12-31").stack().rename("ndvi_anom")
    ndvi = ndvi.join(anom, on=["date", "gauge_id"]).sort_values("date")
    out = pd.merge_asof(df.reset_index().sort_values("date"), ndvi, on="date", by="gauge_id", direction="backward")
    return out.set_index(["gauge_id", "date"]).sort_index()


def fit(parts, features, seed=0):
    tr, va = (parts[k].dropna(subset=[TARGET]) for k in ("train", "val"))
    model = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
    model.fit(tr[features], tr[TARGET], eval_set=[(va[features], va[TARGET])], callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def score(model, df, features):
    """NSE and KGE per basin on the observed days of `df`."""
    return score_sim(df.dropna(subset=[TARGET]).assign(sim=lambda d: model.predict(d[features])))


def score_sim(df):
    """NSE and KGE per basin from a (gauge_id, date) table with observed TARGET and simulated `sim` columns."""
    return df.groupby(level="gauge_id").apply(lambda d: pd.Series({"nse": nse(d[TARGET], d["sim"]), "kge": kge(d[TARGET], d["sim"]), "n_days": len(d)}))


def score_seasons(df):
    """score_sim for all days ("all") and per season (DJF, MAM, JJA, SON). NSE is empty where the observed flow never changes (dry river)."""
    season = df.index.get_level_values("date").month.map(lambda m: ["DJF", "MAM", "JJA", "SON"][m % 12 // 3])
    parts = {"all": score_sim(df), **{s: score_sim(d) for s, d in df.groupby(season)}}
    return pd.concat(parts, names=["season"]).replace([np.inf, -np.inf], np.nan)


def basin_groups(gauge_ids, ds="camelses"):
    """regulated (dams upstream, HydroATLAS dor > 0), else arid (aridity > 1.3), else humid. See notebook 04."""
    a = load_attributes(ds).reindex(gauge_ids)
    return pd.Series(np.where(a["dor_pc_pva"] > 0, "regulated", np.where(a["aridity_FAO_PM"] > 1.3, "arid", "humid")), index=a.index, name="group")

