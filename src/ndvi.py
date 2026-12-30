"""Basin NDVI from MODIS MOD13Q1 in Earth Engine (method validated in notebooks/03_ndvi_test_basins_EL.ipynb).

Call ee.Initialize() before using these functions.
"""

import time
from pathlib import Path

import ee
import geemap
import pandas as pd


def mask_ndvi(image):
    """Real NDVI (x 0.0001), keeping only pixels with SummaryQA 0 (good) or 1 (marginal)."""
    qa = image.select("SummaryQA")
    keep = qa.gte(0).And(qa.lte(1))  # not just lte(1): -1 (no data) is also <= 1
    return image.select("NDVI").multiply(0.0001).updateMask(keep).set("system:time_start", image.get("system:time_start"))


def basin_stats(image, features, tile_scale=4):
    """For each basin in `features`: mean of the masked NDVI, number of kept pixels, number of all pixels.

    tile_scale: higher = smaller pieces of work (less memory, slower), same result.
    """
    reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)  # mean and count in one pass
    ndvi = mask_ndvi(image)  # first band -> its MODIS grid is used for the computation
    all_pixels = ee.Image.constant(1).rename("all")  # 1 everywhere, to count every pixel of the basin
    stats = ndvi.addBands(all_pixels).reduceRegions(features, reducer, tileScale=tile_scale)
    # setGeometry(None): don't send the outline back for every date (too heavy for detailed outlines)
    return stats.map(lambda f: f.setGeometry(None).set("date", image.date().format("YYYY-MM-dd")))


def to_table(stats):
    """Earth Engine result -> pandas table in the deliverable format (+ name and pixel count to check)."""
    p = pd.DataFrame([f["properties"] for f in stats.getInfo()["features"]])
    return pd.DataFrame({
        "gauge_id": p["gauge_id"],
        "gauge_name": p["gauge_name"],
        "date": p["date"],
        "ndvi": p.get("NDVI_mean"),  # missing when no pixel is left -> NaN
        "valid_pixel_fraction": p["NDVI_count"] / p["all_count"],
        "n_pixels": p["all_count"],
    })


def end_of_period(start):
    """Last day of a 16-day period: start + 15 days, but the last period of a year stops on 31 December."""
    start = pd.to_datetime(start)
    year_end = pd.to_datetime(start.dt.year.astype(str) + "-12-31")
    end = start + pd.Timedelta(days=15)
    return end.where(end <= year_end, year_end)


def basin_series(basin, collection, tile_scale=4):
    """All dates of `collection` for one basin, date = end of period.

    basin: GeoDataFrame with 1 row, index gauge_id, column gauge_name (EPSG:4326).
    """
    fc = geemap.geopandas_to_ee(basin[["gauge_name", "geometry"]].reset_index())  # keep gauge_id as a column
    table = to_table(collection.map(lambda image: basin_stats(image, fc, tile_scale)).flatten())
    table["date"] = end_of_period(table["date"])
    return table


def run_basins(basins, collection, cache_dir, tile_scale=4):
    """basin_series for every basin, one request per basin, each saved as <cache_dir>/<gauge_id>.csv.

    A basin already in the cache is read from its file, not computed again, so a stopped run
    restarts where it stopped. A basin that fails is reported and skipped (run again to retry).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts, failed = [], []
    for i, gid in enumerate(basins.index, 1):
        path = cache_dir / f"{gid}.csv"
        if path.exists():
            parts.append(pd.read_csv(path, parse_dates=["date"]))
            continue
        t0 = time.time()
        try:
            table = basin_series(basins.loc[[gid]], collection, tile_scale)
        except ee.EEException as err:  # e.g. timeout or out of memory: keep going with the other basins
            failed.append(gid)
            print(f"{i}/{len(basins)} {gid} FAILED: {err}")
            continue
        table.to_csv(path, index=False)  # written only when the basin is complete
        parts.append(table)
        print(f"{i}/{len(basins)} {gid} {basins.loc[gid, 'gauge_name']}: {time.time() - t0:.0f} s")
    if failed:
        print("Failed basins:", failed)
    return pd.concat(parts, ignore_index=True)
