"""Basin NDVI from MODIS MOD13Q1 in Earth Engine (method validated in notebooks/03_ndvi_test_basins_EL.ipynb).

Call ee.Initialize() before using these functions.
"""

import ee
import pandas as pd


def mask_ndvi(image):
    """Real NDVI (x 0.0001), keeping only pixels with SummaryQA 0 (good) or 1 (marginal)."""
    qa = image.select("SummaryQA")
    keep = qa.gte(0).And(qa.lte(1))  # not just lte(1): -1 (no data) is also <= 1
    return image.select("NDVI").multiply(0.0001).updateMask(keep).set("system:time_start", image.get("system:time_start"))


def basin_stats(image, features):
    """For each basin in `features`: mean of the masked NDVI, number of kept pixels, number of all pixels."""
    reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)  # mean and count in one pass
    ndvi = mask_ndvi(image)  # first band -> its MODIS grid is used for the computation
    all_pixels = ee.Image.constant(1).rename("all")  # 1 everywhere, to count every pixel of the basin
    stats = ndvi.addBands(all_pixels).reduceRegions(features, reducer, tileScale=4)
    return stats.map(lambda f: f.set("date", image.date().format("YYYY-MM-dd")))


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
