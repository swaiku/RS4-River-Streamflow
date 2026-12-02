"""Loaders for CAMELS-ES and CAMELS-CH (Caravan format: streamflow in mm/day, SWE in mm)."""

import urllib.request
from pathlib import Path

import geopandas as gpd
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data/raw"
ROOTS = {
    "camelses": RAW / "camels_es/v110",
    "camelsch": RAW / "caravan_ch/Caravan_extension_CH/Caravan_extension_CH",
}
CH_STATIC = RAW / "camels_ch/camels_ch/static_attributes"


def load_attributes(ds="camelses"):
    d = ROOTS[ds] / "attributes" / ds
    files = [f"attributes_{k}_{ds}.csv" for k in ("other", "caravan", "hydroatlas")]
    return pd.concat([pd.read_csv(d / f, index_col="gauge_id") for f in files], axis=1)


def load_timeseries(cols, ds="camelses"):
    """Daily series for all basins, indexed by (gauge_id, date)."""
    paths = sorted((ROOTS[ds] / "timeseries/csv" / ds).glob("*.csv"))
    frames = {p.stem: pd.read_csv(p, usecols=["date", *cols], parse_dates=["date"], index_col="date") for p in paths}
    return pd.concat(frames, names=["gauge_id"])


def load_shapes(ds="camelses"):
    return gpd.read_file(ROOTS[ds] / f"shapefiles/{ds}/{ds}_basin_shapes.shp").set_index("gauge_id")


def load_ch_static():
    """Original CAMELS-CH attributes (glaciers, reservoirs, land cover...), ids as 'camelsch_<id>' to match Caravan."""
    frames = [pd.read_csv(f, skiprows=1, encoding="latin-1", index_col="gauge_id") for f in sorted(CH_STATIC.glob("*.csv"))]
    df = pd.concat(frames, axis=1)
    df = df.loc[:, ~df.columns.duplicated()]  # country/gauge_name/area repeat across files
    df.index = "camelsch_" + df.index.astype(str)
    return df


NE_URL = "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip"


def load_countries():
    """Natural Earth country borders (EPSG:4326), downloaded to data/raw on first use."""
    path = RAW / "natural_earth/ne_50m_admin_0_countries.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(NE_URL, path)
    return gpd.read_file(path)


def plot_basins(gdf, column, country, ax, crs, **kw):
    """Basins coloured by `column` over the national border, in a metric CRS so shapes aren't stretched."""
    x0, y0, x1, y1 = gdf.total_bounds
    world = load_countries().cx[x0 - 5 : x1 + 5, y0 - 5 : y1 + 5].to_crs(crs)
    home = world[world["NAME"] == country]
    mainland = home.explode().pipe(lambda g: g[g.area == g.area.max()])  # drop islands (e.g. Canaries) from the zoom
    gdf = gdf.to_crs(crs)

    world.plot(ax=ax, color="0.94", edgecolor="0.6", linewidth=0.5)
    gdf.plot(column=column, ax=ax, legend=True, edgecolor="k", linewidth=0.1, **kw)
    home.boundary.plot(ax=ax, color="k", linewidth=1.2)

    x0, y0, x1, y1 = pd.concat([mainland.geometry, gdf.geometry]).total_bounds
    pad = 0.03 * max(x1 - x0, y1 - y0)
    ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad))
    ax.set_axis_off()
