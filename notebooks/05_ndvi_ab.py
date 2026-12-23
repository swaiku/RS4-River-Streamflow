import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))  # so that `src` is importable from notebooks/
    from src.camels import load_attributes, load_shapes, plot_basins
    from src.model import SPLITS, TARGET, add_ndvi, basin_groups, build_dataset, fit, keep_basins, score, split

    return (
        ROOT,
        SPLITS,
        TARGET,
        add_ndvi,
        basin_groups,
        build_dataset,
        fit,
        keep_basins,
        load_shapes,
        mo,
        pd,
        plot_basins,
        plt,
        score,
        split,
        wilcoxon,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 05 - Does NDVI improve the baseline? A/B on Spain (Jérémy, role B)

    Week 2: the meteo-only baseline of notebook 04 (**A**) against the same model with NDVI added (**B**).
    Everything else is identical: same 174 basins, same splits (train 2000–2013, val 2014–2016, test 2017–2020), same hyperparameters.

    NDVI comes from A's file `data/processed/ndvi_camels_es_modis.csv` (MODIS MOD13Q1, one value every 16 days).
    B adds the raw `ndvi` and `valid_pixel_fraction`. A third model (**C**, at the end) uses C's seasonal NDVI anomaly instead of raw NDVI.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## NDVI join check

    An NDVI value is only known from its `date` (end of its 16-day period): each day takes the last value already known,
    never a future one. Before the first MODIS date (2000-03-04): no value.
    """)


@app.cell
def _(add_ndvi, pd):
    _toy = pd.DataFrame(
        {"gauge_id": "camelses_1080", "date": pd.to_datetime(["2000-03-03", "2000-03-04", "2000-03-19", "2000-03-20"])}
    ).set_index(["gauge_id", "date"])
    _j = add_ndvi(_toy)["ndvi"]
    assert _j.iloc[0] != _j.iloc[0]  # NaN before the first date
    assert _j.iloc[1] == _j.iloc[2] != _j.iloc[3]  # 03-19 still uses the 03-04 value, 03-20 takes the next one
    _j


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Dataset
    """)


@app.cell
def _(TARGET, add_ndvi, build_dataset, keep_basins, split):
    df = add_ndvi(keep_basins(build_dataset()))
    feats_a = [c for c in df.columns if c not in (TARGET, "ndvi", "valid_pixel_fraction", "ndvi_anom")]
    feats_b = [*feats_a, "ndvi", "valid_pixel_fraction"]
    feats_c = [*feats_a, "ndvi_anom", "valid_pixel_fraction"]
    parts = split(df)
    print(f"{df.index.get_level_values('gauge_id').nunique()} basins | A: {len(feats_a)} features | B: {len(feats_b)} features")
    print(f"days without NDVI: {df['ndvi'].isna().mean():.2%} (mostly Jan–Feb 2000, before MODIS)")
    return df, feats_a, feats_b, feats_c, parts


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Training A, B and C with several seeds

    Scores move by about 0.01 from one run to the next (random subsampling of rows and features).
    So each model is trained with 3 seeds: a gain from NDVI only counts if it is larger than that noise.
    Per-basin test scores are saved to `results/05_ndvi_ab_scores.csv`.
    """)


@app.cell
def _(ROOT, feats_a, feats_b, feats_c, fit, parts, pd, score):
    SEEDS = [0, 1, 2]
    _res = {}
    for _seed in SEEDS:
        for _name, _feats in (("A baseline", feats_a), ("B + NDVI", feats_b), ("C + NDVI anomaly", feats_c)):
            _res[(_name, _seed)] = score(fit(parts, _feats, seed=_seed), parts["test"], _feats)
    scores = pd.concat(_res, names=["model", "seed"])
    scores.round(4).to_csv(ROOT / "results/05_ndvi_ab_scores.csv")
    scores.groupby(level=["model", "seed"])[["nse", "kge"]].median().round(3).unstack("model")
    return SEEDS, scores


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Is the gain larger than the noise?

    - **gain B − A:** median over basins of the per-basin difference, for each seed.
    - **noise A − A:** the same difference between two seeds of the baseline itself. This is what "no real change" looks like.
    """)


@app.cell
def _(SEEDS, pd, scores):
    _a, _b = scores.xs("A baseline", level="model"), scores.xs("B + NDVI", level="model")
    _rows = {f"gain B − A, seed {s}": (_b.loc[s] - _a.loc[s])[["nse", "kge"]].median() for s in SEEDS}
    _rows |= {f"noise A − A, seed {s} vs {t}": (_a.loc[t] - _a.loc[s])[["nse", "kge"]].median() for s, t in zip(SEEDS, SEEDS[1:])}
    pd.DataFrame(_rows).T.round(4)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Gain per basin

    Per-basin difference averaged over the seeds. Wilcoxon signed-rank test: is the median difference different from 0?
    Note: many basins are nested (A counts only 90 independent ones out of 269), so the 174 basins are not 174 independent results.
    """)


@app.cell
def _(ROOT, basin_groups, pd, scores, wilcoxon):
    _mean = scores.groupby(level=["model", "gauge_id"])[["nse", "kge"]].mean()
    delta = (_mean.loc["B + NDVI"] - _mean.loc["A baseline"]).add_prefix("d_")
    delta = delta.join(_mean.loc["A baseline"]["nse"].rename("nse_a"))
    _fragile = pd.read_csv(ROOT / "results/04_ndvi_fragile_basins_EL.csv")["gauge_id"]
    delta["group"] = basin_groups(delta.index)
    delta["fragile"] = delta.index.isin(_fragile)
    print(
        f"median ΔNSE {delta['d_nse'].median():+.4f}, ΔKGE {delta['d_kge'].median():+.4f} | "
        f"basins improved (NSE): {(delta['d_nse'] > 0).sum()} / {len(delta)} | "
        f"Wilcoxon p (NSE) = {wilcoxon(delta['d_nse']).pvalue:.3g}"
    )
    return (delta,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## By basin group, and without the fragile basins

    Groups from notebook 04: **regulated** (dams upstream, HydroATLAS degree of regulation > 0), **arid** (aridity > 1.3, not regulated),
    **humid** (the rest). The 9 **fragile** basins are those where the satellite often can't see the ground (snow), see A's notebook 04.
    """)


@app.cell
def _(delta, pd):
    def _summary(d):
        return pd.Series({
            "n": len(d),
            "median NSE A": d["nse_a"].median(),
            "median ΔNSE": d["d_nse"].median(),
            "median ΔKGE": d["d_kge"].median(),
            "share improved": (d["d_nse"] > 0).mean(),
        })

    _rows = {g: _summary(d) for g, d in delta.groupby("group")}
    _rows["all"] = _summary(delta)
    _rows["all without fragile"] = _summary(delta[~delta["fragile"]])
    _rows["fragile only"] = _summary(delta[delta["fragile"]])
    pd.DataFrame(_rows).T.round(3)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Where does NDVI help?

    Map of the per-basin ΔNSE (green = NDVI helps), and ΔNSE against the baseline NSE:
    does NDVI help most where the baseline is weak?
    """)


@app.cell
def _(delta, load_shapes, plot_basins, plt):
    _gdf = load_shapes().join(delta[["d_nse"]], how="inner").pipe(lambda g: g.iloc[g.to_crs(3035).area.argsort()[::-1]])
    _fig, _ax = plt.subplots(figsize=(7, 5.5))
    plot_basins(_gdf.assign(d_nse=_gdf["d_nse"].clip(-0.2, 0.2)), "d_nse", "Spain", _ax, 25830, cmap="RdYlGn", vmin=-0.2, vmax=0.2)
    _ax.set_title("ΔNSE test (B + NDVI − A baseline), clipped at ±0.2")
    _fig


@app.cell
def _(delta, plt):
    _fig, _ax = plt.subplots(figsize=(7, 4))
    for _g, _d in delta.groupby("group"):
        _ax.scatter(_d["nse_a"].clip(lower=-1), _d["d_nse"].clip(-0.5, 0.5), s=12, label=_g)
    _ax.axhline(0, color="k", lw=0.8)
    _ax.set(xlabel="baseline test NSE (clipped at -1)", ylabel="ΔNSE (clipped at ±0.5)")
    _ax.legend()
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## C: NDVI seasonal anomaly instead of raw NDVI

    Raw NDVI mostly repeats the season, which the model already knows from the date and the meteo.
    The **seasonal anomaly** (C's `seasonal_anomaly` in `src/features.py`) keeps only what is unusual:
    (NDVI − normal NDVI of that 16-day slot) / usual spread, with the normal computed on the train years 2000–2013.
    Dates where the satellite saw less than half the basin are left out, as in C's notebook 05.

    Same tests as for B: gain against A, basins improved, Wilcoxon, by group.
    """)


@app.cell
def _(basin_groups, pd, scores, wilcoxon):
    _mean = scores.groupby(level=["model", "gauge_id"])[["nse", "kge"]].mean()
    _groups = basin_groups(_mean.index.unique("gauge_id"))
    _rows = {}
    for _m in ("B + NDVI", "C + NDVI anomaly"):
        _d = _mean.loc[_m] - _mean.loc["A baseline"]
        _rows[_m] = pd.Series({
            "median ΔNSE": _d["nse"].median(),
            "median ΔKGE": _d["kge"].median(),
            "basins improved": (_d["nse"] > 0).sum(),
            "Wilcoxon p": wilcoxon(_d["nse"]).pvalue,
            **_d["nse"].groupby(_groups).median().add_prefix("ΔNSE ").to_dict(),
        })
    pd.DataFrame(_rows).T.round(4)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Why can the anomaly hurt? The test years are greener than the train years

    By construction the anomaly averages 0 on the train years. If it is far from 0 on later years,
    vegetation has changed (greening trend, or a change in the satellite data), and the model sees in 2017–2020
    values it rarely met in training.
    """)


@app.cell
def _(SPLITS, df, pd):
    _years = df.index.get_level_values("date").year
    pd.Series(
        {k: df["ndvi_anom"][(_years >= int(a)) & (_years <= int(b))].mean() for k, (a, b) in SPLITS.items()},
        name="mean NDVI anomaly (std units)",
    ).round(2)


if __name__ == "__main__":
    app.run()
