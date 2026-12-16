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

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))  # so that `src` is importable from notebooks/
    from src.camels import load_attributes, load_shapes, plot_basins
    from src.model import TARGET, build_dataset, fit, keep_basins, kge, nse, score, split

    return (
        ROOT,
        TARGET,
        build_dataset,
        fit,
        keep_basins,
        kge,
        load_attributes,
        load_shapes,
        mo,
        np,
        nse,
        pd,
        plot_basins,
        plt,
        score,
        split,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 04 - Baseline Spain and Switzerland (Jérémy, role B)

    Week 1: meteo-only LightGBM on CAMELS-ES, NSE and KGE per basin.
    Pipeline code is in `src/model.py`. Data: CAMELS-ES v1.1.0 unzipped to `data/raw/camels_es/`.

    - **Target:** streamflow on day *t* (mm/day), from ERA5-Land meteo up to day *t*. No past streamflow as input.
    - **Splits by year:** train 2000–2013 · val 2014–2016 · test 2017–2020.
    - **One global model** over all kept basins (needed later for the transfer to Switzerland).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Metric check

    Perfect prediction gives NSE = KGE = 1, predicting the mean gives NSE = 0.
    """)


@app.cell
def _(kge, np, nse):
    _o = np.array([1.0, 2, 3])
    assert np.isclose(nse(_o, _o), 1) and np.isclose(kge(_o, _o), 1)
    assert np.isclose(nse(_o, np.full(3, 2.0)), 0)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Dataset

    Meteo of the day, rolling precipitation sums (3–365 days), rolling temperature and PET means (7–90 days),
    day of year and static attributes. Basins kept: < 20 % missing streamflow (placeholder until C's basin list).
    """)


@app.cell
def _(TARGET, build_dataset, keep_basins, split):
    df = keep_basins(build_dataset())
    features = [c for c in df.columns if c != TARGET]
    parts = split(df)
    print(f"{df.index.get_level_values('gauge_id').nunique()} basins, {len(features)} features")
    features
    return features, parts


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Training

    LightGBM with early stopping on the validation years.
    """)


@app.cell
def _(features, fit, parts):
    model = fit(parts, features)
    print(f"best iteration: {model.best_iteration_}")
    return (model,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Scores

    Median NSE and KGE over the basins, saved per basin to `results/04_baseline_es_scores.csv`.
    """)


@app.cell
def _(ROOT, features, model, parts, pd, score):
    scores = pd.concat({k: score(model, parts[k], features) for k in ("val", "test")}, names=["split"])
    scores.round(4).to_csv(ROOT / "results/04_baseline_es_scores.csv")
    scores.groupby(level="split")[["nse", "kge"]].median().round(3)
    return (scores,)


@app.cell
def _(plt, scores):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for _ax, _m in zip(_axes, ["nse", "kge"]):
        scores.loc["test", _m].clip(lower=-1).hist(bins=40, ax=_ax)
        _ax.set(xlabel=f"{_m.upper()} test 2017–2020 (clipped at -1)", ylabel="basins")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Where does the baseline work?

    Test NSE per basin on the map, and against aridity and basin area (snow fraction is ~0 almost everywhere in Spain).
    Basins where the meteo-only model is weak are where NDVI has the most room to help.
    """)


@app.cell
def _(load_attributes, load_shapes, plot_basins, plt, scores):
    attrs = load_attributes()
    test = scores.loc["test"].join(attrs[["aridity_FAO_PM", "frac_snow", "area"]])
    _fig, _ax = plt.subplots(figsize=(7, 5.5))
    plot_basins(load_shapes().join(test[["nse"]], how="inner").assign(nse=lambda g: g["nse"].clip(lower=0)).pipe(lambda g: g.iloc[g.to_crs(3035).area.argsort()[::-1]]), "nse", "Spain", _ax, 25830, cmap="RdYlGn", vmin=0, vmax=1)
    _ax.set_title("Baseline test NSE 2017–2020 (clipped at 0)")
    _fig
    return (test,)


@app.cell
def _(plt, test):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for _ax, _c in zip(_axes, ["aridity_FAO_PM", "area"]):
        _ax.scatter(test[_c], test["nse"].clip(lower=-1), s=10)
        _ax.set(xlabel=_c, ylabel="test NSE (clipped at -1)", xscale="log" if _c == "area" else "linear")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Hydrographs

    Observed vs simulated streamflow in the test years for the best, median and worst basin (by NSE).
    """)


@app.cell
def _(TARGET, features, model, parts, plt, test):
    _ranked = test["nse"].sort_values()
    _picks = {"best": _ranked.index[-1], "median": _ranked.index[len(_ranked) // 2], "worst": _ranked.index[0]}
    _fig, _axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for _ax, (_label, _gid) in zip(_axes, _picks.items()):
        _d = parts["test"].xs(_gid, level="gauge_id")
        _ax.plot(_d.index, _d[TARGET], lw=0.8, label="observed")
        _ax.plot(_d.index, model.predict(_d[features]), lw=0.8, label="simulated")
        _ax.set(ylabel="mm/day", title=f"{_label}: {_gid} (NSE {_ranked[_gid]:.2f})")
    _axes[0].legend()
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Feature importance

    Total gain per feature: what the baseline relies on.
    """)


@app.cell
def _(features, model, pd, plt):
    _imp = pd.Series(model.booster_.feature_importance("gain"), index=features).sort_values()
    _fig, _ax = plt.subplots(figsize=(7, 7))
    (_imp / _imp.sum()).plot.barh(ax=_ax)
    _ax.set(xlabel="share of total gain")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Switzerland: does the baseline work there?

    Same pipeline on Caravan CH (CAMELS-CH in Caravan format, `data/raw/caravan_ch/`), same splits and features. Two setups:

    - **CH only:** a model trained and tested on Swiss basins.
    - **Zero-shot ES → CH:** the Spanish model above, applied to Swiss basins without retraining (week 3, step 1).
    """)


@app.cell
def _(TARGET, build_dataset, fit, keep_basins, split):
    df_ch = keep_basins(build_dataset("camelsch"))
    parts_ch = split(df_ch)
    model_ch = fit(parts_ch, [c for c in df_ch.columns if c != TARGET])
    print(f"{df_ch.index.get_level_values('gauge_id').nunique()} Swiss basins kept, best iteration {model_ch.best_iteration_}")
    return model_ch, parts_ch


@app.cell
def _(ROOT, features, model, model_ch, parts, parts_ch, pd, score):
    scores_ch = pd.concat(
        {
            "ES only": score(model, parts["test"], features),
            "CH only": score(model_ch, parts_ch["test"], features),
            "zero-shot ES -> CH": score(model, parts_ch["test"], features),
        },
        names=["setup"],
    )
    scores_ch.round(4).to_csv(ROOT / "results/04_baseline_ch_scores.csv")
    _g = scores_ch.groupby(level="setup", sort=False)
    _g[["nse", "kge"]].median().round(3).assign(n_basins=_g.size(), n_nse_below_0=_g["nse"].apply(lambda s: (s < 0).sum()))
    return (scores_ch,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Why does the zero-shot transfer fail?

    KGE splits the error: correlation *r* (timing), variability ratio and volume ratio (simulated / observed mean).
    Timing is roughly right, but the Spanish model overestimates the volume: it never saw snow
    (snow fraction ~0 in Spain), so it turns winter precipitation into streamflow right away instead of storing it until the melt.
    """)


@app.cell
def _(TARGET, features, model, np, parts_ch, pd):
    _t = parts_ch["test"].dropna(subset=[TARGET])
    _t = _t.assign(sim=model.predict(_t[features]))
    _parts = _t.groupby(level="gauge_id").apply(
        lambda d: pd.Series({
            "r (timing)": np.corrcoef(d[TARGET], d["sim"])[0, 1],
            "variability ratio": d["sim"].std() / d[TARGET].std(),
            "volume ratio": d["sim"].mean() / d[TARGET].mean(),
        })
    )
    _parts.median().round(2).rename("zero-shot ES -> CH, median over basins")


@app.cell
def _(load_attributes, pd):
    pd.DataFrame({ds: load_attributes(ds)[["p_mean", "frac_snow", "aridity_FAO_PM"]].median() for ds in ("camelses", "camelsch")}).round(2)


@app.cell
def _(load_shapes, plot_basins, plt, scores_ch):
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for _ax, _setup in zip(_axes, ["CH only", "zero-shot ES -> CH"]):
        _gdf = load_shapes("camelsch").join(scores_ch.loc[_setup, ["nse"]], how="inner").assign(nse=lambda g: g["nse"].clip(lower=0)).pipe(lambda g: g.iloc[g.to_crs(3035).area.argsort()[::-1]])
        plot_basins(_gdf, "nse", "Switzerland", _ax, 2056, cmap="RdYlGn", vmin=0, vmax=1)
        _ax.set_title(f"{_setup}: test NSE 2017–2020 (clipped at 0)")
    _fig


if __name__ == "__main__":
    app.run()
