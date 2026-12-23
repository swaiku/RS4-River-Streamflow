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
    import torch
    from scipy.stats import wilcoxon

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))  # so that `src` is importable from notebooks/
    from src import lstm
    from src.model import TARGET, basin_groups, score_sim

    return (
        ROOT,
        TARGET,
        basin_groups,
        lstm,
        mo,
        np,
        pd,
        plt,
        score_sim,
        torch,
        wilcoxon,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 06 - LSTM with and without NDVI (Jérémy, role B)

    After the 16.12 meeting, the profs asked to start with **time-series models**. This notebook trains an LSTM
    (code in `src/lstm.py`) and runs the same A/B test as notebook 05 with LightGBM:

    - **A:** daily ERA5-Land meteo + static attributes.
    - **B:** the same + `ndvi` and `valid_pixel_fraction` from A's MODIS file.
    - **C:** the same as B but with C's seasonal NDVI anomaly (`ndvi_anom`, see notebook 05) instead of raw NDVI.

    Same 174 basins, same splits (train 2000–2013, val 2014–2016, test 2017–2020), same target (streamflow on day *t*, mm/day).
    Choices still open in the team (time step, snowy basins) are kept as in notebook 05:
    daily time step with the last known NDVI value, all basins kept with `valid_pixel_fraction` as an input.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## GPU

    PyTorch ROCm build (AMD GPU). ROCm shows the GPU through the `cuda` API, so `cuda` here means the AMD card.
    Without a GPU the code runs on CPU, but much slower.
    """)


@app.cell
def _(lstm, torch):
    print(f"torch {torch.__version__}, device: {lstm.DEVICE}", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data and normalisation

    Unlike LightGBM, an LSTM needs inputs on the same scale. Every input (meteo, NDVI, static attributes) and the target
    are standardised (mean 0, std 1) with the mean and std of the **training years only**, so nothing from 2014–2020 leaks into training.

    For each day *t* the LSTM reads the **365 previous days** (window ending on *t*). The data starts in 1999 so that 2000 already has a full year behind it.
    """)


@app.cell
def _(lstm, np):
    data_a, data_b, data_c = lstm.load_arrays(), lstm.load_arrays(lstm.NDVI_COLS), lstm.load_arrays(lstm.ANOM_COLS)
    _train = (data_b["dates"] >= "2000") & (data_b["dates"] <= "2013-12-31")
    _n_dyn = len(data_b["features"]) - len(lstm.STATIC)
    assert np.allclose(data_b["x"][:, _train, :_n_dyn].mean(axis=(0, 1)), 0, atol=0.02)  # train mean ~0 (NaN filled with 0)
    print(f"{len(data_b['basins'])} basins, {len(data_b['dates'])} days, A: {data_a['x'].shape[2]} inputs, B: {data_b['x'].shape[2]} inputs")
    print({s: len(lstm.samples(data_b, s)[0]) for s in ("train", "val", "test")}, "(basin, day) samples")
    return data_a, data_b, data_c


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## No future in the input window

    The window for day *t* must end on *t* and start 364 days before.
    """)


@app.cell
def _(data_b, lstm, np):
    _w = lstm.Windows(data_b)
    _xb, _, _ = _w.batch(np.array([3]), np.array([1000]))
    assert np.allclose(_xb[0, -1].cpu().numpy(), data_b["x"][3, 1000])  # last step = day t
    assert np.allclose(_xb[0, 0].cpu().numpy(), data_b["x"][3, 1000 - 364])  # first step = t - 364
    print("window check ok")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Training A and B, 3 seeds each

    LSTM with 128 hidden units, random batches of 256 (basin, day) windows, up to 80 epochs.
    The learning rate is halved when the validation loss stops improving for 3 epochs, and training stops after 10 epochs without improvement.
    (A first run with 30 epochs and a fixed learning rate was unstable: scores moved by ±0.05 between seeds.)
    The loss is the **NSE loss**: the squared error of each basin is divided by the variance of its flow,
    so small dry basins count as much as large wet ones (it is the NSE we evaluate).

    About 20–40 minutes per model on the GPU, so 2–4 hours for the 6 models. The per-basin test scores are saved to
    `results/06_lstm_scores.csv` and the daily test predictions to `results/large/06_lstm_test_predictions.csv` (not in Git, too big).
    Both are **read from these files** when they exist. To train again, delete them and rerun this cell.
    """)


@app.cell
def _(ROOT, data_a, data_b, data_c, lstm, pd, score_sim):
    SEEDS = [0, 1, 2]
    _models = {"A baseline": data_a, "B + NDVI": data_b, "C + NDVI anomaly": data_c}
    _path, _pred_path = ROOT / "results/06_lstm_scores.csv", ROOT / "results/large/06_lstm_test_predictions.csv"
    _parts = [pd.read_csv(_pred_path, index_col=["model", "seed", "gauge_id", "date"], parse_dates=["date"])] if _pred_path.exists() else []
    _done = set(_parts[0].index.droplevel(["gauge_id", "date"]).unique()) if _parts else set()
    _todo = [(_name, _seed) for _seed in SEEDS for _name in _models if (_name, _seed) not in _done]
    print(f"{len(_done)} (model, seed) read from {_pred_path.name}, {len(_todo)} to train")
    for _name, _seed in _todo:  # only the missing ones: adding a model doesn't retrain the others
        print(f"--- {_name}, seed {_seed}", flush=True)
        _p = lstm.predict(lstm.train(_models[_name], seed=_seed), _models[_name], "test")
        _parts.append(pd.concat({(_name, _seed): _p}, names=["model", "seed"]))
    preds = pd.concat(_parts).sort_index()
    if _todo or not _path.exists():
        _pred_path.parent.mkdir(exist_ok=True)
        preds.round(4).to_csv(_pred_path)
        preds.groupby(level=["model", "seed"]).apply(lambda d: score_sim(d.droplevel(["model", "seed"]))).round(4).to_csv(_path)
    scores = pd.read_csv(_path, index_col=["model", "seed", "gauge_id"])
    scores.groupby(level=["model", "seed"])[["nse", "kge"]].median().round(3).unstack("model")
    return SEEDS, preds, scores


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Is the NDVI gain larger than the noise?

    As in notebook 05: **gain B − A** per seed (median over basins of the per-basin difference),
    against **noise A − A** (the same difference between two seeds of the model without NDVI).
    """)


@app.cell
def _(SEEDS, pd, scores):
    _a, _b = scores.xs("A baseline", level="model"), scores.xs("B + NDVI", level="model")
    _rows = {f"gain B − A, seed {s}": (_b.loc[s] - _a.loc[s])[["nse", "kge"]].median() for s in SEEDS}
    _rows |= {f"noise A − A, seed {s} vs {t}": (_a.loc[t] - _a.loc[s])[["nse", "kge"]].median() for s, t in zip(SEEDS, SEEDS[1:])}
    pd.DataFrame(_rows).T.round(4)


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
    ## LSTM against LightGBM

    Median test NSE / KGE of the four models (each averaged over its 3 seeds per basin), for all basins and by group
    (groups from notebook 04: regulated, arid, humid). LightGBM scores come from `results/05_ndvi_ab_scores.csv`.
    """)


@app.cell
def _(ROOT, basin_groups, pd, scores):
    _lgb = pd.read_csv(ROOT / "results/05_ndvi_ab_scores.csv", index_col=["model", "seed", "gauge_id"])
    both = pd.concat(
        {
            "LightGBM": _lgb.groupby(level=["model", "gauge_id"])[["nse", "kge"]].mean(),
            "LSTM": scores.groupby(level=["model", "gauge_id"])[["nse", "kge"]].mean(),
        },
        names=["family"],
    )
    both = both.join(basin_groups(both.index.unique("gauge_id")), on="gauge_id")
    _all = both.groupby(level=["family", "model"])[["nse", "kge"]].median()
    _by_group = both.groupby([both.index.get_level_values("family"), both.index.get_level_values("model"), "group"])["nse"].median().unstack("group")
    _all.join(_by_group.add_prefix("NSE ")).round(3)
    return (both,)


@app.cell
def _(both, plt):
    _x = both.xs(("LightGBM", "A baseline"), level=["family", "model"])["nse"]
    _y = both.xs(("LSTM", "A baseline"), level=["family", "model"])["nse"]
    _fig, _ax = plt.subplots(figsize=(5, 5))
    _ax.scatter(_x.clip(lower=-1), _y.reindex(_x.index).clip(lower=-1), s=10)
    _ax.plot([-1, 1], [-1, 1], "k", lw=0.8)
    _ax.set(xlabel="LightGBM test NSE (clipped at -1)", ylabel="LSTM test NSE (clipped at -1)", title="Without NDVI, per basin (above the line: LSTM better)")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Hydrographs

    Observed vs simulated streamflow in the test years, LSTM without and with NDVI (mean of the 3 seeds),
    for the best, median and worst basin of the LSTM without NDVI, and for PORCUNA (camelses_5142), the worst basin of LightGBM in notebook 04.
    """)


@app.cell
def _(TARGET, plt, preds, scores):
    _sim = preds.groupby(level=["model", "gauge_id", "date"])["sim"].mean().unstack("model")
    _obs = preds.xs(("A baseline", 0), level=["model", "seed"])[TARGET]
    _ranked = scores.xs("A baseline", level="model").groupby(level="gauge_id")["nse"].mean().sort_values()
    _picks = {"best": _ranked.index[-1], "median": _ranked.index[len(_ranked) // 2], "worst": _ranked.index[0], "PORCUNA": "camelses_5142"}
    if _picks["worst"] == _picks["PORCUNA"]:
        del _picks["PORCUNA"]  # Porcuna is also the LSTM's worst basin: don't draw it twice
    _fig, _axes = plt.subplots(len(_picks), 1, figsize=(11, 10), sharex=True)
    for _ax, (_label, _gid) in zip(_axes, _picks.items()):
        _ax.plot(_obs.xs(_gid).index, _obs.xs(_gid), lw=0.8, color="k", label="observed")
        for _m in ("A baseline", "B + NDVI"):
            _ax.plot(_sim.xs(_gid).index, _sim.xs(_gid)[_m], lw=0.8, label=f"LSTM {_m}")
        _ax.set(ylabel="mm/day", title=f"{_label}: {_gid} (NSE without NDVI {_ranked[_gid]:.2f})")
    _axes[0].legend()
    _fig


if __name__ == "__main__":
    app.run()
