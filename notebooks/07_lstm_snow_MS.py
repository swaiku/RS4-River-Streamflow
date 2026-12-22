"""Train the LSTM without and with snow and NDVI (Michael, role C). Results are read by 07_snow_ndvi_MS.ipynb.

Same basins, splits, network and seeds as Jérémy's 06_lstm.py. His two models without snow (A, A + NDVI) are trained again here,
so that all variants come from the same computer and also have scores per season and for the validation years.
Each finished model is saved in results/large/07_lstm/, so a stopped run continues where it stopped.
To train again, delete that folder.

On Windows with an NVIDIA card (the project installs the CPU version of PyTorch there), run from the repo root:
uv run --frozen --with "torch==2.14.1+cu130" --index https://download.pytorch.org/whl/cu130 python notebooks/07_lstm_snow_MS.py
"""

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import lstm
from src.features import ndvi_anomaly, snow_features
from src.model import add_ndvi, score_seasons

OUT = ROOT / "results/large/07_lstm"
SEEDS = [0, 1, 2]


def load_variants():
    swe = snow_features()[["swe"]]  # no melt columns: the LSTM sees the past year of SWE itself
    ndvi = add_ndvi(swe)
    seen = swe.assign(ndvi_seen=ndvi["ndvi"].where(ndvi["valid_pixel_fraction"] >= 0.5))
    return {
        "A": lstm.load_arrays(),
        "A + NDVI": lstm.load_arrays(ndvi=True),
        "S": lstm.load_arrays(extra=swe),
        "S + NDVI": lstm.load_arrays(ndvi=True, extra=swe),
        "S + NDVI seen": lstm.load_arrays(extra=seen),
        "S + NDVI anomaly": lstm.load_arrays(extra=swe.join(ndvi_anomaly())),
    }


def run(name, data, seed, out=OUT, **train_args):
    """Predictions of one model for the validation and test years, read from its file if it is already trained."""
    path = out / f"{name.replace(' ', '')}_seed{seed}.csv"
    if not path.exists():
        print(f"--- {name}, seed {seed}", flush=True)
        t0 = time.time()
        net = lstm.train(data, seed=seed, **train_args)
        pred = pd.concat({s: lstm.predict(net, data, s) for s in ("val", "test")}, names=["split"])
        out.mkdir(parents=True, exist_ok=True)
        pred.round(4).to_csv(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)  # the file only exists once it is complete
        print(f"done in {(time.time() - t0) / 60:.0f} min", flush=True)
    return pd.read_csv(path, index_col=["split", "gauge_id", "date"], parse_dates=["date"])


if __name__ == "__main__":
    print("device:", lstm.DEVICE, flush=True)
    variants = load_variants()
    scores = {}
    for seed in SEEDS:  # one seed of every variant first, so a partial run can already be compared
        for name, data in variants.items():
            for split, d in run(name, data, seed).groupby(level="split"):
                scores[(name, seed, split)] = score_seasons(d.droplevel("split"))
    pd.concat(scores, names=["model", "seed", "split"]).round(4).to_csv(ROOT / "results/07_lstm_snow_scores_MS.csv")
