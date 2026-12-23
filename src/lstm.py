"""LSTM for daily streamflow (B, after the 16.12 meeting: time-series models first).

One global LSTM over all kept basins: for day t it reads the previous SEQ_LEN days of daily meteo
(+ NDVI forward-filled, as in src/model.add_ndvi) and the static attributes, and predicts streamflow on day t.
Same basins, splits and target as the LightGBM baseline, so scores are directly comparable.
Normalisation (the profs' point): every input is standardised with mean/std of the TRAINING years only.
Run in notebooks/06_lstm.py.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.camels import load_attributes, load_timeseries
from src.model import METEO, SPLITS, STATIC, TARGET, add_ndvi, keep_basins

SEQ_LEN = 365
WARMUP_START = "1999-01-01"  # one year of meteo before 2000, so the first training day has a full input window
NDVI_COLS = ["ndvi", "valid_pixel_fraction"]
ANOM_COLS = ["ndvi_anom", "valid_pixel_fraction"]  # NDVI seasonal anomaly instead of raw NDVI
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # ROCm builds also expose AMD GPUs as "cuda"


def load_arrays(ndvi_cols=(), ds="camelses", extra=None):
    """Dense arrays for the LSTM: x (basins, days, features) standardised, y (basins, days) standardised, + metadata.

    ndvi_cols: NDVI columns from src.model.add_ndvi to add as inputs, e.g. NDVI_COLS or ANOM_COLS; empty = meteo only.
    extra: optional (gauge_id, date) table of more daily inputs (e.g. snow, see src.features); a missing value becomes the training mean.
    """
    ts = load_timeseries([TARGET, *METEO], ds).loc[(slice(None), slice(WARMUP_START, SPLITS["test"][1])), :]
    basins = keep_basins(ts.loc[(slice(None), slice(SPLITS["train"][0], None)), :]).index.unique("gauge_id")  # same 174 as LightGBM
    ts = ts[ts.index.get_level_values("gauge_id").isin(basins)]
    if ndvi_cols:
        ts = add_ndvi(ts)
    if extra is not None:
        ts = ts.join(extra)
    dyn = [*METEO, *ndvi_cols, *(extra.columns if extra is not None else [])]
    dates = pd.date_range(WARMUP_START, f"{SPLITS['test'][1]}-12-31")
    cube = np.stack([ts.xs(b)[[*dyn, TARGET]].reindex(dates).to_numpy(np.float32) for b in basins])  # (B, T, F+1)
    x_dyn, y = cube[..., :-1], cube[..., -1]

    train = (dates >= SPLITS["train"][0]) & (dates <= f"{SPLITS['train'][1]}-12-31")
    mu, sd = np.nanmean(x_dyn[:, train], axis=(0, 1)), np.nanstd(x_dyn[:, train], axis=(0, 1))
    x_dyn = np.nan_to_num((x_dyn - mu) / sd)  # missing NDVI (before 2000-03-04) -> 0 = the training mean
    st = load_attributes(ds).loc[basins, STATIC].to_numpy(np.float32)
    st = (st - st.mean(0)) / st.std(0)
    x = np.concatenate([x_dyn, np.repeat(st[:, None], len(dates), axis=1)], axis=2)

    y_mu, y_sd = np.nanmean(y[:, train]), np.nanstd(y[:, train])
    y_n = (y - y_mu) / y_sd
    basin_sd = np.nanstd(y_n[:, train], axis=1)  # for the NSE loss: every basin weighs the same, whatever its flow size
    return {"x": x, "y": y_n, "y_mu": y_mu, "y_sd": y_sd, "basin_sd": basin_sd, "basins": basins, "dates": dates, "features": [*dyn, *STATIC]}


def samples(data, split):
    """(basin, day) pairs of `split` with an observed target and a full input window."""
    a, b = SPLITS[split]
    in_split = (data["dates"] >= a) & (data["dates"] <= f"{b}-12-31")
    in_split[: SEQ_LEN - 1] = False
    bi, ti = np.nonzero(in_split[None, :] & ~np.isnan(data["y"]))
    return bi, ti


class Net(nn.Module):
    def __init__(self, n_features, hidden=128, dropout=0.4):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)  # prediction for the last day of the window


class Windows:
    """Arrays on the GPU; cuts the SEQ_LEN-day windows on the fly (no huge pre-built tensor)."""

    def __init__(self, data):
        self.x = torch.tensor(data["x"], device=DEVICE)
        self.y = torch.tensor(np.nan_to_num(data["y"]), device=DEVICE)
        self.w = torch.tensor(1 / (data["basin_sd"] + 0.1) ** 2, device=DEVICE, dtype=torch.float32)
        self.offsets = torch.arange(-SEQ_LEN + 1, 1, device=DEVICE)

    def batch(self, bi, ti):
        bi, ti = torch.as_tensor(bi, device=DEVICE), torch.as_tensor(ti, device=DEVICE)
        return self.x[bi[:, None], ti[:, None] + self.offsets], self.y[bi, ti], self.w[bi]  # window ends on day t: no future input


def nse_loss(pred, y, w):
    return (w * (pred - y) ** 2).mean()


def train(data, seed=0, epochs=80, iters=400, batch=256, lr=1e-3, patience=10, log=print):
    """Random (basin, day) windows of the training years; early stopping on the validation loss.

    The learning rate is halved when the validation loss stalls for 3 epochs: first run (30 epochs, fixed rate)
    stopped some seeds too early and others still improving, so scores moved by +-0.05 between seeds.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    win = Windows(data)
    net = Net(win.x.shape[2]).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    tr, va = samples(data, "train"), samples(data, "val")
    k = rng.choice(len(va[0]), size=min(40_000, len(va[0])), replace=False)  # fixed val subset: full val costs 12 s per epoch
    va = (va[0][k], va[1][k])
    best, best_state, bad = np.inf, None, 0
    for epoch in range(epochs):
        net.train()
        for _ in range(iters):
            k = rng.integers(len(tr[0]), size=batch)
            xb, yb, wb = win.batch(tr[0][k], tr[1][k])
            opt.zero_grad()
            nse_loss(net(xb), yb, wb).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        val = _loss(net, win, va)
        sched.step(val)
        log(f"epoch {epoch + 1}: val loss {val:.4f}, lr {opt.param_groups[0]['lr']:.1e}", flush=True)
        if val < best:
            best, best_state, bad = val, {k: v.clone() for k, v in net.state_dict().items()}, 0
        elif (bad := bad + 1) >= patience:
            break
    net.load_state_dict(best_state)
    return net


@torch.no_grad()
def _predict(net, win, idx, chunk=512):  # small chunks: 2048 needs almost 10 GB of GPU memory
    net.eval()
    return torch.cat([net(win.batch(idx[0][i : i + chunk], idx[1][i : i + chunk])[0]) for i in range(0, len(idx[0]), chunk)])


@torch.no_grad()
def _loss(net, win, idx):
    bi, ti = (torch.as_tensor(i, device=DEVICE) for i in idx)
    return nse_loss(_predict(net, win, idx), win.y[bi, ti], win.w[bi]).item()


def predict(net, data, split):
    """(gauge_id, date) table with observed TARGET and simulated `sim`, in mm/day (ready for src.model.score_sim)."""
    win, idx = Windows(data), samples(data, split)
    sim = _predict(net, win, idx).cpu().numpy() * data["y_sd"] + data["y_mu"]
    obs = data["y"][idx] * data["y_sd"] + data["y_mu"]
    index = pd.MultiIndex.from_arrays([data["basins"][idx[0]], data["dates"][idx[1]]], names=["gauge_id", "date"])
    return pd.DataFrame({TARGET: obs, "sim": sim}, index=index)
