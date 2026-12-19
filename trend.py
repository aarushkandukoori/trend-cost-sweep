"""Time-series momentum with volatility targeting and costs. Plain functions."""
import numpy as np
import pandas as pd
from pathlib import Path

RAW = Path(__file__).parent / "data" / "raw"
DAYS = 252
TARGET_VOL = 0.10
LOOKBACKS = [21, 63, 126, 252]
COSTS_BP = [0, 1, 2, 5, 10, 20]

# FRED series: (name, flip). flip=True means the series is foreign currency per
# dollar, so we invert it to get the dollar value of the foreign currency.
FRED = {
    "JPY": ("DEXJPUS", True), "EUR": ("DEXUSEU", False), "GBP": ("DEXUSUK", False),
    "CAD": ("DEXCAUS", True), "CHF": ("DEXSZUS", True), "AUD": ("DEXUSAL", False),
    "WTI": ("DCOILWTICO", False), "Brent": ("DCOILBRENTEU", False),
    "HenryHub": ("DHHNGSP", False),
}


def load_prices():
    """Daily price index for each asset, forward filled over holidays."""
    cols = {}
    for name, (sid, flip) in FRED.items():
        s = pd.read_csv(RAW / (sid + ".csv"), index_col=0, parse_dates=True).iloc[:, 0]
        s = pd.to_numeric(s, errors="coerce").dropna()
        cols[name] = 1 / s if flip else s
    f = pd.read_csv(RAW / "french_daily.csv", skiprows=4, index_col=0,
                    names=["date", "mkt_rf", "smb", "hml", "rf"], header=0)
    f = f[f.index.astype(str).str.fullmatch(r"\s*\d{8}\s*")]
    f.index = pd.to_datetime(f.index.astype(str).str.strip(), format="%Y%m%d")
    cols["USEquity"] = (1 + f["mkt_rf"].astype(float) / 100).cumprod()
    end = f.index[-1]
    prices = pd.DataFrame(cols).sort_index()
    prices = prices.loc["1971-01-01":end]
    return prices.ffill(limit=5)


def daily_returns(prices):
    """Simple returns. Days touching a zero or negative price get a return of 0
    (WTI was below zero on 2020-04-20)."""
    ret = prices.pct_change(fill_method=None)
    bad = (prices <= 0) | (prices.shift() <= 0)
    return ret.mask(bad & ret.notna(), 0.0)


def momentum_sign(ret, lookback):
    """+1 if the asset rose over the last `lookback` days, -1 if it fell.
    Shifted one day: the sign for day t uses returns up to day t-1 only."""
    past = np.log1p(ret).rolling(lookback, min_periods=lookback).sum().shift(1)
    return np.sign(past)


def asset_vol(ret, halflife=30):
    """Annualised EWMA volatility known at the start of day t (uses up to t-1)."""
    return ret.ewm(halflife=halflife, min_periods=60).std().shift(1) * np.sqrt(DAYS)


def weights(ret, lookback, vol_target=True):
    """Portfolio weights for each day. Each asset gets equal risk, then the
    whole portfolio is scaled to TARGET_VOL using its own past volatility."""
    sign = momentum_sign(ret, lookback)
    if vol_target:
        w = sign * (TARGET_VOL / asset_vol(ret)).clip(upper=5)
    else:
        w = sign
    n = w.notna().sum(axis=1).replace(0, np.nan)
    w = w.div(n, axis=0).fillna(0.0)
    if vol_target:
        raw = (w * ret.fillna(0.0)).sum(axis=1)
        scale = TARGET_VOL / (raw.ewm(halflife=60, min_periods=120).std().shift(1) * np.sqrt(DAYS))
        scale = scale.replace(np.inf, np.nan).fillna(0.0)
        w = w.mul(scale, axis=0)
    return w


def strategy_returns(w, ret, cost_bp):
    """Daily net return and turnover. Cost is cost_bp per unit of one-way
    trading, charged on the change in weights."""
    gross = (w * ret.fillna(0.0)).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(0.0)
    return gross - turnover * cost_bp / 1e4, turnover


def sharpe(r):
    r = np.asarray(r, dtype=float)
    return r.mean() / r.std(ddof=1) * np.sqrt(DAYS)


def block_bootstrap_sharpe(r, block=20, n_boot=2000, seed=0):
    """Circular block bootstrap of the Sharpe ratio. Returns n_boot values."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    out = []
    for _ in range(n_boot // 250):
        starts = rng.integers(0, n, size=(250, n_blocks))
        idx = (starts[:, :, None] + np.arange(block)).reshape(250, -1)[:, :n] % n
        x = r[idx]
        out.append(x.mean(axis=1) / x.std(axis=1, ddof=1) * np.sqrt(DAYS))
    return np.concatenate(out)


def ci(r, **kw):
    lo, hi = np.percentile(block_bootstrap_sharpe(r, **kw), [2.5, 97.5])
    return float(lo), float(hi)
