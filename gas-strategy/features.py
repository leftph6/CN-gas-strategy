"""Feature engineering from last 5 trading days; weak-supervision labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def _slope_5(y: np.ndarray) -> float:
    if len(y) != 5 or np.any(np.isnan(y)):
        return float("nan")
    x = np.arange(5).reshape(-1, 1)
    reg = LinearRegression().fit(x, y)
    return float(reg.coef_[0])


def _build_single_series_features(close: pd.Series) -> pd.DataFrame:
    """One row per date with index t; uses information up to and including t."""
    c = close.astype(float)
    df = pd.DataFrame(index=c.index)
    df["return_1d"] = c.pct_change(1)
    df["return_3d"] = c.pct_change(3)
    df["return_5d"] = c.pct_change(5)
    df["rolling_mean_5"] = c.rolling(5).mean()
    df["rolling_std_5"] = c.rolling(5).std()

    slopes: list[float] = []
    for i in range(len(c)):
        if i < 4:
            slopes.append(float("nan"))
        else:
            window = c.iloc[i - 4 : i + 1].values
            slopes.append(_slope_5(window))
    df["momentum_slope"] = slopes

    # Binary sequence: up_down_k at t = 1 if close[t-k] > close[t-k-1]
    raw_ud = (c > c.shift(1)).astype(float)
    for k in range(5):
        df[f"up_down_{k}"] = raw_ud.shift(k)

    return df


def merge_brent_wti(
    brent: pd.DataFrame,
    wti: pd.DataFrame,
) -> pd.DataFrame:
    """Outer merge on date; forward-fill WTI to align with Brent."""
    b = brent.rename(columns={"close": "brent_close"})
    w = wti.rename(columns={"close": "wti_close"})
    m = b.join(w, how="outer").sort_index()
    m["wti_close"] = m["wti_close"].ffill()
    m = m.dropna(subset=["brent_close"])
    if m["wti_close"].isna().all():
        m = m.copy()
        m["wti_close"] = m["brent_close"]
    return m


def build_training_frame(merged: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Features at t; label = 1 if forward 5-day Brent return > 0 else 0.
    Rows without t+5 are dropped.
    """
    c = merged["brent_close"]
    f = _build_single_series_features(c)
    merged = merged.copy()
    for col in f.columns:
        merged[col] = f.reindex(merged.index)[col].values

    merged["fwd_ret_5d"] = c.shift(-5) / c - 1.0
    merged["y"] = (merged["fwd_ret_5d"] > 0).astype(int)

    feature_cols = (
        ["return_1d", "return_3d", "return_5d", "rolling_mean_5", "rolling_std_5", "momentum_slope"]
        + [f"up_down_{k}" for k in range(5)]
    )
    wti_ret_1d = merged["wti_close"].pct_change(1)
    wti_ret_5d = merged["wti_close"].pct_change(5)
    merged["wti_return_1d"] = wti_ret_1d
    merged["wti_return_5d"] = wti_ret_5d
    feature_cols.extend(["wti_return_1d", "wti_return_5d"])

    train = merged.dropna(subset=feature_cols + ["y"])
    X = train[feature_cols].astype(float)
    y = train["y"].astype(int)
    return X, y


def latest_feature_row(merged: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Last row with full features; returns X_row (1 row) and volatility CV."""
    c = merged["brent_close"]
    f = _build_single_series_features(c)
    work = merged.copy()
    for col in f.columns:
        work[col] = f.reindex(work.index)[col].values
    wti_ret_1d = work["wti_close"].pct_change(1)
    wti_ret_5d = work["wti_close"].pct_change(5)
    work["wti_return_1d"] = wti_ret_1d
    work["wti_return_5d"] = wti_ret_5d

    feature_cols = (
        ["return_1d", "return_3d", "return_5d", "rolling_mean_5", "rolling_std_5", "momentum_slope"]
        + [f"up_down_{k}" for k in range(5)]
        + ["wti_return_1d", "wti_return_5d"]
    )
    sub = work.dropna(subset=feature_cols)
    if sub.empty:
        return pd.DataFrame(), float("nan")
    last = sub.iloc[[-1]]
    X = last[feature_cols].astype(float)
    rm = float(last["rolling_mean_5"].iloc[0])
    rs = float(last["rolling_std_5"].iloc[0])
    cv = (rs / rm) if rm and rm == rm and rs == rs else float("nan")
    return X, cv
