"""Fetch oil futures via yfinance with retries and CSV fallback."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import pandas as pd
import yfinance as yf


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.droplevel(1)
    out = df[["Close"]].copy()
    out.columns = ["close"]
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out.sort_index()
    return out[~out.index.duplicated(keep="last")]


def _download_symbol(
    symbol: str,
    period: str,
    interval: str,
    retries: int,
    sleep_s: float,
) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(
                symbol,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=False,
            )
            df = _normalize_ohlcv(raw)
            if not df.empty:
                return df
        except Exception as e:  # noqa: BLE001 — network/API variability
            last_err = e
        if attempt < retries:
            time.sleep(sleep_s)
    if last_err:
        raise last_err
    return pd.DataFrame()


def _read_csv_fallback(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if "close" not in df.columns and "Close" in df.columns:
        df = df.rename(columns={"Close": "close"})
    if "close" not in df.columns:
        return pd.DataFrame()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.sort_index()[["close"]]


def fetch_and_store(
    symbol: str,
    csv_path: Path,
    *,
    period: str,
    interval: str,
    retries: int,
    sleep_s: float,
) -> pd.DataFrame:
    """
    Try download; on failure after retries, use existing CSV if present.
    Always writes CSV when download succeeds.
    """
    try:
        df = _download_symbol(symbol, period, interval, retries, sleep_s)
        if not df.empty:
            df.to_csv(csv_path)
            return df
    except Exception:
        pass
    cached = _read_csv_fallback(csv_path)
    return cached


def load_series(
    brent_csv: Path,
    wti_csv: Path,
    *,
    period: str,
    interval: str,
    retries: int,
    sleep_s: float,
    brent_symbol: str,
    wti_symbol: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    brent = fetch_and_store(
        brent_symbol,
        brent_csv,
        period=period,
        interval=interval,
        retries=retries,
        sleep_s=sleep_s,
    )
    wti = fetch_and_store(
        wti_symbol,
        wti_csv,
        period=period,
        interval=interval,
        retries=retries,
        sleep_s=sleep_s,
    )
    return brent, wti
