"""Deterministic aligned price features and forward benchmark-relative labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo

from app.schemas import PriceHistory


HORIZON = 20
MARKET_TZ = ZoneInfo("Asia/Kolkata")
FEATURE_NAMES = (
    "daily_return", "volatility_20d", "rsi_14", "ma_ratio_20d", "ma_ratio_50d",
    "momentum_5d", "momentum_20d", "relative_performance_20d", "volume_change",
    "beta_60d",
)


@dataclass(frozen=True)
class FeatureSet:
    frame: pd.DataFrame
    price_basis: str
    dropped_date_count: int


def _by_trading_date(history: PriceHistory) -> dict:
    indexed = {}
    for bar in history.bars:
        day = bar.timestamp.astimezone(MARKET_TZ).date()
        if day in indexed:
            raise ValueError(f"{history.ticker} history has multiple bars for trading date {day}")
        indexed[day] = bar
    return indexed


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)
    return rsi


def build_features(stock: PriceHistory, benchmark: PriceHistory, *, horizon: int = HORIZON) -> FeatureSet:
    """Align on common sessions; use adjusted close only when both histories have it throughout."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    stock_dates = _by_trading_date(stock)
    bench_dates = _by_trading_date(benchmark)
    common = sorted(stock_dates.keys() & bench_dates.keys())
    dropped = len(stock_dates.keys() | bench_dates.keys()) - len(common)
    use_adjusted = bool(common) and all(stock_dates[d].adjusted_close is not None and bench_dates[d].adjusted_close is not None for d in common)
    basis = "adjusted_close" if use_adjusted else "close"

    def series(rows: dict, dates: list, adjusted: bool) -> pd.Series:
        vals = [
            (rows[d].adjusted_close if adjusted else rows[d].close)
            for d in dates
        ]
        return pd.Series(vals, index=pd.DatetimeIndex(dates, name="date"), dtype="float64")

    dates = common
    s_close = series(stock_dates, dates, use_adjusted)
    b_close = series(bench_dates, dates, use_adjusted)
    volume = pd.Series(
        [float(stock_dates[d].volume) if stock_dates[d].volume is not None else np.nan for d in dates],
        index=s_close.index,
        dtype="float64",
    )
    s_ret = s_close.pct_change(fill_method=None)
    b_ret = b_close.pct_change(fill_method=None)
    frame = pd.DataFrame(index=s_close.index)
    frame["daily_return"] = s_ret
    frame["volatility_20d"] = s_ret.rolling(20, min_periods=20).std(ddof=1) * np.sqrt(252)
    frame["rsi_14"] = _rsi(s_close)
    frame["ma_ratio_20d"] = s_close / s_close.rolling(20, min_periods=20).mean().replace(0, np.nan)
    frame["ma_ratio_50d"] = s_close / s_close.rolling(50, min_periods=50).mean().replace(0, np.nan)
    frame["momentum_5d"] = s_close.pct_change(5, fill_method=None)
    frame["momentum_20d"] = s_close.pct_change(20, fill_method=None)
    frame["relative_performance_20d"] = (
        s_close.pct_change(20, fill_method=None) - b_close.pct_change(20, fill_method=None)
    )
    frame["volume_change"] = volume.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    covariance = s_ret.rolling(60, min_periods=30).cov(b_ret)
    variance = b_ret.rolling(60, min_periods=30).var(ddof=1).replace(0, np.nan)
    frame["beta_60d"] = covariance / variance
    # Both returns use the same price basis and the same 20 common future sessions.
    target = (s_close.shift(-horizon) / s_close - 1) > (b_close.shift(-horizon) / b_close - 1)
    frame["target"] = target.astype("float64").where(s_close.shift(-horizon).notna() & b_close.shift(-horizon).notna())
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return FeatureSet(frame=frame, price_basis=basis, dropped_date_count=dropped)
