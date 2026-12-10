"""Yahoo Finance adapter with independently configured rights gates."""
from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from app.data.providers import MarketDataProvider, ProviderError, ProviderNoData, ProviderPolicyRestricted
from app.schemas import DataMode, FreshnessState, InstrumentType, PriceBar, PriceHistory, PriceHistoryRequest, ProviderStatus, VerificationStatus

NSE_TZ = ZoneInfo("Asia/Kolkata")
SYMBOLS = {"HDFCBANK": "HDFCBANK.NS", "HDFCBANK.NS": "HDFCBANK.NS", "INFY": "INFY.NS", "INFY.NS": "INFY.NS", "WIPRO": "WIPRO.NS", "WIPRO.NS": "WIPRO.NS", "NIFTY50": "^NSEI", "^NSEI": "^NSEI"}


class YFinanceProvider(MarketDataProvider):
    provider_id = "yfinance"

    def __init__(self, *, display_permitted=False, training_permitted=False, retention_permitted=False, third_party_processing_permitted=False):
        self.permissions = (display_permitted, training_permitted, retention_permitted, third_party_processing_permitted)

    async def status(self):
        return ProviderStatus(provider_id=self.provider_id, configured=True, available=False, connected=None,
            data_mode=DataMode.HISTORICAL, freshness=FreshnessState.UNKNOWN,
            display_permitted=self.permissions[0], training_permitted=self.permissions[1],
            retention_permitted=self.permissions[2], third_party_processing_permitted=self.permissions[3],
            detail="Yahoo Finance data is fetched only when requested and all capabilities remain operator-gated.")

    async def fetch_history(self, request: PriceHistoryRequest):
        ticker = request.ticker.upper()
        symbol = SYMBOLS.get(ticker)
        if symbol is None:
            raise ProviderPolicyRestricted("Yahoo fallback supports HDFCBANK, INFY, WIPRO and NIFTY50")
        if not self.permissions[0]:
            raise ProviderPolicyRestricted("Yahoo Finance display permission is disabled")
        if (symbol == "^NSEI") != (request.instrument_type == InstrumentType.INDEX):
            raise ProviderError("NIFTY 50 must be requested as an index and equities as equities")
        try:
            frame, actions = await asyncio.to_thread(self._download, symbol, request)
        except ProviderNoData:
            raise
        except Exception as exc:
            raise ProviderError(f"Yahoo Finance download failed ({type(exc).__name__})") from exc
        if frame.empty:
            raise ProviderNoData(f"Yahoo Finance returned no daily rows for {symbol}")
        retrieved = datetime.now(timezone.utc)
        bars = []
        for stamp, row in frame.iterrows():
            day = stamp.date()
            if day > retrieved.astimezone(NSE_TZ).date():
                raise ProviderError("Yahoo Finance returned a future trading date")
            try:
                bars.append(PriceBar(timestamp=datetime.combine(day, time(15, 30), NSE_TZ),
                    open=float(row["Open"]), high=float(row["High"]), low=float(row["Low"]), close=float(row["Close"]),
                    adjusted_close=float(row["Adj Close"]), volume=int(row["Volume"])))
            except Exception as exc:
                raise ProviderError("Yahoo Finance returned invalid or missing OHLCV values") from exc
        canonical = json.dumps([bar.model_dump(mode="json") for bar in bars], sort_keys=True).encode()
        digest = hashlib.sha256(canonical).hexdigest()
        latest = bars[-1].timestamp.astimezone(NSE_TZ).date()
        freshness = FreshnessState.FRESH if (retrieved.astimezone(NSE_TZ).date() - latest).days <= 4 else FreshnessState.STALE
        return PriceHistory(ticker=ticker, instrument_type=request.instrument_type,
            benchmark="NIFTY 50" if symbol == "^NSEI" else None, provider_id=self.provider_id,
            source_id=f"yfinance:{symbol}:{digest[:20]}", source_url=f"https://finance.yahoo.com/quote/{symbol}/history/",
            content_sha256=digest, retrieved_at=retrieved, data_mode=DataMode.HISTORICAL, freshness=freshness,
            adjustment_note=f"Yahoo adjusted close preserved. Corporate actions in requested range: {json.dumps(actions, separators=(',', ':'))[:1500] or 'none returned'}. Verify adjustments before quantitative use.",
            verification_status=VerificationStatus.PENDING, display_permitted=self.permissions[0],
            training_permitted=self.permissions[1], retention_permitted=self.permissions[2],
            third_party_processing_permitted=self.permissions[3], bars=tuple(bars))

    @staticmethod
    def _download(symbol, request):
        import yfinance as yf
        frame = yf.download(symbol, start=request.start_date.isoformat(), end=(request.end_date + timedelta(days=1)).isoformat(),
            auto_adjust=False, actions=True, progress=False, threads=False, timeout=20)
        if frame.empty:
            return frame, []
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        required = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        if not set(required).issubset(frame.columns):
            raise ValueError("OHLCV or adjusted close columns are missing")
        if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            raise ValueError("Trading dates are duplicated or unordered")
        if frame[required].isna().any().any():
            raise ValueError("Yahoo Finance returned missing OHLCV values")
        action_columns = [column for column in ("Dividends", "Stock Splits") if column in frame.columns]
        actions = [{"date": index.date().isoformat(), **{col: float(row[col]) for col in action_columns if float(row[col]) != 0}}
                   for index, row in frame.iterrows() if any(float(row[col]) != 0 for col in action_columns)]
        return frame[required], actions
