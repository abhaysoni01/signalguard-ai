from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from app.data.providers import ProviderPolicyRestricted
from app.data.yfinance_provider import YFinanceProvider
from app.schemas import InstrumentType, PriceHistoryRequest


@pytest.mark.asyncio
async def test_yfinance_fails_closed_without_display_grant():
    provider = YFinanceProvider()
    request = PriceHistoryRequest(ticker="HDFCBANK", start_date=date(2021, 1, 1), end_date=date(2026, 1, 1))
    with pytest.raises(ProviderPolicyRestricted, match="display permission is disabled"):
        await provider.fetch_history(request)


def test_yfinance_parser_retains_corporate_actions_and_validates_missing_data(monkeypatch):
    frame = pd.DataFrame({
        "Open": [100.0], "High": [103.0], "Low": [99.0], "Close": [102.0],
        "Adj Close": [101.0], "Volume": [1200], "Dividends": [1.5], "Stock Splits": [0.0],
    }, index=pd.to_datetime(["2025-02-03"]))
    monkeypatch.setitem(__import__("sys").modules, "yfinance", SimpleNamespace(download=lambda *args, **kwargs: frame.copy()))
    request = PriceHistoryRequest(ticker="HDFCBANK", start_date=date(2025, 1, 1), end_date=date(2025, 3, 1))
    parsed, actions = YFinanceProvider._download("HDFCBANK.NS", request)
    assert len(parsed) == 1 and parsed.iloc[0]["Close"] == 102
    assert actions == [{"date": "2025-02-03", "Dividends": 1.5}]


def test_yfinance_maps_nifty_as_index():
    from app.data.yfinance_provider import SYMBOLS
    assert YFinanceProvider().provider_id == "yfinance"
    assert SYMBOLS["NIFTY50"] == "^NSEI"
