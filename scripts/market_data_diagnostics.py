"""Attempt permitted real-provider history requests and report row/date coverage."""
from __future__ import annotations

import asyncio
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.data.nse_mcp import NseMcpProvider
from app.data.yfinance_provider import YFinanceProvider
from app.schemas import InstrumentType, PriceHistoryRequest


async def main() -> None:
    settings = get_settings()
    providers = {
        "nse_mcp": NseMcpProvider(display_permitted=settings.nse_mcp_display_permitted),
        "yfinance": YFinanceProvider(
            display_permitted=settings.yfinance_display_permitted,
            training_permitted=settings.yfinance_training_permitted,
            retention_permitted=settings.yfinance_retention_permitted,
            third_party_processing_permitted=settings.yfinance_third_party_processing_permitted,
        ),
    }
    end = date.today()
    start = end - timedelta(days=5 * 366)
    for name, provider in providers.items():
        status = await provider.status()
        print(f"{name} status: connected={status.connected}; display={status.display_permitted}; detail={status.detail}")
        for ticker, kind in (("HDFCBANK", InstrumentType.EQUITY), ("INFY", InstrumentType.EQUITY),
                             ("WIPRO", InstrumentType.EQUITY), ("NIFTY50", InstrumentType.INDEX)):
            request = PriceHistoryRequest(ticker=ticker, start_date=start, end_date=end,
                instrument_type=kind, index_name="NIFTY 50" if kind == InstrumentType.INDEX else None)
            try:
                result = await provider.fetch_history(request)
                first = result.bars[0].timestamp.date()
                last = result.bars[-1].timestamp.date()
                print(f"{name} {ticker}: rows={len(result.bars)} range={first}..{last} source={result.source_url} corporate_actions={result.adjustment_note}")
            except Exception as exc:
                print(f"{name} {ticker}: rows=0 error={type(exc).__name__}: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
