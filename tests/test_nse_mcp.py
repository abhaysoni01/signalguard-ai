import json
from datetime import date

import httpx
import pytest

from app.data.nse_mcp import NseMcpProvider
from app.data.providers import ProviderPolicyRestricted
from app.schemas import InstrumentType, PriceHistoryRequest


class MockNseTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        self.calls.append(payload)
        if payload["method"] == "initialize":
            response = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {
                    "serverInfo": {"name": "mock-nse", "version": "1"},
                    "capabilities": {"tools": {}},
                },
            }
        elif payload["method"] == "tools/call":
            tool = payload["params"]["name"]
            args = payload["params"]["arguments"]
            if tool == "get_stock_history":
                rows = [
                    {
                        "date": "2025-01-02", "open": 100, "high": 105,
                        "low": 99, "close": 104, "volume": 1000,
                    },
                    {
                        "date": "2025-01-03", "open": 104, "high": 107,
                        "low": 103, "close": 106, "volume": 1500,
                    },
                ]
            else:
                rows = [
                    {
                        "date": "2025-01-02", "open": 22000, "high": 22100,
                        "low": 21900, "close": 22050, "volume": 2000,
                    }
                ]
            text = json.dumps({"from_date": "2024-10-03", "data": rows})
            response = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {"content": [{"type": "text", "text": text}]},
            }
        else:
            response = {"jsonrpc": "2.0", "id": payload["id"], "result": {}}
        return httpx.Response(
            200,
            json=response,
            headers={"content-type": "application/json"},
            request=request,
        )


@pytest.mark.asyncio
async def test_nse_provider_parses_equity_ohlcv_and_provenance() -> None:
    transport = MockNseTransport()
    provider = NseMcpProvider(display_permitted=True, transport=transport)
    result = await provider.fetch_history(
        PriceHistoryRequest(
            ticker="RELIANCE", start_date=date(2025, 1, 1), end_date=date(2025, 1, 5)
        )
    )
    assert len(result.bars) == 2
    assert result.bars[0].close == 104
    assert result.bars[1].volume == 1500
    assert str(result.source_url) == "https://www.nseindia.in/nse-mcp"
    assert result.data_mode.value == "historical"
    assert result.training_permitted is False
    assert result.retention_permitted is False
    assert transport.calls[0]["params"]["name"] == "get_stock_history"


@pytest.mark.asyncio
async def test_nse_provider_uses_index_history_for_benchmark() -> None:
    transport = MockNseTransport()
    provider = NseMcpProvider(display_permitted=True, transport=transport)
    result = await provider.fetch_history(
        PriceHistoryRequest(
            ticker="NIFTY50", start_date=date(2025, 1, 1), end_date=date(2025, 1, 5),
            instrument_type=InstrumentType.INDEX, index_name="Nifty 50",
        )
    )
    assert result.instrument_type == InstrumentType.INDEX
    assert result.benchmark == "Nifty 50"
    assert transport.calls[0]["params"]["name"] == "get_index_history"
    assert transport.calls[0]["params"]["arguments"]["indexName"] == "Nifty 50"


@pytest.mark.asyncio
async def test_nse_provider_blocks_display_without_explicit_permission() -> None:
    provider = NseMcpProvider(display_permitted=False, transport=MockNseTransport())
    request = PriceHistoryRequest(
        ticker="RELIANCE", start_date=date(2025, 1, 1), end_date=date(2025, 1, 5)
    )
    with pytest.raises(ProviderPolicyRestricted):
        await provider.fetch_history(request)


@pytest.mark.asyncio
async def test_nse_status_preserves_no_training_and_display_restrictions() -> None:
    provider = NseMcpProvider(display_permitted=False, transport=MockNseTransport())
    status = await provider.status()
    assert status.connected is True
    assert status.available is False
    assert status.display_permitted is False
    assert status.training_permitted is False
