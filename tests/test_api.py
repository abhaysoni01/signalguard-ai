import httpx
import pytest

from app.config import Settings
from app.data.gateway import MarketDataGateway
from app.data.providers import UnconfiguredMarketDataProvider
from app.main import create_app


@pytest.mark.asyncio
async def test_health_and_data_status_endpoints() -> None:
    app = create_app(
        settings=Settings(), gateway=MarketDataGateway(UnconfiguredMarketDataProvider())
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/healthz")
        status = await client.get("/api/v1/data/status")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["app_name"] == "SignalGuard AI"
    assert status.status_code == 200
    assert status.json()["provider"]["configured"] is False
    assert status.json()["provider"]["data_mode"] == "unavailable"


@pytest.mark.asyncio
async def test_api_does_not_expose_gemini_secret() -> None:
    app = create_app(settings=Settings(gemini_api_key="never-return-this"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/healthz")
    assert "never-return-this" not in response.text

