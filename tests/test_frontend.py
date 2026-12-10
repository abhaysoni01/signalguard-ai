"""Smoke tests for the bundled Modernist Lab frontend."""

import httpx
import pytest

from app.config import Settings
from app.main import create_app


@pytest.mark.asyncio
async def test_frontend_and_assets_are_served() -> None:
    app = create_app(settings=Settings(gemini_api_key=None))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        page = await client.get("/")
        css = await client.get("/assets/styles.css")
        js = await client.get("/assets/app.js")
        notes = await client.get("/assets/demo-sources.html")

    assert page.status_code == css.status_code == js.status_code == notes.status_code == 200
    assert "SignalGuard AI - Separate signal from noise" in page.text
    assert "#C9EF55" in css.text
    assert '"/api/v1/portfolios/paper-simulations"' in js.text
    assert "Submit to shock lab" in page.text
    assert "Fetch Historical Data" in page.text
    assert "Load Financial Evidence" in page.text
    assert 'id="weight-input" type="range" min="5" max="35" value="25"' in page.text
    assert "onboarding-guide" in page.text and "signalguard-guide-seen" in js.text
    assert "Back to Research Desk" in notes.text
    for section in ("TCS", "RELIANCE", "HDFCBANK", "RBI", "Permissions"):
        assert section in notes.text

