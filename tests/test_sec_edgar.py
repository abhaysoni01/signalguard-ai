import httpx
import pytest

from app.config import Settings
from app.data.sec_edgar import SecEdgarProvider
from app.evidence import EvidenceStore
from app.main import create_app


def test_render_runtime_defaults_environment_label_to_production(monkeypatch):
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("K_SERVICE", raising=False)
    assert Settings.from_env().environment == "production"


def companyfacts():
    obs = [
        {"end": "2025-03-31", "filed": "2025-05-15", "form": "20-F", "accn": "0001144967-25-000001", "fy": 2025, "fp": "FY", "val": 123456},
        {"end": "2024-03-31", "filed": "2024-05-15", "form": "20-F", "accn": "0001144967-24-000001", "fy": 2024, "fp": "FY", "val": 111000},
    ]
    return {"facts": {"ifrs-full": {
        "Revenue": {"units": {"INR": obs}},
        "ProfitLoss": {"units": {"INR": obs}},
        "Assets": {"units": {"INR": obs}},
    }}}


class SecTransport(httpx.AsyncBaseTransport):
    def __init__(self):
        self.requests = []

    async def handle_async_request(self, request):
        self.requests.append(request)
        return httpx.Response(200, json=companyfacts(), request=request)


@pytest.mark.asyncio
async def test_sec_provider_keeps_report_dates_units_and_filing_references():
    transport = SecTransport()
    store = EvidenceStore()
    provider = SecEdgarProvider("SignalGuard Test test@example.org", transport=transport)
    source, passages = await provider.load(store, "hdfcbank")
    assert len(passages) == 6
    assert source.provider_id == "sec-edgar-companyfacts"
    assert source.training_permitted is False
    assert source.display_permitted and source.retention_permitted
    assert all("reporting period ended 2025-03-31" in item.text for item in passages[::2])
    assert all("INR" in item.text and "20-F" in item.text for item in passages)
    assert all("0001144967-25-000001" in item.text for item in passages[::2])
    assert all("Archives/edgar/data/1144967/" in item.record_ref and "-index.html#fact=" in item.record_ref for item in passages)
    assert "000114496725000001/-index.html" in passages[0].record_ref
    assert transport.requests[0].headers["user-agent"] == "SignalGuard Test test@example.org"


@pytest.mark.asyncio
async def test_sec_provider_rejects_unmapped_ticker():
    provider = SecEdgarProvider("SignalGuard Test test@example.org")
    with pytest.raises(ValueError, match="No configured SEC filing mapping"):
        await provider.load(EvidenceStore(), "RELIANCE")


@pytest.mark.asyncio
async def test_sec_api_requires_declared_contact_and_loads_into_evidence_workspace():
    app = create_app(settings=Settings(sec_user_agent="SignalGuard Test test@example.org"))
    transport = SecTransport()
    app.state.sec_edgar_provider.transport = transport
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        result = await client.post("/api/v1/evidence/sec?ticker=HDFCBANK")
        search = await client.get("/api/v1/evidence/search?q=revenue&ticker=HDFCBANK")
    assert result.status_code == 200, result.text
    assert result.json()["source"]["provider_id"] == "sec-edgar-companyfacts"
    assert result.json()["passages"]
    assert search.status_code == 200
    assert search.json()["hits"]


@pytest.mark.asyncio
async def test_sec_api_fails_closed_without_declared_user_agent():
    app = create_app(settings=Settings())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        result = await client.post("/api/v1/evidence/sec?ticker=INFY")
    assert result.status_code == 503
    assert "SEC_USER_AGENT" in result.json()["detail"]
