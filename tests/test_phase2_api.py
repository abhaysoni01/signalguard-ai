import json

import httpx
import pytest

from app.config import Settings
from app.main import MAX_REQUEST_BYTES, create_app


def rights(**changes: bool) -> dict:
    values = {
        "license_reference": "reviewed permitted-use terms",
        "display_permitted": True,
        "retention_permitted": True,
        "training_permitted": False,
        "third_party_processing_permitted": False,
        "operator_attested": True,
    }
    values.update(changes)
    return values


def app_for_tests():
    return create_app(
        settings=Settings(evidence_allowed_hosts=("nseindia.com", "rbi.org.in"))
    )


@pytest.mark.asyncio
async def test_csv_api_ingests_history_retrieves_bars_and_inspects_source() -> None:
    app = app_for_tests()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ingested = await client.post(
            "/api/v1/market-data/csv",
            json={
                "ticker": "SAMPLE",
                "source_url": "https://data.example.org/sample.csv",
                "provider_name": "licensed provider",
                "rights": rights(),
                "csv_text": "date,open,high,low,close,volume\n2025-01-02,10,12,9,11,100\n",
            },
        )
        assert ingested.status_code == 200, ingested.text
        source_id = ingested.json()["source_id"]
        history = await client.get(
            "/api/v1/market-data/history",
            params={
                "provider": "csv", "ticker": "SAMPLE",
                "start_date": "2025-01-01", "end_date": "2025-01-03",
            },
        )
        provenance = await client.get(f"/api/v1/sources/{source_id}")
    assert history.status_code == 200, history.text
    assert history.json()["data_mode"] == "historical"
    assert history.json()["bars"][0]["close"] == 11
    assert history.json()["training_permitted"] is False
    assert provenance.status_code == 200
    assert provenance.json()["source"]["content_is_untrusted"] is True


@pytest.mark.asyncio
async def test_csv_api_rejects_unattested_rights_and_bad_rows() -> None:
    app = app_for_tests()
    transport = httpx.ASGITransport(app=app)
    base = {
        "ticker": "SAMPLE", "source_url": "https://data.example.org/sample.csv",
        "provider_name": "licensed provider", "rights": rights(),
        "csv_text": "date,open,high,low,close,volume\n2025-01-02,10,12,9,11,100\n",
    }
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        unlicensed = await client.post(
            "/api/v1/market-data/csv", json={**base, "rights": rights(display_permitted=False)}
        )
        malformed = await client.post(
            "/api/v1/market-data/csv", json={**base, "csv_text": "date,close\nnot-a-date,4\n"}
        )
    assert unlicensed.status_code == 403
    assert malformed.status_code == 422


@pytest.mark.asyncio
async def test_evidence_api_ingests_searches_and_returns_source_provenance() -> None:
    app = app_for_tests()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ingested = await client.post(
            "/api/v1/evidence",
            json={
                "title": "RBI policy bulletin",
                "ticker": "NIFTY50",
                "source_url": "https://www.rbi.org.in/bulletin/example",
                "source_type": "macro_publication",
                "published_at": "2025-01-02T10:00:00+05:30",
                "text": "The RBI policy bulletin discusses inflation and liquidity conditions.",
                "rights": rights(),
            },
        )
        assert ingested.status_code == 200, ingested.text
        source_id = ingested.json()["source"]["source_id"]
        search = await client.get(
            "/api/v1/evidence/search", params={"q": "inflation liquidity", "ticker": "nifty50"}
        )
        source = await client.get(f"/api/v1/sources/{source_id}")
    assert search.status_code == 200
    assert len(search.json()["hits"]) == 1
    assert search.json()["hits"][0]["source"]["source_id"] == source_id
    assert source.status_code == 200
    assert source.json()["source"]["verification_status"] == "pending"


@pytest.mark.asyncio
async def test_evidence_api_rejects_unapproved_hosts_http_urls_and_missing_metadata() -> None:
    app = app_for_tests()
    transport = httpx.ASGITransport(app=app)
    base = {
        "title": "News item", "source_url": "https://www.nseindia.com/news/item",
        "source_type": "news", "text": "A pasted news passage.", "rights": rights(),
    }
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        unapproved = await client.post(
            "/api/v1/evidence", json={**base, "source_url": "https://unknown.example/news"}
        )
        insecure = await client.post(
            "/api/v1/evidence", json={**base, "source_url": "http://www.nseindia.com/news/item"}
        )
        missing = await client.post("/api/v1/evidence", json={"title": "No provenance"})
    assert unapproved.status_code == 422
    assert insecure.status_code == 422
    assert missing.status_code == 422


@pytest.mark.asyncio
async def test_upload_endpoint_accepts_plain_text_and_rejects_malformed_pdf() -> None:
    app = app_for_tests()
    transport = httpx.ASGITransport(app=app)
    form = {
        "title": "NSE announcement",
        "source_url": "https://www.nseindia.com/announcement/sample",
        "source_type": "exchange_announcement",
        "ticker": "SAMPLE",
        "rights_json": json.dumps(rights()),
    }
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        text_response = await client.post(
            "/api/v1/evidence/upload",
            data=form,
            files={"file": ("notice.txt", b"Company files a quarterly update.", "text/plain")},
        )
        pdf_response = await client.post(
            "/api/v1/evidence/upload",
            data=form,
            files={"file": ("bad.pdf", b"%PDF-not a real pdf", "application/pdf")},
        )
    assert text_response.status_code == 200, text_response.text
    assert text_response.json()["passages"][0]["text"] == "Company files a quarterly update."
    assert pdf_response.status_code == 422


@pytest.mark.asyncio
async def test_nse_market_history_is_blocked_until_display_rights_are_enabled() -> None:
    app = app_for_tests()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/api/v1/market-data/history",
            params={
                "provider": "nse_mcp", "ticker": "RELIANCE",
                "start_date": "2025-01-01", "end_date": "2025-01-05",
            },
        )
    assert response.status_code == 403


@pytest.mark.asyncio
async def test_request_body_limit_rejects_oversized_input() -> None:
    app = app_for_tests()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/market-data/csv",
            content=b"x" * (MAX_REQUEST_BYTES + 1),
            headers={"content-type": "application/json"},
        )
    assert response.status_code == 413
