import httpx
import pytest

from app.config import Settings
from app.main import create_app
from tests.test_research_workflow import ScriptedProvider, evidence_store


@pytest.mark.asyncio
async def test_research_api_runs_and_retrieves_analysis_arguments_and_citations() -> None:
    source_store, reference = evidence_store()
    provider = ScriptedProvider(reference)
    app = create_app(settings=Settings(gemini_api_key=None), llm_provider=provider)
    for source, passages in source_store.iter_sources():
        app.state.evidence_store.add_source(source, passages)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        status = await client.get("/api/v1/research/provider")
        run = await client.post("/api/v1/research/analyses", json={"ticker": "TESTCO"})
        assert run.status_code == 200, run.text
        analysis_id = run.json()["analysis_id"]
        full = await client.get(f"/api/v1/research/analyses/{analysis_id}")
        arguments = await client.get(f"/api/v1/research/analyses/{analysis_id}/arguments")
        citations = await client.get(f"/api/v1/research/analyses/{analysis_id}/citations")
        missing = await client.get("/api/v1/research/analyses/not-found")
    assert status.status_code == 200
    assert status.json()["provider_id"] == "gemini"
    assert run.json()["status"] == "complete"
    assert full.json()["thesis_support_status"] == "supported"
    assert len(arguments.json()["agents"]) == 3
    assert len(arguments.json()["rebuttals"]) == 1
    assert len(citations.json()["citations"]) == 1
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_research_api_missing_credentials_returns_unavailable_without_calls() -> None:
    from app.research.llm import GeminiProvider

    app = create_app(settings=Settings(gemini_api_key=None), llm_provider=GeminiProvider(Settings(gemini_api_key=None)))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        result = await client.post("/api/v1/research/analyses", json={"ticker": "SAMPLE"})
    assert result.status_code == 200
    assert result.json()["status"] == "unavailable"
    assert result.json()["telemetry"]["request_count"] == 0
