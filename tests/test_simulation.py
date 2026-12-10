import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.simulation import Simulation, EVENTS
from app.schemas import EvidenceReference
from tests.test_research_workflow import ScriptedProvider


@pytest.mark.asyncio
async def test_simulation_committee_shocks_and_workspace_isolation():
    fixture = Simulation(None)
    src, passages = fixture.store.iter_sources()[0]
    ref = EvidenceReference(source_id=src.source_id, passage_id=passages[0].passage_id, exact_quote=passages[0].text)
    app = create_app(settings=Settings(gemini_api_key=None), llm_provider=ScriptedProvider(ref))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as a, httpx.AsyncClient(transport=transport, base_url="http://test") as b:
        run = await a.post("/api/v1/simulation/run")
        assert run.status_code == 200, run.text
        data = run.json()
        f, p, research = data["forecast"], data["portfolio"], data["research"]
        assert f["data_mode"] == p["data_mode"] == "synthetic"
        assert f["benchmark"] == "Fictional Lab Index" and 0 < f["probability"] < 1
        assert all(row["metrics"]["fold_count"] for row in data["evaluation"]["results"])
        assert research["citation_audit_complete"] and research["thesis"]
        assert max(row["weight"] for row in p["allocations"]) <= .25
        assert p["hypothetical_loss_amount"] > 0 and p["cash_weight"] >= .25 - 1e-9
        baseline = research["analysis_id"]
        assert (await a.get("/api/v1/research/analyses/"+baseline)).status_code == 404
        assert (await a.post("/api/v1/research/analyses", json={"ticker":"SIMLOOM"})).status_code == 422
        assert (await a.get("/api/v1/forecasts/forecast?ticker=SIMLOOM")).json()["probability"] is None
        path = "/api/v1/simulation/"+baseline+"/shocks"
        for text, expected in zip(EVENTS.values(), ["accepted","quarantined","rejected"]):
            body = {"ticker":"SIMLOOM","text":text}
            assert (await b.post(path,json=body)).status_code == 404
            shock = (await a.post(path,json=body)).json()["shock"]
            assert shock["classification"]["classification"] == expected
            assert shock["comparison"]["original_forecast_probability"] == shock["comparison"]["revised_forecast_probability"]
        for override in [{"max_single_position_weight": .9},{"risk_target_annualized_volatility": None}]:
            assert (await a.post("/api/v1/simulation/portfolio",json={"tickers":["SIMFERRY","SIMCELL"],**override})).status_code == 422
        from tests.test_phase2_data import csv_request
        imported = await a.post("/api/v1/market-data/csv",json=csv_request().model_dump(mode="json"))
        assert imported.status_code == 200
        source_path = "/api/v1/sources/"+imported.json()["source_id"]
        assert (await a.get(source_path)).status_code == 200
        assert (await b.get(source_path)).status_code == 404



@pytest.mark.asyncio
async def test_browser_document_privacy_and_request_budget():
    import json
    from tests.test_phase2_api import app_for_tests, rights
    app = app_for_tests()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="https://test") as a, httpx.AsyncClient(transport=transport, base_url="https://test") as b:
        home = await a.get("/")
        cookie = home.headers["set-cookie"].lower()
        assert all(flag in cookie for flag in ("httponly", "samesite=strict", "secure"))
        result = await a.post("/api/v1/evidence/upload", files={"file": ("fiction.txt", b"Fictional inventory exhibit", "text/plain")},
                              data={"title":"Private exhibit","source_url":"https://www.rbi.org.in/fixture",
                                    "source_type":"other","rights_json":json.dumps(rights())})
        assert result.status_code == 200, result.text
        path = "/api/v1/sources/" + result.json()["source"]["source_id"]
        assert (await a.get(path)).status_code == 200
        assert (await b.get(path)).status_code == 404
        for _ in range(11):
            assert (await a.post("/api/v1/simulation/portfolio", json={})).status_code == 422
        assert (await a.post("/api/v1/simulation/portfolio", json={})).status_code == 429
        assert (await b.post("/api/v1/simulation/portfolio", json={})).status_code == 422


def test_scenario_histories_repeat_on_restart():
    from app.simulation import ScenarioPrices, COMPANIES
    first, second = ScenarioPrices(), ScenarioPrices()
    for ticker in COMPANIES:
        history = first.get_dataset(ticker)
        assert len(history.bars) == 380
        assert history == second.get_dataset(ticker)
