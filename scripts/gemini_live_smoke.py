"""Run one real, fictional-evidence Gemini research workflow from local .env."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.data.csv_provider import CsvMarketDataProvider
from app.evidence import EvidenceStore
from app.forecasting.service import ForecastService
from app.research.llm import GeminiProvider
from app.research.workflow import ResearchWorkflow
from app.schemas import DataRightsAttestation, EvidenceIngestRequest, SourceType


FICTIONAL_TEXT = (
    "FICTIONAL TEST FIXTURE ONLY; NOT MARKET INFORMATION. "
    "For a made-up company TESTCO, a hypothetical report states revenue grew 3 percent. "
    "These fictional values must not be used as a real forecast or financial claim."
)


async def main() -> int:
    settings = Settings.from_env()
    if settings.gemini_api_key is None:
        print("Gemini integration test not run: GEMINI_API_KEY is not configured.")
        return 2
    store = EvidenceStore()
    store.ingest(EvidenceIngestRequest(
        title="Fictional local Gemini integration fixture; not an authentic document",
        ticker="TESTCO",
        source_url="https://example.org/fictional-test-only",
        source_type=SourceType.OTHER,
        text=FICTIONAL_TEXT,
        rights=DataRightsAttestation(
            license_reference="synthetic-test-fixture; no third-party rights claimed",
            display_permitted=True,
            retention_permitted=True,
            training_permitted=False,
            third_party_processing_permitted=True,
            operator_attested=True,
        ),
    ))
    provider = GeminiProvider(settings)
    workflow = ResearchWorkflow(provider, ForecastService(CsvMarketDataProvider()))
    try:
        result = await workflow.run("TESTCO", store)
    finally:
        await provider.aclose()
    print(f"status={result.status.value}")
    print(f"model={settings.gemini_model}")
    print(f"gemini_configured={settings.gemini_api_key is not None}")
    print(f"gemini_request_count={result.telemetry.request_count}")
    print(f"execution_time_ms={result.telemetry.execution_time_ms}")
    print(f"input_tokens={result.telemetry.input_tokens}")
    print(f"output_tokens={result.telemetry.output_tokens}")
    print(f"agent_error_codes={','.join(agent.error_code or 'none' for agent in result.agents)}")
    print(f"provider_status={provider.status().detail}")
    print(f"provider_error={json.dumps(provider.last_error, sort_keys=True) if provider.last_error else 'none'}")
    print("fixture=fictional; no real company or market event")
    return 0 if result.telemetry.request_count > 0 and result.status.value in {"complete", "partial"} else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
