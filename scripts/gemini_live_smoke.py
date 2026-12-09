"""Run one real, fictional-evidence Gemini research workflow from local .env."""
from __future__ import annotations

import asyncio
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.data.csv_provider import CsvMarketDataProvider
from app.evidence import EvidenceStore
from app.forecasting.service import ForecastService
from app.research.llm import GeminiProvider, LLMProviderError
from app.research.workflow import ResearchWorkflow, SECURE_SYSTEM
from app.research.evidence import build_evidence_packet, packet_json
from app.schemas import AgentAnalysis, AgentRole, DataRightsAttestation, EvidenceIngestRequest, SourceType


FICTIONAL_TEXT = (
    "FICTIONAL TEST FIXTURE ONLY; NOT MARKET INFORMATION. "
    "For a made-up company TESTCO, a hypothetical report states revenue grew 3 percent. "
    "These fictional values must not be used as a real forecast or financial claim."
)


async def run_specialist(provider: GeminiProvider, store: EvidenceStore) -> tuple[bool, int, int]:
    packet, _, _ = build_evidence_packet(store, "TESTCO")
    prompt = (
        "Ticker: TESTCO. Your specialist role: bull. Identify one limited positive point from this fictional fixture. "
        "Return exactly one AgentAnalysis JSON object. Set role=bull, use claim IDs bull-1, cite source_id and passage_id "
        "from the evidence packet, and copy exact_quote verbatim. Do not state a real-market fact.\n"
        f"Evidence JSON (fictional test data only): {packet_json(packet)}"
    )
    try:
        usage = await provider.generate_structured(system_instruction=SECURE_SYSTEM, prompt=prompt, response_model=AgentAnalysis)
        return usage.value.role == AgentRole.BULL, usage.attempts, usage.elapsed_ms
    except LLMProviderError as exc:
        print(f"specialist_preflight=failed; error_code={exc.code}; request_count={exc.attempts}; diagnostic={json.dumps(exc.diagnostic, sort_keys=True)}")
        return False, exc.attempts, 0


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specialist-only", action="store_true", help="Run only the single Bull schema preflight.")
    args = parser.parse_args()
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
    # Response capture is enabled only for this explicitly fictional fixture.
    provider.capture_diagnostic_responses = True
    workflow = ResearchWorkflow(provider, ForecastService(CsvMarketDataProvider()))
    try:
        preflight_ok, preflight_requests, preflight_elapsed = await run_specialist(provider, store)
        print(f"specialist_preflight={'success' if preflight_ok else 'failed'}; request_count={preflight_requests}; execution_time_ms={preflight_elapsed}")
        if not preflight_ok or args.specialist_only:
            result = None
        else:
            result = await workflow.run("TESTCO", store)
    finally:
        await provider.aclose()
    print(f"model={settings.gemini_model}")
    print(f"gemini_configured={settings.gemini_api_key is not None}")
    print(f"total_gemini_request_count={provider.request_attempts}")
    if result is not None:
        print(f"status={result.status.value}")
        print(f"research_request_count={result.telemetry.request_count}")
        print(f"execution_time_ms={result.telemetry.execution_time_ms}")
        print(f"input_tokens={result.telemetry.input_tokens}")
        print(f"output_tokens={result.telemetry.output_tokens}")
        print(f"token_usage_available={result.telemetry.token_usage_available}")
        print(f"agent_error_codes={','.join(agent.error_code or 'none' for agent in result.agents)}")
        print(f"rebuttal_count={len(result.rebuttals)}; judge_thesis_available={bool(result.thesis)}")
    print(f"provider_status={provider.status().detail}")
    print(f"provider_error={json.dumps(provider.last_error, sort_keys=True) if provider.last_error else 'none'}")
    print(f"sanitized_fictional_response_diagnostics={json.dumps(provider.response_diagnostics, sort_keys=True)}")
    print("fixture=fictional; no real company or market event")
    if args.specialist_only:
        return 0 if preflight_ok else 1
    return 0 if result and result.telemetry.request_count > 0 and result.status.value in {"complete", "partial"} else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
