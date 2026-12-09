"""Isolated Gemini structured-output diagnostics using only labeled fictional fixture text."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.research.llm import GeminiProvider, LLMProviderError
from app.research.workflow import SECURE_SYSTEM
from app.research.wire_schemas import CitationAuditWireOutput, JudgeWireOutput, RebuttalWireRound, SpecialistWireOutput


FIXTURE = "FICTIONAL DIAGNOSTIC ONLY. TESTCO is fictional; no real company, source, or market event is described."
PASSAGE = {"C001": {"source_id": "fixture-source", "passage_id": "fixture-passage", "exact_quote": FIXTURE}}
CLAIMS = [
    {"claim_id": "bull-1", "owner": "bull", "statement": "Fictional positive illustration."},
    {"claim_id": "bear-1", "owner": "bear", "statement": "Fictional limiting illustration."},
    {"claim_id": "risk-1", "owner": "risk", "statement": "Fictional uncertainty illustration."},
]
STAGES = {
    "specialist": (SpecialistWireOutput,
        "Return a minimal SpecialistWireOutput. Do not include role or claim IDs; the backend assigns these deterministically. Cite the supplied fixture-source/fixture-passage exact quote. "
        f"Fictional evidence registry: {json.dumps(PASSAGE)}"),
    "rebuttal": (RebuttalWireRound,
        "Return one JSON object with one string field rebuttals containing a JSON-encoded array of flat objects with agent, target_claim_id, stance, reasoning, citation_ids. "
        f"Use one fictional record: bear targets bull-1 with partial_agreement, reasoning 'The example is only illustrative', citation_ids ['C001']. Existing claim IDs: {json.dumps(CLAIMS)}. "
        f"Citation registry: {json.dumps(PASSAGE)}"),
    "judge": (JudgeWireOutput,
        "Return JudgeWireOutput with every required field as a string. Use thesis_citation_ids=C001, beginner_citation_ids=C001, "
        f"Select only supplied claims: {json.dumps(CLAIMS)}. Use C001 for thesis and beginner citation IDs; leave disagreement_lines empty. "
        f"Citation registry: {json.dumps(PASSAGE)}"),
    "citation_audit": (CitationAuditWireOutput,
        f"Return CitationAuditWireOutput with assessments encoding a JSON array with one object. Set assessment_id to A001, status to uncertain, and provide a brief reason. "
        f"Item A001 is about this supplied passage: {json.dumps(PASSAGE)}"),
}


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(STAGES), help="Run one schema in isolation; default runs all four in sequence.")
    args = parser.parse_args()
    settings = Settings.from_env()
    if not settings.gemini_api_key:
        print("Gemini diagnostics skipped: GEMINI_API_KEY is not configured.")
        return 2
    provider = GeminiProvider(settings)
    provider.capture_diagnostic_responses = True
    failed = False
    try:
        for stage in (args.stage,) if args.stage else STAGES:
            model, prompt = STAGES[stage]
            try:
                result = await provider.generate_structured(
                    system_instruction=SECURE_SYSTEM,
                    prompt=prompt,
                    response_model=model,
                )
                print(f"stage={stage}; result=success; model={settings.gemini_model}; requests={result.attempts}; input_tokens={result.input_tokens}; output_tokens={result.output_tokens}; elapsed_ms={result.elapsed_ms}")
            except LLMProviderError as exc:
                failed = True
                print(f"stage={stage}; result=failed; model={settings.gemini_model}; code={exc.code}; requests={exc.attempts}; diagnostic={json.dumps(exc.diagnostic, sort_keys=True)}")
                if exc.code in {"network_error", "authentication_failed", "model_unavailable", "daily_budget_exhausted"}:
                    break
        print(f"sanitized_fictional_responses={json.dumps(provider.response_diagnostics, sort_keys=True)}")
        print(f"total_request_count={provider.request_attempts}; fixture=fictional_only")
    finally:
        await provider.aclose()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
