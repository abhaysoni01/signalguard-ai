"""Compare plain text, minimal JSON, raw agent schema, and production-safe schema calls."""
from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel
from google import genai
from google.genai import types
from app.config import Settings
from app.research.llm import GeminiProvider, LLMProviderError, gemini_response_json_schema
from app.schemas import AgentAnalysis


class MinimalJson(BaseModel):
    ok: bool
    note: str


def redacted_diagnostic(provider: GeminiProvider, exc: Exception) -> str:
    return json.dumps(provider._sanitize_exception(exc), sort_keys=True)


async def main() -> int:
    settings = Settings.from_env()
    if settings.gemini_api_key is None:
        print("Diagnostics skipped: GEMINI_API_KEY is not configured.")
        return 2
    secret = settings.gemini_api_key.get_secret_value()
    provider = GeminiProvider(settings)
    client = genai.Client(api_key=secret, http_options=types.HttpOptions(
        api_version="v1beta",
        timeout=int(settings.gemini_timeout_seconds * 1000),
        retry_options=types.HttpRetryOptions(attempts=1),
    ))
    cases = (
        ("plain_text", "Reply with the single word OK.", None),
        ("minimal_json", "Return ok=true and note='fictional diagnostic'.", MinimalJson),
        ("agent_schema_raw", "Return a minimal fictional test AgentAnalysis using the required fields.", AgentAnalysis),
        ("agent_schema_supported", "Return a minimal fictional test AgentAnalysis using the required fields.", gemini_response_json_schema(AgentAnalysis)),
    )
    api_version = getattr(getattr(getattr(client, "_api_client", None), "_http_options", None), "api_version", None)
    print(f"sdk_version={genai.__version__}; api_version={api_version}; model={settings.gemini_model}")
    try:
        for name, prompt, schema in cases:
            try:
                interval = max(settings.gemini_min_request_interval_seconds, 60.0 / settings.gemini_max_rpm)
                await provider._request_gate.reserve(
                    minimum_interval_seconds=interval,
                    daily_budget=settings.gemini_daily_request_budget,
                )
                provider.request_attempts += 1
                config = types.GenerateContentConfig(temperature=0, max_output_tokens=512)
                if schema is MinimalJson or schema is AgentAnalysis:
                    config.response_mime_type = "application/json"
                    config.response_schema = schema
                elif isinstance(schema, dict):
                    config.response_mime_type = "application/json"
                    config.response_json_schema = schema
                response = await client.aio.models.generate_content(
                    model=settings.gemini_model, contents=prompt, config=config,
                )
                text = response.text or ""
                if schema is MinimalJson:
                    MinimalJson.model_validate_json(text)
                elif schema is AgentAnalysis:
                    AgentAnalysis.model_validate_json(text)
                usage = getattr(response, "usage_metadata", None)
                print(f"{name}: success; response_chars={len(text)}; input_tokens={getattr(usage, 'prompt_token_count', None)}; output_tokens={getattr(usage, 'candidates_token_count', None)}")
            except Exception as exc:
                print(f"{name}: error={redacted_diagnostic(provider, exc)}")
                if isinstance(exc, LLMProviderError) and exc.code == "daily_budget_exhausted":
                    break
    finally:
        await client.aio.aclose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
