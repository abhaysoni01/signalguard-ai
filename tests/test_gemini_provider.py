from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.research.llm import GeminiProvider, LLMProviderError
from app.schemas import AgentAnalysis, AgentRole, ClaimType, EvidenceReference


def structured_json():
    reference = EvidenceReference(source_id="s", passage_id="p", exact_quote="fixture text")
    return AgentAnalysis(
        role=AgentRole.BULL,
        thesis="Fictional test point.",
        thesis_evidence=(reference,),
        claims=({
            "claim_id": "bull-1",
            "claim_type": ClaimType.FACT,
            "statement": "The fictional test point is present.",
            "evidence": (reference,),
        },),
    ).model_dump_json()


class FakeClient:
    def __init__(self, response=None, error=None):
        self.aio = SimpleNamespace(models=self)
        self.response = response
        self.error = error

    async def generate_content(self, **kwargs):
        if self.error:
            raise self.error
        return self.response


def provider_for(client, *, retries=0, concurrency=2):
    provider = GeminiProvider(Settings(
        gemini_api_key="test-secret-do-not-print",
        gemini_model="model-for-test",
        gemini_max_retries=retries,
        gemini_max_concurrency=concurrency,
        gemini_timeout_seconds=2,
    ))
    provider._client = client
    return provider


@pytest.mark.asyncio
async def test_genai_adapter_parses_pydantic_output_and_records_actual_usage() -> None:
    response = SimpleNamespace(
        text=structured_json(),
        usage_metadata=SimpleNamespace(prompt_token_count=31, candidates_token_count=19),
    )
    client = FakeClient(response=response)
    provider = provider_for(client)
    result = await provider.generate_structured(
        system_instruction="Only test data.", prompt="Fixture prompt.", response_model=AgentAnalysis,
    )
    assert result.value.role == AgentRole.BULL
    assert result.attempts == 1
    assert result.input_tokens == 31
    assert result.output_tokens == 19
    assert client.aio.models is client


@pytest.mark.asyncio
async def test_missing_credentials_and_rate_limit_errors_are_graceful() -> None:
    missing = GeminiProvider(Settings(gemini_api_key=None))
    assert not missing.status().configured
    with pytest.raises(LLMProviderError, match="missing_credentials"):
        await missing.generate_structured(system_instruction="", prompt="", response_model=AgentAnalysis)

    error = RuntimeError("private vendor response details")
    error.code = 429
    provider = provider_for(FakeClient(error=error))
    with pytest.raises(LLMProviderError) as exc:
        await provider.generate_structured(system_instruction="", prompt="", response_model=AgentAnalysis)
    assert exc.value.code == "rate_limited"
    assert "private" not in str(exc.value)


@pytest.mark.asyncio
async def test_malformed_response_is_bounded_and_classified() -> None:
    provider = provider_for(FakeClient(response=SimpleNamespace(text="not JSON", usage_metadata=None)), retries=1)
    with pytest.raises(LLMProviderError) as exc:
        await provider.generate_structured(system_instruction="", prompt="", response_model=AgentAnalysis)
    assert exc.value.code == "malformed_response"
    assert exc.value.attempts == 2
    assert provider.request_attempts == 2


@pytest.mark.asyncio
async def test_timeout_and_unavailable_model_are_classified(monkeypatch) -> None:
    async def timeout_immediately(awaitable, timeout):
        if hasattr(awaitable, "close"):
            awaitable.close()
        raise asyncio.TimeoutError

    monkeypatch.setattr("app.research.llm.asyncio.wait_for", timeout_immediately)
    provider = provider_for(FakeClient(response=SimpleNamespace(text=structured_json(), usage_metadata=None)))
    with pytest.raises(LLMProviderError) as timeout_error:
        await provider.generate_structured(system_instruction="", prompt="", response_model=AgentAnalysis)
    assert timeout_error.value.code == "timeout"
    monkeypatch.undo()

    error = RuntimeError("model unavailable detail")
    error.code = 404
    provider = provider_for(FakeClient(error=error))
    with pytest.raises(LLMProviderError) as model_error:
        await provider.generate_structured(system_instruction="", prompt="", response_model=AgentAnalysis)
    assert model_error.value.code == "model_unavailable"


@pytest.mark.asyncio
async def test_provider_concurrency_is_bounded() -> None:
    class SlowClient(FakeClient):
        def __init__(self):
            super().__init__(response=SimpleNamespace(text=structured_json(), usage_metadata=None))
            self.in_flight = 0
            self.max_in_flight = 0

        async def generate_content(self, **kwargs):
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            await asyncio.sleep(0.01)
            self.in_flight -= 1
            return self.response

    client = SlowClient()
    provider = provider_for(client, concurrency=1)
    await asyncio.gather(*(
        provider.generate_structured(system_instruction="", prompt=str(i), response_model=AgentAnalysis)
        for i in range(3)
    ))
    assert client.max_in_flight == 1

