from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.research.llm import GeminiProvider, LLMProviderError, gemini_response_json_schema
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
        self.calls = 0
        self.kwargs = None

    async def generate_content(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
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
    assert client.kwargs["config"].response_json_schema["type"] == "object"
    assert client.kwargs["config"].response_schema is None
    assert client.kwargs["config"].http_options is None


def test_gemini_wire_schema_removes_only_unsupported_json_schema_keywords() -> None:
    schema = gemini_response_json_schema(AgentAnalysis)
    forbidden = {"default", "minLength", "maxLength", "pattern"}

    def keys(value):
        if isinstance(value, dict):
            return set(value).union(*(keys(child) for child in value.values()))
        if isinstance(value, list):
            return set().union(*(keys(child) for child in value))
        return set()

    assert not (keys(schema) & forbidden)
    assert "properties" in schema
    assert "required" in schema
    assert "pattern" in AgentAnalysis.model_json_schema()["$defs"]["AgentClaim"]["properties"]["claim_id"]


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
async def test_permanent_client_error_is_not_retried_and_diagnostics_redact_secrets() -> None:
    class BadRequest(Exception):
        code = 400
        status = "INVALID_ARGUMENT"
        message = "Request rejected; x-goog-api-key: test-secret-do-not-print"

    client = FakeClient(error=BadRequest())
    provider = provider_for(client, retries=2)
    with pytest.raises(LLMProviderError) as error:
        await provider.generate_structured(system_instruction="", prompt="safe", response_model=AgentAnalysis)
    assert error.value.code == "request_rejected"
    assert error.value.attempts == 1
    assert client.calls == 1
    assert provider.request_attempts == 1
    assert provider.last_error["exception_type"] == "BadRequest"
    assert provider.last_error["http_status"] == 400
    assert provider.last_error["provider_status"] == "INVALID_ARGUMENT"
    assert "test-secret-do-not-print" not in str(provider.last_error)


@pytest.mark.asyncio
async def test_transient_server_error_is_retried_within_configured_bound() -> None:
    class TemporaryServerError(Exception):
        code = 503
        status = "UNAVAILABLE"
        message = "temporary provider outage"

    client = FakeClient(error=TemporaryServerError())
    provider = provider_for(client, retries=1)
    with pytest.raises(LLMProviderError) as error:
        await provider.generate_structured(system_instruction="", prompt="safe", response_model=AgentAnalysis)
    assert error.value.code == "provider_server_error"
    assert error.value.attempts == 2
    assert client.calls == 2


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

