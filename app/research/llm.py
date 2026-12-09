"""Replaceable asynchronous structured LLM interface and Google GenAI adapter."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import Settings


T = TypeVar("T", bound=BaseModel)
GEMINI_UNSUPPORTED_JSON_SCHEMA_KEYS = frozenset({"default", "minLength", "maxLength", "pattern"})


def gemini_response_json_schema(response_model: type[BaseModel]) -> dict:
    """Return a Gemini-supported JSON Schema; Pydantic still validates every result locally."""
    schema = response_model.model_json_schema()

    def strip_unsupported(node):
        if isinstance(node, dict):
            for key in tuple(node):
                if key in GEMINI_UNSUPPORTED_JSON_SCHEMA_KEYS:
                    node.pop(key)
                else:
                    strip_unsupported(node[key])
        elif isinstance(node, list):
            for item in node:
                strip_unsupported(item)

    strip_unsupported(schema)
    return schema


class LLMProviderError(RuntimeError):
    def __init__(self, code: str, *, attempts: int = 1, diagnostic: dict | None = None) -> None:
        self.code = code
        self.attempts = attempts
        self.diagnostic = diagnostic or {}
        super().__init__(code)


@dataclass(frozen=True)
class LLMUsage:
    value: BaseModel
    attempts: int
    input_tokens: int | None
    output_tokens: int | None
    elapsed_ms: int


class LLMProvider(Protocol):
    async def generate_structured(
        self, *, system_instruction: str, prompt: str, response_model: type[T]
    ) -> LLMUsage: ...

    def status(self): ...


class GeminiProvider:
    """Uses Google's official async GenAI SDK, without tools or external access."""

    provider_id = "gemini"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._semaphore = asyncio.Semaphore(settings.gemini_max_concurrency)
        self._client = None
        self.request_attempts = 0
        self._last_available: bool | None = None
        self.last_error: dict[str, str | int | None] | None = None

    def status(self):
        from app.schemas import LLMProviderStatus

        configured = bool(self.settings.gemini_api_key and self.settings.gemini_model)
        return LLMProviderStatus(
            configured=configured,
            available=self._last_available if configured else False,
            model=self.settings.gemini_model,
            connection_checked=self._last_available is not None,
            detail=(
                "Credentials and model are configured; no live connectivity check has run yet."
                if configured and self._last_available is None
                else "Gemini generation previously succeeded."
                if self._last_available
                else "Gemini generation previously failed; check credentials, model, or provider connectivity."
                if configured
                else "Gemini API key is not configured."
            ),
        )

    def _get_client(self):
        if not self.settings.gemini_api_key:
            raise LLMProviderError("missing_credentials")
        if self._client is None:
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise LLMProviderError("sdk_unavailable") from exc
            options = types.HttpOptions(
                api_version="v1beta",
                timeout=int(self.settings.gemini_timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            self._client = genai.Client(
                api_key=self.settings.gemini_api_key.get_secret_value(),
                http_options=options,
            )
        return self._client

    async def generate_structured(
        self, *, system_instruction: str, prompt: str, response_model: type[T]
    ) -> LLMUsage:
        if not self.settings.gemini_api_key:
            raise LLMProviderError("missing_credentials", attempts=0)
        start = time.perf_counter()
        last_code = "provider_unavailable"
        last_diagnostic: dict[str, str | int | None] = {}
        attempts_made = 0
        for attempt in range(1, self.settings.gemini_max_retries + 2):
            self.request_attempts += 1
            attempts_made = attempt
            try:
                from google.genai import types
                client = self._get_client()
                async with self._semaphore:
                    response = await asyncio.wait_for(
                        client.aio.models.generate_content(
                            model=self.settings.gemini_model,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                system_instruction=system_instruction,
                                response_mime_type="application/json",
                                response_json_schema=gemini_response_json_schema(response_model),
                                temperature=0.15,
                                max_output_tokens=1600,
                                automatic_continuation=False,
                            ),
                        ),
                        timeout=self.settings.gemini_timeout_seconds,
                    )
                raw = getattr(response, "text", None)
                self._last_available = True
                self.last_error = None
                if not raw:
                    raise LLMProviderError("malformed_response", attempts=attempt)
                parsed = response_model.model_validate_json(raw)
                usage = getattr(response, "usage_metadata", None)
                return LLMUsage(
                    value=parsed,
                    attempts=attempt,
                    input_tokens=getattr(usage, "prompt_token_count", None),
                    output_tokens=getattr(usage, "candidates_token_count", None),
                    elapsed_ms=int((time.perf_counter() - start) * 1000),
                )
            except asyncio.TimeoutError as exc:
                last_code = "timeout"
                last_diagnostic = self._sanitize_exception(exc)
            except LLMProviderError as exc:
                last_code = exc.code
                last_diagnostic = exc.diagnostic
            except (ValidationError, json.JSONDecodeError):
                last_code = "malformed_response"
                last_diagnostic = {"exception_type": "ResponseValidationError", "http_status": None,
                                   "provider_code": None, "provider_status": None,
                                   "message": "Provider output failed local Pydantic/JSON validation."}
            except Exception as exc:
                last_diagnostic = self._sanitize_exception(exc)
                code = last_diagnostic.get("http_status") or last_diagnostic.get("provider_code") or last_diagnostic.get("provider_status")
                code_text = str(code).upper()[:64]
                if code == 429 or "429" in code_text or "RESOURCE_EXHAUSTED" in code_text:
                    last_code = "rate_limited"
                elif code == 404 or "404" in code_text or "NOT_FOUND" in code_text:
                    last_code = "model_unavailable"
                elif code in (401, 403) or "401" in code_text or "403" in code_text or "PERMISSION_DENIED" in code_text or "UNAUTHENTICATED" in code_text:
                    last_code = "authentication_failed"
                elif code == 400 or "400" in code_text or "INVALID_ARGUMENT" in code_text:
                    last_code = "request_rejected"
                elif type(exc).__name__ in {"ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "TimeoutException"}:
                    last_code = "network_error"
                elif type(exc).__name__ in {"TypeError", "AttributeError", "ValueError"}:
                    last_code = "sdk_request_error"
                elif isinstance(last_diagnostic.get("http_status"), int) and last_diagnostic["http_status"] >= 500:
                    last_code = "provider_server_error"
                elif type(exc).__name__ in {"APIError", "ClientError", "ServerError"}:
                    last_code = "provider_api_error"
                else:
                    last_code = "provider_error"
            self.last_error = {
                "code": last_code,
                **last_diagnostic,
            }
            transient = last_code in {"timeout", "rate_limited", "network_error", "provider_server_error", "malformed_response"}
            if transient and attempt <= self.settings.gemini_max_retries:
                await asyncio.sleep(min(0.25 * (2 ** (attempt - 1)), 1.0))
            elif not transient:
                break
        self._last_available = False
        raise LLMProviderError(last_code, attempts=attempts_made, diagnostic=last_diagnostic)

    def _sanitize_exception(self, exc: Exception) -> dict[str, str | int | None]:
        response = getattr(exc, "response", None)
        raw_code = getattr(exc, "code", None)
        raw_status = getattr(exc, "status", None)
        raw_http = getattr(response, "status_code", None) or getattr(exc, "status_code", None)
        if raw_http is None and isinstance(raw_code, int) and 100 <= raw_code <= 599:
            raw_http = raw_code
        provider_code = str(raw_code) if raw_code is not None and not isinstance(raw_code, int) else None
        provider_status = str(raw_status) if raw_status is not None else None
        message = str(getattr(exc, "message", None) or exc)
        secret = self.settings.gemini_api_key.get_secret_value() if self.settings.gemini_api_key else ""
        if secret:
            message = message.replace(secret, "[REDACTED]")
        message = re.sub(r"(?i)AIza[0-9A-Za-z_-]{20,}", "[REDACTED_KEY]", message)
        message = re.sub(r"(?i)(authorization|x-goog-api-key|api[_-]?key)\s*[:=]\s*[^\s,;]+", r"\1=[REDACTED]", message)
        message = re.sub(r"(?i)bearer\s+[^\s,;]+", "Bearer [REDACTED]", message)
        message = re.sub(r"(?is)(request\s+)?headers\s*[:=]\s*(?:\{[^}]*\}|\[[^]]*\])", "headers=[REDACTED]", message)
        message = re.sub(r"https?://\S+", "[URL_REDACTED]", message)
        message = re.sub(r"\s+", " ", message).strip()[:300]
        if provider_code and not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", provider_code):
            provider_code = "[REDACTED]"
        if provider_status and not re.fullmatch(r"[A-Za-z0-9_. -]{1,80}", provider_status):
            provider_status = "[REDACTED]"
        return {
            "exception_type": type(exc).__name__[:80],
            "http_status": raw_http if isinstance(raw_http, int) else None,
            "provider_code": provider_code,
            "provider_status": provider_status,
            "message": message,
        }

    async def aclose(self) -> None:
        if self._client is not None:
            try:
                await self._client.aio.aclose()
            finally:
                self._client = None

