"""Environment-backed configuration with secrets masked from representations."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import SecretStr


# Local development convenience; deployment environment variables take precedence.
# Existing .env is ignored by Git and its contents are never logged or returned.
load_dotenv(override=False)

DEFAULT_EVIDENCE_ALLOWED_HOSTS = (
    "sec.gov",
    "data.sec.gov",
    "nseindia.com",
    "nseindia.in",
    "bseindia.com",
    "rbi.org.in",
    "sebi.gov.in",
)


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _bounded_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    app_name: str = "SignalGuard AI"
    app_version: str = "0.1.0"
    environment: str = "development"
    market_data_provider: str = "unconfigured"
    provider_timeout_seconds: float = 5.0
    provider_max_retries: int = 1
    provider_retry_delay_seconds: float = 0.1
    cache_ttl_seconds: int = 0
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_api_key: SecretStr | None = None
    gemini_timeout_seconds: float = 45.0
    gemini_max_retries: int = 1
    gemini_max_concurrency: int = 1
    gemini_min_request_interval_seconds: float = 6.0
    gemini_max_rpm: int = 10
    gemini_daily_request_budget: int = 100
    nse_mcp_display_permitted: bool = False
    yfinance_display_permitted: bool = False
    yfinance_training_permitted: bool = False
    yfinance_retention_permitted: bool = False
    yfinance_third_party_processing_permitted: bool = False
    evidence_allowed_hosts: tuple[str, ...] = DEFAULT_EVIDENCE_ALLOWED_HOSTS
    sec_user_agent: str | None = None

    def __post_init__(self) -> None:
        # Keep direct construction just as safe as values loaded from the environment.
        if isinstance(self.gemini_api_key, str):
            object.__setattr__(self, "gemini_api_key", SecretStr(self.gemini_api_key))

    @classmethod
    def from_env(cls) -> "Settings":
        provider = os.getenv("MARKET_DATA_PROVIDER", "unconfigured").strip().lower()
        if not provider or len(provider) > 64:
            raise ValueError("MARKET_DATA_PROVIDER must contain 1 to 64 characters")
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        if not model or len(model) > 128:
            raise ValueError("GEMINI_MODEL must contain 1 to 128 characters")
        raw_key = os.getenv("GEMINI_API_KEY")
        raw_hosts = os.getenv("EVIDENCE_ALLOWED_HOSTS")
        hosts = (
            tuple(sorted({host.strip().lower().rstrip(".") for host in raw_hosts.split(",") if host.strip()}))
            if raw_hosts is not None
            else DEFAULT_EVIDENCE_ALLOWED_HOSTS
        )
        if any(not host or "/" in host or ":" in host for host in hosts):
            raise ValueError("EVIDENCE_ALLOWED_HOSTS must be a comma-separated list of hostnames")
        return cls(
            environment=os.getenv(
                "APP_ENV", "production" if os.getenv("RENDER") or os.getenv("K_SERVICE") else "development"
            ).strip().lower(),
            market_data_provider=provider,
            provider_timeout_seconds=_bounded_float("PROVIDER_TIMEOUT_SECONDS", 5.0, 0.1, 60.0),
            provider_max_retries=_bounded_int("PROVIDER_MAX_RETRIES", 1, 0, 3),
            provider_retry_delay_seconds=_bounded_float("PROVIDER_RETRY_DELAY_SECONDS", 0.1, 0.0, 5.0),
            cache_ttl_seconds=_bounded_int("CACHE_TTL_SECONDS", 0, 0, 86400),
            gemini_model=model,
            gemini_api_key=SecretStr(raw_key) if raw_key else None,
            gemini_timeout_seconds=_bounded_float("GEMINI_TIMEOUT_SECONDS", 45.0, 1.0, 180.0),
            gemini_max_retries=_bounded_int("GEMINI_MAX_RETRIES", 1, 0, 2),
            gemini_max_concurrency=_bounded_int("GEMINI_MAX_CONCURRENCY", 1, 1, 4),
            gemini_min_request_interval_seconds=_bounded_float("GEMINI_MIN_REQUEST_INTERVAL_SECONDS", 6.0, 6.0, 120.0),
            gemini_max_rpm=_bounded_int("GEMINI_MAX_RPM", 10, 1, 10),
            gemini_daily_request_budget=_bounded_int("GEMINI_DAILY_REQUEST_BUDGET", 100, 1, 500),
            nse_mcp_display_permitted=os.getenv("NSE_MCP_DISPLAY_PERMITTED", "false").strip().lower()
            in {"1", "true", "yes"},
            yfinance_display_permitted=os.getenv("YFINANCE_DISPLAY_PERMITTED", "false").strip().lower() in {"1", "true", "yes"},
            yfinance_training_permitted=os.getenv("YFINANCE_TRAINING_PERMITTED", "false").strip().lower() in {"1", "true", "yes"},
            yfinance_retention_permitted=os.getenv("YFINANCE_RETENTION_PERMITTED", "false").strip().lower() in {"1", "true", "yes"},
            yfinance_third_party_processing_permitted=os.getenv("YFINANCE_THIRD_PARTY_PROCESSING_PERMITTED", "false").strip().lower() in {"1", "true", "yes"},
            evidence_allowed_hosts=hosts,
            sec_user_agent=(os.getenv("SEC_USER_AGENT", "").strip() or None),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return settings once per process; tests can clear this cache."""
    return Settings.from_env()

