"""Provider interfaces and the fail-closed default provider."""

from __future__ import annotations

from typing import Protocol

from app.schemas import (
    DataMode,
    FreshnessState,
    PriceHistory,
    PriceHistoryRequest,
    ProviderStatus,
)


class ProviderError(RuntimeError):
    """Base exception for market data provider failures."""


class ProviderUnavailable(ProviderError):
    """Raised when no usable provider has been configured."""


class ProviderTimeout(ProviderError):
    """Raised when a provider operation exceeds its configured timeout."""


class ProviderPolicyRestricted(ProviderError):
    """Raised when configured data rights do not permit the requested use."""


class ProviderNoData(ProviderError):
    """Raised when a provider has no records for a valid query."""


class MarketDataProvider(Protocol):
    @property
    def provider_id(self) -> str: ...

    async def status(self) -> ProviderStatus: ...

    async def fetch_history(self, request: PriceHistoryRequest) -> PriceHistory: ...


class UnconfiguredMarketDataProvider:
    """Explicit no-data provider; it never fabricates a market response."""

    def __init__(self, requested_provider: str = "unconfigured") -> None:
        self.provider_id = requested_provider

    async def status(self) -> ProviderStatus:
        return ProviderStatus(
            provider_id=self.provider_id,
            configured=False,
            available=False,
            connected=False,
            data_mode=DataMode.UNAVAILABLE,
            freshness=FreshnessState.UNAVAILABLE,
            detail=(
                "No market data provider is configured."
                if self.provider_id == "unconfigured"
                else f"No adapter is registered for provider '{self.provider_id}'."
            ),
        )

    async def fetch_history(self, request: PriceHistoryRequest) -> PriceHistory:
        del request
        raise ProviderUnavailable("No market data provider is configured")

