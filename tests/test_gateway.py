import asyncio
from datetime import date, datetime, timezone

import pytest

from app.data.gateway import MarketDataGateway
from app.data.providers import ProviderUnavailable, UnconfiguredMarketDataProvider
from app.schemas import (
    DataMode, FreshnessState, PriceBar, PriceHistory, PriceHistoryRequest, ProviderStatus,
)


class MemoryProvider:
    provider_id = "test-memory"

    def __init__(
        self, *, failures: int = 0, timeout: bool = False,
        retention_permitted: bool | None = True,
    ) -> None:
        self.failures = failures
        self.calls = 0
        self.timeout = timeout
        self.retention_permitted = retention_permitted

    async def status(self) -> ProviderStatus:
        return ProviderStatus(
            provider_id=self.provider_id, configured=True, connected=True,
            data_mode=DataMode.HISTORICAL, freshness=FreshnessState.FRESH,
            latest_data_at=datetime(2025, 1, 2, tzinfo=timezone.utc),
        )

    async def fetch_history(self, request: PriceHistoryRequest) -> PriceHistory:
        self.calls += 1
        if self.timeout:
            await asyncio.sleep(0.05)
        if self.failures:
            self.failures -= 1
            raise ConnectionError("test provider unavailable")
        return PriceHistory(
            ticker=request.ticker, provider_id=self.provider_id,
            source_id="test-only:history", retrieved_at=datetime.now(timezone.utc),
            data_mode=DataMode.HISTORICAL, freshness=FreshnessState.FRESH,
            retention_permitted=self.retention_permitted,
            bars=(PriceBar(
                timestamp=datetime(2025, 1, 2, tzinfo=timezone.utc),
                open=10, high=12, low=9, close=11, volume=100,
            ),),
        )


def request() -> PriceHistoryRequest:
    return PriceHistoryRequest(
        ticker="sample", start_date=date(2025, 1, 1), end_date=date(2025, 1, 3)
    )


@pytest.mark.asyncio
async def test_gateway_returns_normalized_provider_history() -> None:
    provider = MemoryProvider()
    result = await MarketDataGateway(provider).fetch_history(request())
    assert result.ticker == "SAMPLE"
    assert result.provider_id == "test-memory"
    assert result.data_mode == DataMode.HISTORICAL
    assert len(result.bars) == 1


@pytest.mark.asyncio
async def test_gateway_retries_within_configured_bound() -> None:
    provider = MemoryProvider(failures=1)
    await MarketDataGateway(provider, max_retries=1, retry_delay_seconds=0).fetch_history(request())
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_gateway_stops_after_bounded_retries() -> None:
    provider = MemoryProvider(failures=5)
    with pytest.raises(Exception, match="provider failed"):
        await MarketDataGateway(provider, max_retries=2, retry_delay_seconds=0).fetch_history(request())
    assert provider.calls == 3


@pytest.mark.asyncio
async def test_gateway_times_out_without_returning_fake_data() -> None:
    provider = MemoryProvider(timeout=True)
    with pytest.raises(Exception, match="timed out"):
        await MarketDataGateway(provider, timeout_seconds=0.001, max_retries=0).fetch_history(request())


@pytest.mark.asyncio
async def test_unconfigured_provider_is_explicitly_unavailable() -> None:
    gateway = MarketDataGateway(UnconfiguredMarketDataProvider())
    status = await gateway.status()
    assert status.provider.configured is False
    assert status.provider.data_mode == DataMode.UNAVAILABLE
    with pytest.raises(ProviderUnavailable):
        await gateway.fetch_history(request())


@pytest.mark.asyncio
async def test_gateway_caches_only_when_provider_allows_retention() -> None:
    provider = MemoryProvider()
    gateway = MarketDataGateway(provider, cache_ttl_seconds=60)
    first = await gateway.fetch_history(request())
    second = await gateway.fetch_history(request())
    assert first.freshness == FreshnessState.FRESH
    assert second.freshness == FreshnessState.STALE
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_gateway_does_not_cache_without_provider_permission() -> None:
    provider = MemoryProvider(retention_permitted=False)
    gateway = MarketDataGateway(provider, cache_ttl_seconds=60)
    await gateway.fetch_history(request())
    await gateway.fetch_history(request())
    assert provider.calls == 2

