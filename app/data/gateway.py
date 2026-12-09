"""Shared timeout/retry boundary around market data providers."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict

from app.data.providers import (
    MarketDataProvider,
    ProviderError,
    ProviderNoData,
    ProviderPolicyRestricted,
    ProviderUnavailable,
    ProviderTimeout,
)
from app.schemas import DataMode, DataStatusResponse, FreshnessState, PriceHistory, PriceHistoryRequest, ProviderStatus


class MarketDataGateway:
    def __init__(
        self,
        provider: MarketDataProvider,
        *,
        timeout_seconds: float = 5.0,
        max_retries: int = 1,
        retry_delay_seconds: float = 0.1,
        cache_ttl_seconds: int = 0,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if not 0 <= max_retries <= 3:
            raise ValueError("max_retries must be between 0 and 3")
        if retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds cannot be negative")
        if cache_ttl_seconds < 0:
            raise ValueError("cache_ttl_seconds cannot be negative")
        self.provider = provider
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cache: OrderedDict[
            tuple[str, object, object, object, object], tuple[float, PriceHistory]
        ] = OrderedDict()
        self._cache_limit = 128

    async def status(self) -> DataStatusResponse:
        try:
            provider_status = await asyncio.wait_for(
                self.provider.status(), timeout=self.timeout_seconds
            )
        except (TimeoutError, asyncio.TimeoutError):
            provider_status = ProviderStatus(
                provider_id=self.provider.provider_id,
                configured=True,
                connected=False,
                data_mode=DataMode.UNAVAILABLE,
                freshness=FreshnessState.UNAVAILABLE,
                detail="Provider status check timed out.",
            )
        except Exception as exc:
            provider_status = ProviderStatus(
                provider_id=self.provider.provider_id,
                configured=True,
                connected=False,
                data_mode=DataMode.UNAVAILABLE,
                freshness=FreshnessState.UNAVAILABLE,
                detail=f"Provider status check failed ({type(exc).__name__}).",
            )
        return DataStatusResponse(
            provider=provider_status,
            cache_ttl_seconds=self.cache_ttl_seconds,
        )

    async def fetch_history(self, request: PriceHistoryRequest) -> PriceHistory:
        key = (
            request.ticker,
            request.instrument_type,
            request.index_name,
            request.start_date,
            request.end_date,
        )
        cached = self._cache.get(key)
        if cached is not None:
            expires_at, history = cached
            if expires_at > time.monotonic():
                self._cache.move_to_end(key)
                return history.model_copy(update={"freshness": FreshnessState.STALE})
            del self._cache[key]

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                result = await asyncio.wait_for(
                    self.provider.fetch_history(request), timeout=self.timeout_seconds
                )
                if result.ticker != request.ticker:
                    raise ProviderError("Provider returned history for a different ticker")
                # Raw data is cached only with an affirmative provider retention signal.
                if (
                    self.cache_ttl_seconds
                    and result.retention_permitted is True
                    and result.data_mode != DataMode.SYNTHETIC
                ):
                    self._cache[key] = (
                        time.monotonic() + self.cache_ttl_seconds,
                        result,
                    )
                    self._cache.move_to_end(key)
                    while len(self._cache) > self._cache_limit:
                        self._cache.popitem(last=False)
                return result
            except ProviderPolicyRestricted:
                raise
            except (ProviderNoData, ProviderUnavailable):
                raise
            except (TimeoutError, asyncio.TimeoutError):
                last_error = ProviderTimeout("Market data provider timed out")
            except ProviderError as exc:
                last_error = exc
            except Exception as exc:
                last_error = ProviderError(
                    f"Market data provider failed ({type(exc).__name__})"
                )
            if attempt < self.max_retries and self.retry_delay_seconds:
                await asyncio.sleep(self.retry_delay_seconds * (attempt + 1))
        assert last_error is not None
        raise last_error

