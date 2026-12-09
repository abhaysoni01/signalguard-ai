"""FastAPI application entry point for SignalGuard AI Phase 1."""

from __future__ import annotations

from fastapi import FastAPI

from app.config import Settings, get_settings
from app.data.gateway import MarketDataGateway
from app.data.providers import UnconfiguredMarketDataProvider
from app.schemas import DataStatusResponse, HealthResponse


def create_app(
    *, settings: Settings | None = None, gateway: MarketDataGateway | None = None
) -> FastAPI:
    app_settings = settings or get_settings()
    data_gateway = gateway or MarketDataGateway(
        UnconfiguredMarketDataProvider(app_settings.market_data_provider),
        timeout_seconds=app_settings.provider_timeout_seconds,
        max_retries=app_settings.provider_max_retries,
        retry_delay_seconds=app_settings.provider_retry_delay_seconds,
        cache_ttl_seconds=app_settings.cache_ttl_seconds,
    )
    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="Evidence-first financial research for education; no trade execution.",
    )
    app.state.settings = app_settings
    app.state.market_data_gateway = data_gateway

    @app.get("/healthz", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(
            app_name=app_settings.app_name,
            version=app_settings.app_version,
            environment=app_settings.environment,
        )

    @app.get("/api/v1/data/status", response_model=DataStatusResponse, tags=["data"])
    async def data_status() -> DataStatusResponse:
        return await data_gateway.status()

    return app


app = create_app()

