from __future__ import annotations

import httpx
import numpy as np
import pytest

from app.config import Settings
from app.data.csv_provider import CsvMarketDataProvider
from app.main import create_app
from app.portfolio.service import PaperPortfolioService
from app.schemas import DataMode, PaperPortfolioRequest
from tests.test_forecasting import make_history


def seed_provider(*, synthetic=False, permitted=True):
    provider = CsvMarketDataProvider()
    dates = __import__("pandas").bdate_range("2023-01-02", periods=260).date.tolist()
    rng = np.random.default_rng(131)
    for idx, ticker in enumerate(("ALPHA", "BETA", "GAMMA", "DELTA")):
        returns = rng.normal(0.0002, 0.008 + idx * 0.002, len(dates))
        prices = 100 * np.cumprod(1 + returns)
        history = make_history(ticker, prices, dates=dates)
        history = history.model_copy(update={
            "data_mode": DataMode.SYNTHETIC if synthetic else DataMode.HISTORICAL,
            "display_permitted": permitted,
            "retention_permitted": permitted,
        })
        provider._datasets[(ticker, history.instrument_type)] = history
    return provider


def test_portfolio_uses_volatility_caps_and_keeps_uninvested_cash() -> None:
    provider = seed_provider()
    result = PaperPortfolioService(provider).simulate(PaperPortfolioRequest(
        tickers=("alpha", "beta", "gamma", "delta"),
        lookback_sessions=200,
        max_single_position_weight=0.30,
        risk_target_annualized_volatility=0.10,
    ))
    assert result.status == "available"
    assert result.data_mode == DataMode.HISTORICAL
    assert result.aligned_return_observations >= 60
    assert all(position.weight <= 0.30 for position in result.allocations)
    assert sum(position.weight for position in result.allocations) + result.cash_weight == pytest.approx(1.0)
    assert result.historical_annualized_volatility <= 0.100001
    assert "no orders" in result.detail


def test_portfolio_refuses_synthetic_or_unpermitted_history() -> None:
    request = PaperPortfolioRequest(tickers=("ALPHA", "BETA"))
    synthetic = PaperPortfolioService(seed_provider(synthetic=True)).simulate(request)
    unpermitted = PaperPortfolioService(seed_provider(permitted=False)).simulate(request)
    assert synthetic.status == "unavailable" and not synthetic.allocations
    assert unpermitted.status == "unavailable" and not unpermitted.allocations


def test_portfolio_is_unavailable_without_history_and_requires_unique_tickers() -> None:
    result = PaperPortfolioService(CsvMarketDataProvider()).simulate(PaperPortfolioRequest(tickers=("A", "B")))
    assert result.status == "unavailable"
    assert result.cash_weight == 1
    with pytest.raises(Exception):
        PaperPortfolioRequest(tickers=("A", "a"))


@pytest.mark.asyncio
async def test_paper_portfolio_api_returns_only_simulated_allocations() -> None:
    app = create_app(settings=Settings(gemini_api_key=None))
    app.state.csv_provider._datasets.update(seed_provider()._datasets)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/v1/portfolios/paper-simulations", json={
            "tickers": ["ALPHA", "BETA", "GAMMA", "DELTA"],
            "lookback_sessions": 180,
            "max_single_position_weight": 0.3,
            "risk_target_annualized_volatility": 0.12,
        })
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "available"
    assert body["data_mode"] == "historical"
    assert "no orders" in body["detail"]
    assert body["cash_weight"] >= 0
    assert sum(position["weight"] for position in body["allocations"]) + body["cash_weight"] <= 1.000001
