"""Deterministic long-only paper portfolio sizing from licensed historical price risk."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.data.csv_provider import CsvMarketDataProvider
from app.schemas import (
    DataMode, PaperPortfolioAllocation, PaperPortfolioRequest, PaperPortfolioResponse,
    PortfolioStatus, PriceHistory,
)

MARKET_TZ = ZoneInfo("Asia/Kolkata")
TRADING_SESSIONS_PER_YEAR = 252
MIN_RETURN_OBSERVATIONS = 60


class PaperPortfolioService:
    def __init__(self, provider: CsvMarketDataProvider, *, simulation: bool = False) -> None:
        self.mode = DataMode.SYNTHETIC if simulation else DataMode.HISTORICAL
        self.provider = provider

    def simulate(self, request: PaperPortfolioRequest) -> PaperPortfolioResponse:
        now = datetime.now(timezone.utc)
        histories: list[PriceHistory] = []
        for ticker in request.tickers:
            history = self.provider.get_dataset(ticker)
            if history is None:
                return self._unavailable(request, now, f"No in-memory CSV history is loaded for {ticker}.")
            if history.data_mode != self.mode:
                return self._unavailable(request, now, f"{ticker} history is not historical market data; synthetic data is not eligible.")
            if history.display_permitted is not True or history.retention_permitted is not True:
                return self._unavailable(request, now, f"Required display or retention permission is not attested for {ticker}.")
            if any(bar.timestamp.astimezone(timezone.utc) > history.retrieved_at.astimezone(timezone.utc) + timedelta(minutes=5) for bar in history.bars):
                return self._unavailable(request, now, f"{ticker} history contains data dated after retrieval; future-dated bars are excluded.")
            histories.append(history)

        all_adjusted = all(all(bar.adjusted_close is not None for bar in history.bars) for history in histories)
        price_column = "adjusted_close" if all_adjusted else "close"
        series: dict[str, pd.Series] = {}
        for history in histories:
            values = {
                bar.timestamp.astimezone(MARKET_TZ).date(): getattr(bar, price_column)
                for bar in history.bars
            }
            series[history.ticker] = pd.Series(values, dtype=float)
        prices = pd.DataFrame(series).sort_index().dropna(how="any").tail(request.lookback_sessions + 1)
        returns = prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna(how="any")
        if len(returns) < MIN_RETURN_OBSERVATIONS:
            return self._unavailable(
                request, now,
                f"At least {MIN_RETURN_OBSERVATIONS} aligned daily return observations are required; found {len(returns)}.",
                observations=len(returns), basis=price_column,
            )

        vols = returns.std(ddof=1).to_numpy(dtype=float) * np.sqrt(TRADING_SESSIONS_PER_YEAR)
        if not np.isfinite(vols).all() or np.any(vols <= 1e-12):
            return self._unavailable(request, now, "Historical volatility is zero or invalid for at least one position.", observations=len(returns), basis=price_column)

        raw_scores = 1.0 / vols
        weights = self._capped_weights(raw_scores, request.max_single_position_weight)
        covariance = returns.cov().to_numpy(dtype=float) * TRADING_SESSIONS_PER_YEAR
        variance = float(weights @ covariance @ weights)
        portfolio_vol = float(np.sqrt(max(variance, 0.0)))
        if request.risk_target_annualized_volatility and portfolio_vol > request.risk_target_annualized_volatility:
            weights *= request.risk_target_annualized_volatility / portfolio_vol
            variance = float(weights @ covariance @ weights)
            portfolio_vol = float(np.sqrt(max(variance, 0.0)))

        paper_returns = returns.to_numpy(dtype=float) @ weights
        nav = np.cumprod(1.0 + paper_returns)
        rolling_20 = pd.Series(paper_returns).add(1).rolling(20).apply(np.prod, raw=True).sub(1).dropna()
        worst_20 = float(rolling_20.min()) if not rolling_20.empty else None
        historical_max_drawdown = float((pd.Series(nav) / pd.Series(nav).cummax() - 1).min())

        allocations = tuple(
            PaperPortfolioAllocation(
                ticker=ticker,
                weight=float(weight),
                value_amount=float(weight * request.starting_capital),
                historical_annualized_volatility=float(vol),
                source_id=history.source_id,
            )
            for ticker, weight, vol, history in zip(request.tickers, weights, vols, histories, strict=True)
            if weight > 0
        )
        invested = sum(item.weight for item in allocations)
        return PaperPortfolioResponse(
            portfolio_id=f"paper:{uuid4().hex}",
            status=PortfolioStatus.AVAILABLE,
            generated_at=now,
            allocations=allocations,
            cash_weight=max(0.0, 1.0 - invested),
            starting_capital=request.starting_capital,
            currency="INR",
            historical_annualized_volatility=portfolio_vol,
            max_single_position_weight=request.max_single_position_weight,
            lookback_sessions=request.lookback_sessions,
            aligned_return_observations=len(returns),
            data_mode=self.mode,
            price_basis=price_column,
            source_ids=tuple(history.source_id for history in histories),
            worst_observed_daily_return_pct=float(paper_returns.min()),
            worst_observed_20_session_return_pct=worst_20,
            historical_max_drawdown_pct=historical_max_drawdown,
            hypothetical_market_decline_pct=request.hypothetical_market_decline_pct,
            hypothetical_loss_amount=float(request.starting_capital * invested * abs(request.hypothetical_market_decline_pct)),
            hypothetical_remaining_value=float(request.starting_capital * (1.0 - invested * abs(request.hypothetical_market_decline_pct))),
            sector_exposure_available=False,
            sector_exposure_detail="Sector classifications are unavailable because the market dataset contains no sector metadata.",
            detail="Educational inverse-volatility paper sizing with a covariance-based historical risk cap; no orders were created.",
            limitations=(
                "Historical risk does not guarantee future risk or returns.",
                "Weights are illustrative paper allocations, not investment advice or trade instructions.",
                "Data rights are operator-attested and were not independently verified.",
                "This MVP uses in-memory licensed CSV history only and does not model transaction costs, liquidity, taxes, or corporate actions beyond supplied adjusted closes.",
            ),
        )

    @staticmethod
    def _capped_weights(scores: np.ndarray, cap: float) -> np.ndarray:
        weights = np.zeros_like(scores, dtype=float)
        active = set(range(len(scores)))
        remaining = 1.0
        while active and remaining > 1e-12:
            active_list = sorted(active)
            total_score = float(scores[active_list].sum())
            proposed = {idx: remaining * float(scores[idx]) / total_score for idx in active_list}
            capped = [idx for idx, weight in proposed.items() if weight > cap]
            if not capped:
                for idx, weight in proposed.items():
                    weights[idx] = weight
                break
            for idx in capped:
                weights[idx] = cap
                remaining -= cap
                active.remove(idx)
        return weights

    @staticmethod
    def _unavailable(request: PaperPortfolioRequest, now: datetime, detail: str, *, observations: int = 0, basis: str = "unavailable") -> PaperPortfolioResponse:
        return PaperPortfolioResponse(
            portfolio_id=f"paper:{uuid4().hex}", status=PortfolioStatus.UNAVAILABLE,
            generated_at=now, allocations=(), cash_weight=1,
            starting_capital=request.starting_capital,
            currency="INR",
            historical_annualized_volatility=None,
            max_single_position_weight=request.max_single_position_weight,
            lookback_sessions=request.lookback_sessions, aligned_return_observations=observations,
            data_mode=DataMode.UNAVAILABLE, price_basis=basis, source_ids=(), detail=detail,
            hypothetical_market_decline_pct=request.hypothetical_market_decline_pct,
            limitations=("No paper weights are produced when eligible history is unavailable.",),
        )
