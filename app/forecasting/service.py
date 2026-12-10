"""CSV-backed forecast orchestration with rights checks and in-process fit caching."""

from __future__ import annotations

import hashlib
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import numpy as np

from app.data.csv_provider import CsvMarketDataProvider
from app.data.providers import ProviderError, ProviderNoData
from app.forecasting.features import FEATURE_NAMES, HORIZON, FeatureSet, build_features
from app.forecasting.models import ForecastModel, TrainingRightsError, TrainingSet, new_model
from app.forecasting.validation import Evaluation, walk_forward_evaluate
from app.schemas import (
    DataMode,
    ForecastAvailabilityResponse,
    ForecastEvaluationResponse,
    ForecastMetrics,
    ForecastModelAvailability,
    ForecastResponse,
    ForecastSourceProvenance,
    ForecastStatus,
    ForecastValidationStatus,
    FreshnessState,
    InstrumentType,
    ModelEvaluationResult,
    PriceHistory,
    PriceHistoryRequest,
)


BENCHMARK_TICKER = "NIFTY50"
BENCHMARK_LABEL = "NIFTY 50"
MARKET_TZ = ZoneInfo("Asia/Kolkata")
DATA_LOOKBACK_DAYS = 5 * 366
MIN_TRAINING_SAMPLES = 40
MODEL_IDS = ("historical_empirical_baseline", "logistic_regression")


class ForecastService:
    def __init__(self, csv_provider: CsvMarketDataProvider, *, simulation: bool = False) -> None:
        self.simulation = simulation
        self.mode = DataMode.SYNTHETIC if simulation else DataMode.HISTORICAL
        self.benchmark = "SIMINDEX" if simulation else BENCHMARK_TICKER
        self.label = "Fictional Lab Index" if simulation else BENCHMARK_LABEL
        self.csv_provider = csv_provider
        self._models: dict[tuple[str, str], ForecastModel] = {}
        self._evaluations: dict[str, dict[str, Evaluation | None]] = {}
        self._data: dict[str, tuple[PriceHistory, PriceHistory, FeatureSet, str]] = {}

    async def histories(self, ticker: str) -> tuple[PriceHistory, PriceHistory]:
        end = datetime.now(MARKET_TZ).date() + timedelta(days=1)
        start = end - timedelta(days=DATA_LOOKBACK_DAYS)
        stock = await self.csv_provider.fetch_history(PriceHistoryRequest(
            ticker=ticker,
            start_date=start,
            end_date=end,
        ))
        benchmark = await self.csv_provider.fetch_history(PriceHistoryRequest(
            ticker=self.benchmark,
            start_date=start,
            end_date=end,
            instrument_type=InstrumentType.INDEX,
            index_name=self.label,
        ))
        return stock, benchmark

    def _data_rights_allowed(self, stock: PriceHistory, benchmark: PriceHistory) -> bool:
        return all(
            history.training_permitted is True
            and history.display_permitted is True
            and history.data_mode == self.mode
            for history in (stock, benchmark)
        )

    @staticmethod
    def _validate_histories(stock: PriceHistory, benchmark: PriceHistory, *, simulation: bool = False) -> str | None:
        if not simulation and DataMode.SYNTHETIC in (stock.data_mode, benchmark.data_mode):
            return "Synthetic data cannot produce public forecasts or evaluation results."
        if not stock.bars or not benchmark.bars:
            return "Stock and benchmark histories are required."
        for history in (stock, benchmark):
            retrieved = history.retrieved_at.astimezone(timezone.utc)
            if any(bar.timestamp.astimezone(timezone.utc) > retrieved + timedelta(minutes=5) for bar in history.bars):
                return "A source contains bars dated after its retrieval timestamp."
        return None

    def _features(self, ticker: str, stock: PriceHistory, benchmark: PriceHistory) -> tuple[FeatureSet, str]:
        digest = hashlib.sha256(
            f"{ticker}|{stock.content_sha256}|{benchmark.content_sha256}|{stock.source_id}|{benchmark.source_id}".encode()
        ).hexdigest()
        cached = self._data.get(digest)
        if cached:
            return cached[2], digest
        features = build_features(stock, benchmark)
        self._data[digest] = (stock, benchmark, features, ticker)
        return features, digest

    def _evaluation(self, key: str, features: FeatureSet, stock: PriceHistory, benchmark: PriceHistory) -> dict[str, Evaluation | None]:
        if key not in self._evaluations:
            permitted = self._data_rights_allowed(stock, benchmark)
            self._evaluations[key] = walk_forward_evaluate(
                features.frame,
                training_permitted=permitted,
                source_ids=(stock.source_id, benchmark.source_id),
                data_mode=self.mode, simulation=self.simulation,
            )
        return self._evaluations[key]

    @staticmethod
    def _freshness(stock: PriceHistory, benchmark: PriceHistory) -> FreshnessState:
        if FreshnessState.UNAVAILABLE in (stock.freshness, benchmark.freshness):
            return FreshnessState.UNAVAILABLE
        if FreshnessState.STALE in (stock.freshness, benchmark.freshness):
            return FreshnessState.STALE
        if FreshnessState.UNKNOWN in (stock.freshness, benchmark.freshness):
            return FreshnessState.UNKNOWN
        return FreshnessState.FRESH

    @staticmethod
    def _as_of(stock: PriceHistory, benchmark: PriceHistory) -> datetime:
        stock_dates = {bar.timestamp.astimezone(MARKET_TZ).date() for bar in stock.bars}
        benchmark_dates = {bar.timestamp.astimezone(MARKET_TZ).date() for bar in benchmark.bars}
        common_dates = stock_dates & benchmark_dates
        aligned_day = max(common_dates) if common_dates else min(max(stock_dates), max(benchmark_dates))
        return datetime.combine(aligned_day, time(15, 30), tzinfo=MARKET_TZ)

    def _unavailable(
        self, ticker: str, reason: str, *, stock: PriceHistory | None = None, benchmark: PriceHistory | None = None,
    ) -> ForecastResponse:
        histories = tuple(x for x in (stock, benchmark) if x is not None)
        sources = tuple(history.source_id for history in histories)
        return ForecastResponse(
            status=ForecastStatus.UNAVAILABLE,
            ticker=ticker,
            benchmark=self.label,
            event=f"{ticker} price return exceeds {self.label} price return over the next {HORIZON} common trading sessions",
            as_of=self._as_of(stock, benchmark) if stock and benchmark and stock.bars and benchmark.bars else datetime.now(timezone.utc),
            generated_at=datetime.now(timezone.utc),
            model_id="logistic_regression",
            methodology="Logistic regression is the primary trained MVP model; no probability is returned when permitted data or adequate history is unavailable.",
            probability=None,
            quantitative_model_probability=None,
            source_ids=sources,
            data_freshness=self._freshness(stock, benchmark) if stock and benchmark else FreshnessState.UNAVAILABLE,
            data_mode=DataMode.UNAVAILABLE,
            validation_status=ForecastValidationStatus.INSUFFICIENT_HISTORY,
            uncertainty=reason,
            limitations=(reason,),
        )

    async def forecast(self, ticker: str, *, model_id: str = "logistic_regression") -> ForecastResponse:
        ticker = ticker.upper()
        if model_id not in MODEL_IDS:
            return self._unavailable(ticker, f"Unknown model '{model_id}'.")
        try:
            stock, benchmark = await self.histories(ticker)
        except (ProviderNoData, ProviderError) as exc:
            return self._unavailable(ticker, str(exc))
        invalid = self._validate_histories(stock, benchmark, simulation=self.simulation)
        if invalid:
            return self._unavailable(ticker, invalid, stock=stock, benchmark=benchmark)
        # Rights are checked before any estimator or evaluation fit can run.
        if not self._data_rights_allowed(stock, benchmark):
            return self._unavailable(ticker, "Training and forecast display rights are not affirmatively permitted for both sources.", stock=stock, benchmark=benchmark)
        try:
            features, digest = self._features(ticker, stock, benchmark)
        except ValueError as exc:
            return self._unavailable(ticker, str(exc), stock=stock, benchmark=benchmark)
        frame = features.frame
        training = frame.loc[:, [*FEATURE_NAMES, "target"]].replace([float("inf"), float("-inf")], np.nan).dropna()
        forecast_rows = frame.loc[:, FEATURE_NAMES].replace([float("inf"), float("-inf")], np.nan).dropna()
        if len(training) < MIN_TRAINING_SAMPLES or training["target"].nunique() < 2 or forecast_rows.empty:
            return self._unavailable(ticker, "Insufficient aligned history or target variation to support this model.", stock=stock, benchmark=benchmark)
        evals = self._evaluation(digest, features, stock, benchmark)
        eval_result = evals.get(model_id)
        validation = ForecastValidationStatus.WALK_FORWARD if eval_result else ForecastValidationStatus.INSUFFICIENT_HISTORY
        model_key = (digest, model_id)
        model = self._models.get(model_key)
        if model is None:
            model = new_model(model_id)
            try:
                model.fit(TrainingSet(
                    features=training.loc[:, FEATURE_NAMES],
                    target=training["target"],
                    training_permitted=True,
                    source_ids=(stock.source_id, benchmark.source_id),
                    data_mode=self.mode, simulation=self.simulation,
                ))
            except (TrainingRightsError, ValueError) as exc:
                return self._unavailable(ticker, str(exc), stock=stock, benchmark=benchmark)
            self._models[model_key] = model
        latest_features = forecast_rows.iloc[[-1]]
        probability = float(model.predict_probability(latest_features)[0])
        as_of = self._as_of(stock, benchmark)
        limitations = [
            "These are price returns, not total returns; dividends are excluded.",
            "Stock and benchmark are compared only on shared trading dates.",
            "Unadjusted close is used for both series unless both sources provide complete adjusted-close values.",
            "Statistical associations are not evidence of causal effects.",
            "Small historical samples and regime changes can make probabilities unstable.",
            "Logistic probabilities are not post-hoc calibrated; calibration metrics describe only historical walk-forward predictions.",
        ]
        if features.dropped_date_count:
            limitations.append(f"{features.dropped_date_count} non-common stock or benchmark dates were excluded.")
        importance = tuple(model.feature_contributions(latest_features))
        return ForecastResponse(
            status=ForecastStatus.AVAILABLE,
            ticker=ticker,
            benchmark=self.label,
            event=f"{ticker} price return exceeds {self.label} price return over the next {HORIZON} common trading sessions",
            as_of=as_of,
            generated_at=datetime.now(timezone.utc),
            model_id=model_id,
            methodology=(
                "Primary trained MVP model: standardized logistic regression fitted on chronological historical examples; "
                "the target compares same-basis 20-session price returns. Scaling is fitted on training rows only."
                if model_id == "logistic_regression"
                else "Historical empirical baseline: training-set frequency of 20-session benchmark outperformance."
            ),
            probability=probability,
            quantitative_model_probability=probability,
            source_ids=(stock.source_id, benchmark.source_id),
            source_provenance=(
                ForecastSourceProvenance(
                    source_id=history.source_id,
                    provider_id=history.provider_id,
                    source_url=history.source_url,
                    content_sha256=history.content_sha256,
                    training_permitted=history.training_permitted is True,
                    third_party_processing_permitted=history.third_party_processing_permitted is True,
                )
                for history in (stock, benchmark)
            ),
            price_basis=features.price_basis,
            data_freshness=self._freshness(stock, benchmark),
            data_mode=self.mode,
            validation_status=validation,
            important_features=importance,
            uncertainty=(
                f"Purged walk-forward evaluation covered {eval_result.sample_count} observations in {eval_result.fold_count} folds."
                if eval_result
                else "No adequate purged walk-forward evaluation is available for this dataset."
            ),
            limitations=tuple(limitations),
        )

    async def availability(self, ticker: str) -> ForecastAvailabilityResponse:
        try:
            stock, benchmark = await self.histories(ticker.upper())
            permitted = self._data_rights_allowed(stock, benchmark) and not self._validate_histories(stock, benchmark, simulation=self.simulation)
            has_training_history = False
            if permitted:
                frame = build_features(stock, benchmark).frame
                usable = frame.loc[:, [*FEATURE_NAMES, "target"]].dropna()
                has_training_history = len(usable) >= MIN_TRAINING_SAMPLES and usable.target.nunique() > 1
            detail = (
                "Licensed historical data is present and satisfies minimum sample requirements."
                if has_training_history
                else "Data is missing, rights are not affirmatively permitted, or the aligned history is insufficient."
            )
        except (ProviderNoData, ProviderError, ValueError):
            permitted = False
            has_training_history = False
            detail = "No eligible licensed stock and NIFTY 50 histories are currently loaded."
        return ForecastAvailabilityResponse(
            models=tuple(
                ForecastModelAvailability(
                    model_id=model_id,
                    available=has_training_history and model_id in MODEL_IDS,
                    training_permitted=permitted,
                    detail=detail if model_id != "lstm_gru_experimental" else "Neural networks are not implemented in Phase 3.",
                )
                for model_id in (*MODEL_IDS, "lstm_gru_experimental")
            ),
            required_event=f"Stock 20-session price return exceeds {self.label} 20-session price return",
            current_training_data_available=has_training_history,
        )

    async def evaluation(self, ticker: str) -> ForecastEvaluationResponse:
        ticker = ticker.upper()
        results = []
        try:
            stock, benchmark = await self.histories(ticker)
            invalid = self._validate_histories(stock, benchmark, simulation=self.simulation)
            permitted = self._data_rights_allowed(stock, benchmark)
            if invalid or not permitted:
                raise ValueError(invalid or "training rights are not affirmatively permitted")
            features, key = self._features(ticker, stock, benchmark)
            evaluations = self._evaluation(key, features, stock, benchmark)
            for model_id in MODEL_IDS:
                score = evaluations.get(model_id)
                results.append(ModelEvaluationResult(
                    model_id=model_id,
                    status=ForecastValidationStatus.WALK_FORWARD if score else ForecastValidationStatus.INSUFFICIENT_HISTORY,
                    metrics=ForecastMetrics(
                        brier_score=score.brier_score,
                        log_loss=score.log_loss,
                        directional_accuracy=score.directional_accuracy,
                        calibration_error=score.calibration_error,
                        sample_count=score.sample_count,
                        fold_count=score.fold_count,
                    ) if score else None,
                    detail=(
                        "Metrics are from purged chronological walk-forward predictions; model selection is separate."
                        if score else "No eligible evaluation predictions; no metrics are claimed."
                    ),
                ))
        except (ProviderNoData, ProviderError, ValueError) as exc:
            results = [ModelEvaluationResult(
                model_id=model_id,
                status=ForecastValidationStatus.INSUFFICIENT_HISTORY,
                metrics=None,
                detail=str(exc),
            ) for model_id in MODEL_IDS]
        return ForecastEvaluationResponse(
            ticker=ticker,
            benchmark=self.label,
            evaluation_method="Expanding chronological walk-forward with 20-session embargo/purge and 20-session test blocks; preprocessing is fitted inside each training fold.",
            results=tuple(results),
        )
