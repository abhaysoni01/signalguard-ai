from datetime import date, datetime, time, timedelta, timezone

import httpx
import numpy as np
import pandas as pd
import pytest

from app.config import Settings
from app.data.csv_provider import CsvMarketDataProvider
from app.data.providers import ProviderError
from app.forecasting.features import FEATURE_NAMES, HORIZON, build_features
from app.forecasting.models import (
    HistoricalEmpiricalBaseline,
    LogisticForecastModel,
    TrainingRightsError,
    TrainingSet,
)
from app.forecasting.service import ForecastService
from app.forecasting.validation import purged_training_indices, walk_forward_evaluate
from app.main import create_app
from app.schemas import (
    CsvIngestRequest,
    DataMode,
    ForecastResponse,
    ForecastStatus,
    InstrumentType,
    PriceBar,
    PriceHistory,
    FreshnessState,
    VerificationStatus,
)


def make_history(name: str, close: np.ndarray, *, adjusted: bool = False, dates=None, training=True) -> PriceHistory:
    days = dates if dates is not None else pd.bdate_range("2024-01-01", periods=len(close)).date.tolist()
    bars = []
    previous = float(close[0])
    for idx, (day, price) in enumerate(zip(days, close)):
        value = float(price)
        bars.append(PriceBar(
            timestamp=datetime.combine(day, time(15, 30), timezone.utc),
            open=previous,
            high=max(previous, value) * 1.01,
            low=min(previous, value) * 0.99,
            close=value,
            adjusted_close=value * 0.95 if adjusted else None,
            volume=1000 + idx,
        ))
        previous = value
    return PriceHistory(
        ticker=name,
        instrument_type=InstrumentType.INDEX if name == "NIFTY50" else InstrumentType.EQUITY,
        provider_id="licensed-csv",
        source_id=f"fixture:{name}",
        source_url="https://example.org/licensed.csv",
        content_sha256=("a" if name == "NIFTY50" else "b") * 64,
        retrieved_at=datetime.now(timezone.utc),
        data_mode=DataMode.HISTORICAL,
        freshness=FreshnessState.UNKNOWN,
        verification_status=VerificationStatus.PENDING,
        display_permitted=True,
        training_permitted=training,
        retention_permitted=True,
        bars=tuple(bars),
    )


def generated_histories(rows=260):
    rng = np.random.default_rng(9382)
    dates = pd.bdate_range("2024-01-01", periods=rows).date.tolist()
    bench_returns = rng.normal(0.0004, 0.009, rows)
    stock_returns = 0.0002 + 0.45 * bench_returns + rng.normal(0.0001, 0.014, rows)
    stock = 100 * np.cumprod(1 + stock_returns)
    benchmark = 1000 * np.cumprod(1 + bench_returns)
    return make_history("SAMPLE", stock, dates=dates), make_history("NIFTY50", benchmark, dates=dates)


def test_feature_calculations_are_finite_and_include_all_required_signals() -> None:
    x = np.arange(100, dtype=float)
    stock = make_history("SAMPLE", 100 + x)
    benchmark = make_history("NIFTY50", 200 + x * 1.5)
    result = build_features(stock, benchmark)
    row = result.frame.dropna(subset=FEATURE_NAMES).iloc[-1]
    assert result.price_basis == "close"
    assert set(FEATURE_NAMES).issubset(result.frame.columns)
    assert np.isfinite(row[list(FEATURE_NAMES)].to_numpy(dtype=float)).all()
    assert row["momentum_5d"] > 0
    assert row["momentum_20d"] > 0
    assert row["rsi_14"] == 100


def test_features_use_matching_price_basis_and_common_trading_dates() -> None:
    days_a = pd.bdate_range("2024-01-01", periods=80).date.tolist()
    days_b = days_a[:-1] + [days_a[-1] + timedelta(days=1)]
    stock = make_history("SAMPLE", np.linspace(100, 120, 80), adjusted=True, dates=days_a)
    benchmark = make_history("NIFTY50", np.linspace(1000, 1100, 80), adjusted=False, dates=days_b)
    result = build_features(stock, benchmark)
    assert result.price_basis == "close"
    assert result.dropped_date_count == 2
    assert len(result.frame) == 79


def test_multiple_intraday_bars_for_a_single_daily_observation_are_rejected() -> None:
    stock, benchmark = generated_histories(80)
    duplicated = stock.model_copy(update={"bars": (*stock.bars, stock.bars[-1].model_copy(update={"timestamp": stock.bars[-1].timestamp - timedelta(hours=1)}))})
    with pytest.raises(ValueError, match="multiple bars"):
        build_features(duplicated, benchmark)


def test_insufficient_history_produces_nan_features_not_infinite_values() -> None:
    stock = make_history("SAMPLE", np.linspace(100, 104, 10))
    benchmark = make_history("NIFTY50", np.linspace(500, 510, 10))
    result = build_features(stock, benchmark)
    assert result.frame["beta_60d"].isna().all()
    assert result.frame["ma_ratio_50d"].isna().all()
    assert not np.isinf(result.frame.select_dtypes("number").to_numpy()).any()


def test_model_fit_is_blocked_before_any_estimator_when_training_rights_are_denied() -> None:
    frame = pd.DataFrame({"signal": [0.1, -0.1], "target": [0, 1]})
    training = TrainingSet(frame[["signal"]], frame["target"], False, ("source",), DataMode.HISTORICAL)
    baseline = HistoricalEmpiricalBaseline()
    logistic = LogisticForecastModel()
    with pytest.raises(TrainingRightsError):
        baseline.fit(training)
    with pytest.raises(TrainingRightsError):
        logistic.fit(training)
    assert baseline.probability is None
    assert logistic.pipeline is None


def test_synthetic_data_cannot_be_fitted_as_a_public_forecast() -> None:
    frame = pd.DataFrame({"signal": [-1.0, 1.0], "target": [0, 1]})
    training = TrainingSet(frame[["signal"]], frame["target"], True, ("synthetic-test",), DataMode.SYNTHETIC)
    with pytest.raises(TrainingRightsError):
        HistoricalEmpiricalBaseline().fit(training)
    with pytest.raises(TrainingRightsError):
        LogisticForecastModel().fit(training)


def test_logistic_scaling_fits_on_training_rows_and_is_reproducible() -> None:
    x = pd.DataFrame({"signal": np.linspace(-2, 2, 100), "noise": np.cos(np.arange(100))})
    y = pd.Series((x.signal > 0).astype(int))
    training = TrainingSet(x.iloc[:70], y.iloc[:70], True, ("licensed",), DataMode.HISTORICAL)
    first = LogisticForecastModel(random_state=7).fit(training)
    second = LogisticForecastModel(random_state=7).fit(training)
    assert first.pipeline.named_steps["scale"].mean_[0] == pytest.approx(x.signal.iloc[:70].mean())
    assert first.pipeline.named_steps["scale"].mean_[0] != pytest.approx(x.signal.mean())
    assert first.predict_probability(x.iloc[70:]).tolist() == pytest.approx(second.predict_probability(x.iloc[70:]).tolist())


def test_walk_forward_evaluation_purges_overlapping_horizons_and_reports_real_metrics() -> None:
    stock, benchmark = generated_histories(300)
    features = build_features(stock, benchmark)
    results = walk_forward_evaluate(
        features.frame, training_permitted=True,
        source_ids=(stock.source_id, benchmark.source_id),
        data_mode=DataMode.HISTORICAL,
    )
    for result in results.values():
        assert result is not None
        assert result.sample_count > 0 and result.fold_count > 0
        assert 0 <= result.brier_score <= 1
        assert result.log_loss >= 0
        assert 0 <= result.directional_accuracy <= 1
        assert result.calibration_error is None or 0 <= result.calibration_error <= 1


def test_walk_forward_purge_excludes_labels_touching_test_start() -> None:
    positions = np.arange(120)
    test_start = 100
    train = purged_training_indices(positions, test_start, HORIZON)
    assert len(train)
    assert np.all(positions[train] + HORIZON < test_start)


def test_evaluation_is_unavailable_without_training_permission() -> None:
    stock, benchmark = generated_histories()
    result = walk_forward_evaluate(
        build_features(stock, benchmark).frame,
        training_permitted=False,
        source_ids=(stock.source_id, benchmark.source_id),
        data_mode=DataMode.HISTORICAL,
    )
    assert all(value is None for value in result.values())


def test_forecast_schema_rejects_invalid_probability_and_naive_timestamps() -> None:
    with pytest.raises(ValueError):
        ForecastResponse(
            status=ForecastStatus.AVAILABLE, ticker="SAMPLE", benchmark="NIFTY 50", event="event",
            as_of=datetime(2025, 1, 1, tzinfo=timezone.utc), generated_at=datetime.now(timezone.utc), model_id="logit",
            methodology="test", probability=1.2, quantitative_model_probability=1.2,
            data_freshness=FreshnessState.UNKNOWN, data_mode=DataMode.HISTORICAL,
            validation_status="not_evaluated", uncertainty="test",
        )
    with pytest.raises(ValueError):
        ForecastResponse(
            status=ForecastStatus.UNAVAILABLE, ticker="SAMPLE", benchmark="NIFTY 50", event="event",
            as_of=datetime(2025, 1, 1), generated_at=datetime.now(timezone.utc), model_id="logit",
            methodology="test", probability=None, quantitative_model_probability=None,
            data_freshness=FreshnessState.UNKNOWN, data_mode=DataMode.UNAVAILABLE,
            validation_status="not_evaluated", uncertainty="test",
        )


def test_forecast_service_returns_unavailable_until_eligible_history_is_ingested() -> None:
    service = ForecastService(CsvMarketDataProvider())
    async def check():
        forecast = await service.forecast("SAMPLE")
        assert forecast.status == ForecastStatus.UNAVAILABLE
        assert forecast.probability is None
        assert forecast.data_mode == DataMode.UNAVAILABLE
    import asyncio
    asyncio.run(check())


def test_future_dated_bars_after_source_retrieval_are_rejected() -> None:
    stock, benchmark = generated_histories(80)
    retrieval = datetime(2024, 1, 2, tzinfo=timezone.utc)
    stock = stock.model_copy(update={"retrieved_at": retrieval})
    benchmark = benchmark.model_copy(update={"retrieved_at": retrieval})
    assert "after its retrieval timestamp" in ForecastService._validate_histories(stock, benchmark)


def test_provider_failure_yields_unavailable_not_a_fabricated_probability() -> None:
    import asyncio

    class BrokenCsvProvider(CsvMarketDataProvider):
        async def fetch_history(self, request):
            raise ProviderError("simulated provider failure")

    async def check():
        response = await ForecastService(BrokenCsvProvider()).forecast("SAMPLE")
        assert response.status == ForecastStatus.UNAVAILABLE
        assert response.probability is None
        assert "simulated provider failure" in response.uncertainty

    asyncio.run(check())


def test_model_training_and_evaluation_are_cached_per_source_fingerprint() -> None:
    import asyncio
    from datetime import datetime as dt
    from app.schemas import DataRightsAttestation, CsvIngestRequest

    provider = CsvMarketDataProvider()
    histories = generated_histories(260)
    rights = DataRightsAttestation(
        license_reference="test fixture only", display_permitted=True, retention_permitted=True,
        training_permitted=True, third_party_processing_permitted=False, operator_attested=True,
    )
    for history, instrument in ((histories[0], InstrumentType.EQUITY), (histories[1], InstrumentType.INDEX)):
        rows = ["date,open,high,low,close,volume"]
        previous = history.bars[0].close
        for bar in history.bars:
            day = bar.timestamp.date().isoformat()
            rows.append(f"{day},{previous},{bar.high},{bar.low},{bar.close},{bar.volume}")
            previous = bar.close
        provider.ingest(CsvIngestRequest(
            ticker=history.ticker, instrument_type=instrument,
            source_url="https://example.org/fixture.csv", provider_name="test fixture",
            rights=rights, csv_text="\n".join(rows),
        ))
    service = ForecastService(provider)
    async def check():
        first = await service.forecast("SAMPLE")
        second = await service.forecast("SAMPLE")
        assert first.status == ForecastStatus.AVAILABLE
        assert 0 <= first.probability <= 1
        assert first.probability == second.probability
        assert first.quantitative_model_probability == first.probability
        assert first.llm_confidence is None
        assert first.forecast_horizon_sessions == HORIZON
        assert len(first.source_provenance) == 2
        assert first.price_basis in {"close", "adjusted_close"}
        assert len(service._models) == 1
        availability = await service.availability("SAMPLE")
        assert next(model for model in availability.models if model.model_id == "lstm_gru_experimental").available is False
        results = await service.evaluation("SAMPLE")
        assert len(results.results) == 2
        assert all(item.metrics is not None for item in results.results)
    asyncio.run(check())


@pytest.mark.asyncio
async def test_forecasting_api_routes_are_explicit_without_loaded_data() -> None:
    app = create_app(settings=Settings())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        forecast = await client.get("/api/v1/forecasts/forecast", params={"ticker": "SAMPLE"})
        availability = await client.get("/api/v1/forecasts/models", params={"ticker": "SAMPLE"})
        evaluation = await client.get("/api/v1/forecasts/evaluation", params={"ticker": "SAMPLE"})
        methodology = await client.get("/api/v1/forecasts/methodology")
    assert forecast.status_code == 200
    assert forecast.json()["status"] == "unavailable"
    assert forecast.json()["probability"] is None
    assert availability.json()["current_training_data_available"] is False
    assert all(item["metrics"] is None for item in evaluation.json()["results"])
    assert methodology.json()["horizon_sessions"] == 20
