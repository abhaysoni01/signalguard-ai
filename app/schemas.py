"""Shared API, market-data, and evidence contracts."""

from __future__ import annotations

import hashlib
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataMode(StrEnum):
    REALTIME = "realtime"
    DELAYED = "delayed"
    HISTORICAL = "historical"
    SYNTHETIC = "synthetic"
    UNAVAILABLE = "unavailable"
    NOT_APPLICABLE = "not_applicable"


class FreshnessState(StrEnum):
    FRESH = "fresh"
    STALE = "stale"
    UNKNOWN = "unknown"
    UNAVAILABLE = "unavailable"


class SourceType(StrEnum):
    PRICE_HISTORY = "price_history"
    FILING = "filing"
    FINANCIAL_REPORT = "financial_report"
    EXCHANGE_ANNOUNCEMENT = "exchange_announcement"
    MACRO_PUBLICATION = "macro_publication"
    NEWS = "news"
    SENTIMENT = "sentiment"
    MACRO_EVENT = "macro_event"
    OTHER = "other"


class VerificationStatus(StrEnum):
    PENDING = "pending"
    VERIFIED = "verified"
    QUARANTINED = "quarantined"
    REJECTED = "rejected"


class InstrumentType(StrEnum):
    EQUITY = "equity"
    INDEX = "index"


def _require_aware(value: datetime | None) -> datetime | None:
    if value is not None and (value.tzinfo is None or value.utcoffset() is None):
        raise ValueError("timestamp must include a timezone")
    return value


Ticker = Annotated[str, Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9&._-]+$")]


class PriceHistoryRequest(StrictModel):
    ticker: Ticker
    start_date: date
    end_date: date
    instrument_type: InstrumentType = InstrumentType.EQUITY
    index_name: str | None = Field(default=None, min_length=1, max_length=80)

    @field_validator("ticker")
    @classmethod
    def uppercase_ticker(cls, value: str) -> str:
        return value.upper()

    @model_validator(mode="after")
    def dates_are_ordered(self) -> "PriceHistoryRequest":
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        if self.instrument_type == InstrumentType.INDEX and not self.index_name:
            raise ValueError("index_name is required for index history")
        if self.instrument_type == InstrumentType.EQUITY and self.index_name is not None:
            raise ValueError("index_name is only valid for index history")
        return self


class PriceBar(StrictModel):
    timestamp: datetime
    open: float = Field(gt=0, allow_inf_nan=False)
    high: float = Field(gt=0, allow_inf_nan=False)
    low: float = Field(gt=0, allow_inf_nan=False)
    close: float = Field(gt=0, allow_inf_nan=False)
    adjusted_close: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    volume: int | None = Field(default=None, ge=0)

    @field_validator("timestamp")
    @classmethod
    def timestamp_has_timezone(cls, value: datetime) -> datetime:
        _require_aware(value)
        return value

    @model_validator(mode="after")
    def ohlc_is_consistent(self) -> "PriceBar":
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("high must be at least as large as open, close, and low")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("low must be no greater than open, close, and high")
        return self


class ProviderStatus(StrictModel):
    provider_id: str = Field(min_length=1, max_length=64)
    configured: bool
    available: bool = False
    connected: bool | None = None
    data_mode: DataMode = DataMode.UNAVAILABLE
    freshness: FreshnessState = FreshnessState.UNAVAILABLE
    latest_data_at: datetime | None = None
    display_permitted: bool | None = None
    training_permitted: bool | None = None
    retention_permitted: bool | None = None
    third_party_processing_permitted: bool | None = None
    detail: str = Field(default="", max_length=240)

    @field_validator("latest_data_at")
    @classmethod
    def latest_timestamp_has_timezone(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value)


class PriceHistory(StrictModel):
    ticker: Ticker
    benchmark: str | None = None
    instrument_type: InstrumentType = InstrumentType.EQUITY
    provider_id: str
    source_id: str
    source_url: HttpUrl | None = None
    content_sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    retrieved_at: datetime
    data_mode: DataMode
    freshness: FreshnessState
    adjustment_note: str | None = Field(default=None, max_length=300)
    verification_status: VerificationStatus = VerificationStatus.PENDING
    display_permitted: bool | None = None
    training_permitted: bool | None = None
    retention_permitted: bool | None = None
    third_party_processing_permitted: bool | None = None
    bars: tuple[PriceBar, ...]

    @field_validator("ticker")
    @classmethod
    def uppercase_ticker(cls, value: str) -> str:
        return value.upper()

    @field_validator("retrieved_at")
    @classmethod
    def retrieval_timestamp_has_timezone(cls, value: datetime) -> datetime:
        _require_aware(value)
        return value

    @model_validator(mode="after")
    def bars_are_ordered_and_unique(self) -> "PriceHistory":
        timestamps = [bar.timestamp for bar in self.bars]
        if timestamps != sorted(timestamps) or len(timestamps) != len(set(timestamps)):
            raise ValueError("bars must have unique timestamps in ascending order")
        if self.data_mode == DataMode.SYNTHETIC and self.freshness == FreshnessState.FRESH:
            raise ValueError("synthetic data cannot be labeled fresh market data")
        return self


class DataStatusResponse(StrictModel):
    provider: ProviderStatus
    cache_ttl_seconds: int = Field(ge=0)


class ProviderListResponse(StrictModel):
    providers: tuple[ProviderStatus, ...]


class HealthResponse(StrictModel):
    status: str = "ok"
    app_name: str
    version: str
    environment: str


class ForecastStatus(StrEnum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


class ForecastValidationStatus(StrEnum):
    NOT_EVALUATED = "not_evaluated"
    WALK_FORWARD = "walk_forward"
    INSUFFICIENT_HISTORY = "insufficient_history"


class FeatureContribution(StrictModel):
    feature: str = Field(min_length=1, max_length=64)
    value: float = Field(allow_inf_nan=False)
    contribution_to_logit: float = Field(allow_inf_nan=False)
    interpretation: str = Field(max_length=240)


class ForecastSourceProvenance(StrictModel):
    source_id: str
    provider_id: str
    source_url: HttpUrl | None = None
    content_sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    training_permitted: bool


class ForecastResponse(StrictModel):
    status: ForecastStatus
    ticker: Ticker
    benchmark: str = Field(min_length=1, max_length=32)
    event: str = Field(min_length=1, max_length=240)
    forecast_horizon_sessions: int = Field(default=20, ge=20, le=20)
    as_of: datetime
    generated_at: datetime
    model_id: str
    methodology: str
    probability: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    quantitative_model_probability: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    llm_confidence: None = None
    source_ids: tuple[str, ...] = ()
    source_provenance: tuple[ForecastSourceProvenance, ...] = ()
    price_basis: str = "unavailable"
    data_freshness: FreshnessState
    data_mode: DataMode
    validation_status: ForecastValidationStatus
    important_features: tuple[FeatureContribution, ...] = ()
    uncertainty: str
    limitations: tuple[str, ...] = ()

    @field_validator("as_of", "generated_at")
    @classmethod
    def timestamps_are_aware(cls, value: datetime) -> datetime:
        _require_aware(value)
        return value

    @model_validator(mode="after")
    def probability_consistency(self) -> "ForecastResponse":
        if self.status == ForecastStatus.UNAVAILABLE and self.probability is not None:
            raise ValueError("unavailable forecasts cannot contain a probability")
        if self.status == ForecastStatus.AVAILABLE and self.probability is None:
            raise ValueError("available forecasts must contain a probability")
        if self.probability != self.quantitative_model_probability:
            raise ValueError("probabilities must be quantitative model values")
        return self


class ForecastModelAvailability(StrictModel):
    model_id: str
    available: bool
    training_permitted: bool
    detail: str


class ForecastAvailabilityResponse(StrictModel):
    models: tuple[ForecastModelAvailability, ...]
    required_event: str
    forecast_horizon_sessions: int = 20
    current_training_data_available: bool


class ForecastMetrics(StrictModel):
    brier_score: float = Field(ge=0, le=1, allow_inf_nan=False)
    log_loss: float = Field(ge=0, allow_inf_nan=False)
    directional_accuracy: float = Field(ge=0, le=1, allow_inf_nan=False)
    calibration_error: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    sample_count: int = Field(ge=1)
    fold_count: int = Field(ge=1)


class ModelEvaluationResult(StrictModel):
    model_id: str
    status: ForecastValidationStatus
    metrics: ForecastMetrics | None = None
    detail: str


class ForecastEvaluationResponse(StrictModel):
    ticker: Ticker
    benchmark: str
    horizon_sessions: int = 20
    evaluation_method: str
    model_selection_separate_from_evaluation: bool = True
    results: tuple[ModelEvaluationResult, ...]


class ForecastMethodologyResponse(StrictModel):
    event: str
    horizon_sessions: int
    feature_definitions: dict[str, str]
    validation: str
    data_rights_policy: str
    limitations: tuple[str, ...]


class EvidencePassage(StrictModel):
    passage_id: str = Field(min_length=1, max_length=128)
    source_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=12000)
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, ge=0)
    record_ref: str | None = Field(default=None, max_length=256)
    content_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")

    @model_validator(mode="after")
    def offsets_match(self) -> "EvidencePassage":
        if (self.start_offset is None) != (self.end_offset is None):
            raise ValueError("start_offset and end_offset must be supplied together")
        if self.start_offset is not None and self.end_offset < self.start_offset:
            raise ValueError("end_offset must be at least start_offset")
        if self.start_offset is None and self.record_ref is None:
            raise ValueError("a passage needs offsets or a numerical record reference")
        expected_hash = hashlib.sha256(self.text.encode("utf-8")).hexdigest()
        if self.content_sha256.lower() != expected_hash:
            raise ValueError("content_sha256 must match the exact passage text")
        return self


class DataRightsAttestation(StrictModel):
    """Operator-supplied rights record; it is not a legal verification."""

    license_reference: str = Field(min_length=3, max_length=512)
    display_permitted: bool
    retention_permitted: bool
    training_permitted: bool
    third_party_processing_permitted: bool
    operator_attested: bool

    @field_validator("license_reference")
    @classmethod
    def license_reference_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("license_reference cannot be blank")
        return value


class EvidenceIngestRequest(StrictModel):
    title: str = Field(min_length=1, max_length=240)
    ticker: Ticker | None = None
    source_url: HttpUrl
    source_type: SourceType
    published_at: datetime | None = None
    text: str = Field(min_length=1, max_length=120000)
    rights: DataRightsAttestation

    @field_validator("ticker")
    @classmethod
    def uppercase_ticker(cls, value: str | None) -> str | None:
        return value.upper() if value else value

    @field_validator("published_at")
    @classmethod
    def published_timestamp_has_timezone(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value)

    @field_validator("text")
    @classmethod
    def text_is_not_blank(cls, value: str) -> str:
        value = value.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not value:
            raise ValueError("text cannot be blank")
        return value


class CsvIngestRequest(StrictModel):
    ticker: Ticker
    instrument_type: InstrumentType = InstrumentType.EQUITY
    source_url: HttpUrl
    provider_name: str = Field(min_length=1, max_length=120)
    rights: DataRightsAttestation
    csv_text: str = Field(min_length=1, max_length=1800000)

    @field_validator("ticker")
    @classmethod
    def uppercase_ticker(cls, value: str) -> str:
        return value.upper()


class CsvIngestResponse(StrictModel):
    dataset_id: str
    ticker: Ticker
    instrument_type: InstrumentType
    row_count: int = Field(ge=1)
    source_id: str
    data_mode: DataMode = DataMode.HISTORICAL
    rights: DataRightsAttestation


class EvidenceIngestResponse(StrictModel):
    source: "SourceRecord"
    passages: tuple[EvidencePassage, ...]


class EvidenceSearchHit(StrictModel):
    source: "SourceRecord"
    passage: EvidencePassage
    score: float


class EvidenceSearchResponse(StrictModel):
    query: str
    ticker: Ticker | None = None
    hits: tuple[EvidenceSearchHit, ...]


class SourceDetailResponse(StrictModel):
    source: "SourceRecord"
    passages: tuple[EvidencePassage, ...]


class SourceRecord(StrictModel):
    source_id: str = Field(min_length=1, max_length=128)
    ticker: Ticker | None = None
    source_url: HttpUrl
    source_type: SourceType
    published_at: datetime | None = None
    retrieved_at: datetime
    verification_status: VerificationStatus = VerificationStatus.PENDING
    freshness: FreshnessState = FreshnessState.UNKNOWN
    data_mode: DataMode
    provider_id: str = Field(min_length=1, max_length=64)
    title: str | None = Field(default=None, max_length=240)
    content_sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    license_reference: str | None = Field(default=None, max_length=512)
    display_permitted: bool | None = None
    training_permitted: bool | None = None
    retention_permitted: bool | None = None
    third_party_processing_permitted: bool | None = None
    content_is_untrusted: bool = True

    @field_validator("ticker")
    @classmethod
    def uppercase_ticker(cls, value: str | None) -> str | None:
        return value.upper() if value else value

    @field_validator("published_at", "retrieved_at")
    @classmethod
    def timestamps_have_timezone(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value)


class EvidenceBundle(StrictModel):
    sources: tuple[SourceRecord, ...] = Field(max_length=100)
    passages: tuple[EvidencePassage, ...] = Field(max_length=500)

    @model_validator(mode="after")
    def every_passage_has_a_source(self) -> "EvidenceBundle":
        source_ids = {source.source_id for source in self.sources}
        missing = {passage.source_id for passage in self.passages} - source_ids
        if missing:
            raise ValueError(f"passages reference unknown source IDs: {sorted(missing)}")
        return self

