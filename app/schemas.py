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


class FreshnessState(StrEnum):
    FRESH = "fresh"
    STALE = "stale"
    UNKNOWN = "unknown"
    UNAVAILABLE = "unavailable"


class SourceType(StrEnum):
    PRICE_HISTORY = "price_history"
    FILING = "filing"
    EXCHANGE_ANNOUNCEMENT = "exchange_announcement"
    NEWS = "news"
    SENTIMENT = "sentiment"
    MACRO_EVENT = "macro_event"
    OTHER = "other"


class VerificationStatus(StrEnum):
    PENDING = "pending"
    VERIFIED = "verified"
    QUARANTINED = "quarantined"
    REJECTED = "rejected"


def _require_aware(value: datetime | None) -> datetime | None:
    if value is not None and (value.tzinfo is None or value.utcoffset() is None):
        raise ValueError("timestamp must include a timezone")
    return value


Ticker = Annotated[str, Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9&._-]+$")]


class PriceHistoryRequest(StrictModel):
    ticker: Ticker
    start_date: date
    end_date: date

    @field_validator("ticker")
    @classmethod
    def uppercase_ticker(cls, value: str) -> str:
        return value.upper()

    @model_validator(mode="after")
    def dates_are_ordered(self) -> "PriceHistoryRequest":
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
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
    connected: bool | None = None
    data_mode: DataMode = DataMode.UNAVAILABLE
    freshness: FreshnessState = FreshnessState.UNAVAILABLE
    latest_data_at: datetime | None = None
    detail: str = Field(default="", max_length=240)

    @field_validator("latest_data_at")
    @classmethod
    def latest_timestamp_has_timezone(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value)


class PriceHistory(StrictModel):
    ticker: Ticker
    benchmark: str | None = None
    provider_id: str
    source_id: str
    retrieved_at: datetime
    data_mode: DataMode
    freshness: FreshnessState
    retention_permitted: bool | None = None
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


class HealthResponse(StrictModel):
    status: str = "ok"
    app_name: str
    version: str
    environment: str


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
    display_permitted: bool | None = None
    training_permitted: bool | None = None
    retention_permitted: bool | None = None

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

