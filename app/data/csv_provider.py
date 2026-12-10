"""Validated, rights-gated in-memory historical CSV provider."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from datetime import date, datetime, time, timezone
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from app.data.providers import MarketDataProvider, ProviderNoData, ProviderPolicyRestricted
from app.schemas import (
    CsvIngestRequest,
    DataMode,
    FreshnessState,
    InstrumentType,
    PriceBar,
    PriceHistory,
    PriceHistoryRequest,
    ProviderStatus,
    SourceRecord,
    SourceType,
    VerificationStatus,
)


MAX_CSV_ROWS = 100_000
MARKET_TZ = ZoneInfo("Asia/Kolkata")
DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class CsvMarketDataProvider(MarketDataProvider):
    """Keeps explicitly licensed CSV datasets in process memory, never on disk."""

    provider_id = "csv"

    def __init__(self) -> None:
        self._datasets: dict[tuple[str, InstrumentType], PriceHistory] = {}
        self._sources: dict[str, SourceRecord] = {}

    async def status(self) -> ProviderStatus:
        permitted = bool(self._datasets)
        return ProviderStatus(
            provider_id=self.provider_id,
            configured=True,
            available=permitted,
            connected=True,
            data_mode=DataMode.HISTORICAL,
            freshness=FreshnessState.UNKNOWN,
            display_permitted=permitted,
            training_permitted=all(
                item.training_permitted is True for item in self._datasets.values()
            ) if self._datasets else False,
            retention_permitted=permitted,
            detail=(
                f"{len(self._datasets)} in-memory licensed dataset(s). Rights are operator-attested."
                if self._datasets
                else "No CSV dataset has been ingested."
            ),
        )

    def ingest(self, request: CsvIngestRequest) -> tuple[PriceHistory, SourceRecord]:
        rights = request.rights
        if not rights.operator_attested:
            raise ValueError("operator_attested must be true")
        if not rights.display_permitted or not rights.retention_permitted:
            raise ProviderPolicyRestricted(
                "CSV retrieval requires an explicit license permitting display and in-memory retention"
            )
        key = (request.ticker, request.instrument_type)
        if key in self._datasets:
            raise ValueError("a CSV dataset for this ticker and instrument type already exists")

        if len(self._datasets) >= 12:
            raise ValueError("Workspace history capacity reached")
        bars = self._parse_csv(request.csv_text)
        if len(bars) + sum(len(h.bars) for h in self._datasets.values()) > 25000:
            raise ValueError("Workspace history exceeds 25,000 sessions")
        dataset_uuid = uuid4().hex
        source_id = f"csv:{dataset_uuid}"
        digest = hashlib.sha256(request.csv_text.encode("utf-8")).hexdigest()
        retrieved_at = datetime.now(timezone.utc)
        provider_name = request.provider_name.strip()
        history = PriceHistory(
            ticker=request.ticker,
            instrument_type=request.instrument_type,
            provider_id=self.provider_id,
            source_id=source_id,
            source_url=request.source_url,
            content_sha256=digest,
            retrieved_at=retrieved_at,
            data_mode=DataMode.HISTORICAL,
            freshness=FreshnessState.UNKNOWN,
            adjustment_note="CSV adjustment semantics follow the cited provider; OHLC values are preserved as supplied.",
            verification_status=VerificationStatus.PENDING,
            display_permitted=rights.display_permitted,
            training_permitted=rights.training_permitted,
            retention_permitted=rights.retention_permitted,
            third_party_processing_permitted=rights.third_party_processing_permitted,
            bars=tuple(bars),
        )
        source = SourceRecord(
            source_id=source_id,
            ticker=request.ticker,
            source_url=request.source_url,
            source_type=SourceType.PRICE_HISTORY,
            retrieved_at=retrieved_at,
            verification_status=VerificationStatus.PENDING,
            freshness=FreshnessState.UNKNOWN,
            data_mode=DataMode.HISTORICAL,
            provider_id=f"csv:{provider_name[:55]}",
            title=f"Historical CSV from {provider_name}",
            content_sha256=digest,
            license_reference=rights.license_reference,
            display_permitted=rights.display_permitted,
            training_permitted=rights.training_permitted,
            retention_permitted=rights.retention_permitted,
            third_party_processing_permitted=rights.third_party_processing_permitted,
        )
        self._datasets[key] = history
        self._sources[source_id] = source
        return history, source

    async def fetch_history(self, request: PriceHistoryRequest) -> PriceHistory:
        key = (request.ticker, request.instrument_type)
        dataset = self._datasets.get(key)
        if dataset is None:
            raise ProviderNoData(f"No CSV history is available for {request.ticker}")
        bars = tuple(
            bar for bar in dataset.bars
            if request.start_date <= bar.timestamp.astimezone(MARKET_TZ).date() <= request.end_date
        )
        if not bars:
            raise ProviderNoData("The CSV dataset has no records in the requested date range")
        return dataset.model_copy(update={"bars": bars})

    def get_source(self, source_id: str) -> SourceRecord | None:
        return self._sources.get(source_id)

    def get_dataset(self, ticker: str, instrument_type: InstrumentType = InstrumentType.EQUITY) -> PriceHistory | None:
        """Return an already ingested in-memory dataset for downstream calculations."""
        return self._datasets.get((ticker.upper(), instrument_type))

    @staticmethod
    def _parse_csv(text: str) -> list[PriceBar]:
        reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
        if reader.fieldnames is None:
            raise ValueError("CSV must include a header row")

        def normalize_header(value: str) -> str:
            key = re.sub(r"\s+", "_", value.strip().lower())
            if key in {"adj_close", "adjustedclose", "adjusted_close"}:
                return "adjusted_close"
            if key in {"trading_date", "timestamp"}:
                return "date"
            return key

        normalized = [normalize_header(name) for name in reader.fieldnames]
        if len(normalized) != len(set(normalized)):
            raise ValueError("CSV contains duplicate column names")
        required = {"date", "open", "high", "low", "close", "volume"}
        missing = required - set(normalized)
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        if set(normalized) - (required | {"adjusted_close"}):
            raise ValueError("CSV contains unsupported columns")

        parsed: list[tuple[date, PriceBar]] = []
        seen_dates: set[date] = set()
        today = datetime.now(MARKET_TZ).date()
        for row_number, raw_row in enumerate(reader, start=2):
            if raw_row is None or all(value is None or (isinstance(value, str) and not value.strip()) for value in raw_row.values()):
                continue
            if None in raw_row:
                raise ValueError(f"CSV row {row_number} has more cells than the header")
            row = {normalized[index]: raw_row[name] for index, name in enumerate(reader.fieldnames)}
            day, timestamp = CsvMarketDataProvider._parse_timestamp(row.get("date", ""), row_number)
            if day > today:
                raise ValueError(f"CSV row {row_number} is in the future")
            if day in seen_dates:
                raise ValueError(f"CSV contains duplicate trading date {day.isoformat()}")
            seen_dates.add(day)

            def finite_number(name: str, *, allow_zero: bool = False) -> float:
                raw = row.get(name)
                if raw is None or not raw.strip():
                    raise ValueError(f"CSV row {row_number} is missing {name}")
                try:
                    value = float(raw)
                except ValueError as exc:
                    raise ValueError(f"CSV row {row_number} has invalid {name}") from exc
                if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
                    raise ValueError(f"CSV row {row_number} has out-of-range {name}")
                return value

            volume_value = finite_number("volume", allow_zero=True)
            if not volume_value.is_integer():
                raise ValueError(f"CSV row {row_number} volume must be a whole number")
            adjusted_raw = row.get("adjusted_close")
            adjusted = None
            if adjusted_raw is not None and adjusted_raw.strip():
                adjusted = finite_number("adjusted_close")
            try:
                bar = PriceBar(
                    timestamp=timestamp,
                    open=finite_number("open"),
                    high=finite_number("high"),
                    low=finite_number("low"),
                    close=finite_number("close"),
                    adjusted_close=adjusted,
                    volume=int(volume_value),
                )
            except Exception as exc:
                raise ValueError(f"CSV row {row_number} has invalid OHLCV values: {exc}") from exc
            parsed.append((day, bar))
            if len(parsed) > MAX_CSV_ROWS:
                raise ValueError(f"CSV exceeds the {MAX_CSV_ROWS} row limit")

        if not parsed:
            raise ValueError("CSV contains no historical records")
        if any(bar.adjusted_close is not None for _, bar in parsed) and any(bar.adjusted_close is None for _, bar in parsed):
            raise ValueError("adjusted_close must be present for every session or omitted throughout")
        return [bar for _, bar in sorted(parsed, key=lambda item: item[0])]

    @staticmethod
    def _parse_timestamp(raw: str, row_number: int) -> tuple[date, datetime]:
        value = (raw or "").strip()
        if DATE_ONLY.fullmatch(value):
            try:
                day = date.fromisoformat(value)
            except ValueError as exc:
                raise ValueError(f"CSV row {row_number} has an invalid date") from exc
            return day, datetime.combine(day, time(15, 30), tzinfo=MARKET_TZ)
        try:
            timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"CSV row {row_number} has an invalid timestamp") from exc
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError(f"CSV row {row_number} timestamp must include a timezone")
        local = timestamp.astimezone(MARKET_TZ)
        return local.date(), local
