from datetime import date
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from app.data.csv_provider import CsvMarketDataProvider
from app.data.providers import ProviderNoData, ProviderPolicyRestricted
from app.schemas import (
    CsvIngestRequest,
    DataRightsAttestation,
    InstrumentType,
    PriceHistoryRequest,
)


CSV_TEXT = """Date,Open,High,Low,Close,Adj Close,Volume
2025-01-03,12,14,11,13,13,1200
2025-01-02,10,12,9,11,11,1000
"""


def rights(**changes: bool) -> DataRightsAttestation:
    values = {
        "license_reference": "https://data.example.org/license",
        "display_permitted": True,
        "retention_permitted": True,
        "training_permitted": False,
        "third_party_processing_permitted": False,
        "operator_attested": True,
    }
    values.update(changes)
    return DataRightsAttestation(**values)


def csv_request(text: str = CSV_TEXT, **kwargs: object) -> CsvIngestRequest:
    values = {
        "ticker": "test",
        "source_url": "https://data.example.org/history.csv",
        "provider_name": "Licensed sample",
        "rights": rights(),
        "csv_text": text,
    }
    values.update(kwargs)
    return CsvIngestRequest(**values)


def test_csv_ingestion_sorts_valid_history_and_preserves_rights() -> None:
    provider = CsvMarketDataProvider()
    history, source = provider.ingest(csv_request())
    assert history.ticker == "TEST"
    assert history.instrument_type == InstrumentType.EQUITY
    assert [bar.timestamp.astimezone(ZoneInfo("Asia/Kolkata")).date() for bar in history.bars] == [
        date(2025, 1, 2), date(2025, 1, 3)
    ]
    assert history.bars[0].adjusted_close == 11
    assert history.training_permitted is False
    assert history.content_sha256 == source.content_sha256
    assert source.verification_status.value == "pending"
    assert source.content_is_untrusted is True


@pytest.mark.parametrize(
    ("csv_text", "message"),
    [
        (CSV_TEXT.replace("2025-01-03", "2999-01-03"), "future"),
        (CSV_TEXT.replace("13,13,1200", "13,,1200"), "every session"),
        ("open,high,low,close,volume\n1,2,1,2,3\n", "missing required columns"),
        (
            "date,open,high,low,close,volume\n2025-01-01,1,2,1,2,3\n2025-01-01,1,2,1,2,3\n",
            "duplicate trading date",
        ),
        (
            "date,open,high,low,close,volume\n2025-01-01,1,,1,2,3\n",
            "missing high",
        ),
        (
            "date,open,high,low,close,volume\n2025-01-01T15:30:00,1,2,1,2,3\n",
            "timestamp must include a timezone",
        ),
        (
            "date,open,high,low,close,volume\n2025-01-01,1,1,1,2,3\n",
            "invalid OHLCV",
        ),
        (
            "date,open,high,low,close,volume\n2025-01-01,NaN,2,1,2,3\n",
            "out-of-range open",
        ),
    ],
)
def test_csv_rejects_invalid_historical_rows(csv_text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CsvMarketDataProvider().ingest(csv_request(csv_text))


def test_csv_rejects_duplicate_headers() -> None:
    text = "date,open,Open,low,close,volume\n2025-01-01,1,1,1,1,5\n"
    with pytest.raises(ValueError, match="duplicate column"):
        CsvMarketDataProvider().ingest(csv_request(text))


def test_csv_requires_attested_display_and_retention_rights() -> None:
    provider = CsvMarketDataProvider()
    with pytest.raises(ProviderPolicyRestricted):
        provider.ingest(csv_request(rights=rights(display_permitted=False)))
    with pytest.raises(ValueError, match="operator_attested"):
        provider.ingest(csv_request(rights=rights(operator_attested=False)))


@pytest.mark.asyncio
async def test_csv_provider_returns_explicit_no_data_for_unknown_ticker() -> None:
    provider = CsvMarketDataProvider()
    request = PriceHistoryRequest(
        ticker="MISSING", start_date=date(2025, 1, 1), end_date=date(2025, 1, 5)
    )
    with pytest.raises(ProviderNoData):
        await provider.fetch_history(request)


def test_csv_schema_forbids_claiming_synthetic_as_provider_mode() -> None:
    with pytest.raises(ValidationError):
        CsvIngestRequest.model_validate(
            {
                "ticker": "TEST",
                "source_url": "https://data.example.org/history.csv",
                "provider_name": "sample",
                "rights": rights().model_dump(),
                "csv_text": CSV_TEXT,
                "data_mode": "synthetic",
            }
        )
