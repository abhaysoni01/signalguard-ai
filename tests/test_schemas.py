from datetime import date, datetime, timezone
import hashlib

import pytest
from pydantic import ValidationError

from app.schemas import (
    DataMode,
    EvidenceBundle,
    EvidencePassage,
    FreshnessState,
    PriceBar,
    PriceHistory,
    PriceHistoryRequest,
    ProviderStatus,
    SourceRecord,
    SourceType,
    VerificationStatus,
)


def test_price_request_normalizes_ticker_and_checks_dates() -> None:
    request = PriceHistoryRequest(
        ticker="reliance", start_date=date(2025, 1, 1), end_date=date(2025, 1, 2)
    )
    assert request.ticker == "RELIANCE"
    with pytest.raises(ValidationError):
        PriceHistoryRequest(
            ticker="RELIANCE", start_date=date(2025, 1, 3), end_date=date(2025, 1, 2)
        )


def test_price_bar_rejects_inconsistent_ohlc_and_naive_time() -> None:
    with pytest.raises(ValidationError):
        PriceBar(timestamp=datetime(2025, 1, 1), open=10, high=9, low=8, close=9)
    with pytest.raises(ValidationError):
        PriceBar(
            timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
            open=10, high=9, low=8, close=9,
        )


def test_synthetic_history_cannot_claim_fresh_market_data() -> None:
    with pytest.raises(ValidationError):
        PriceHistory(
            ticker="SAMPLE", provider_id="test-only", source_id="fixture:1",
            retrieved_at=datetime.now(timezone.utc), data_mode=DataMode.SYNTHETIC,
            freshness=FreshnessState.FRESH, bars=(),
        )


def test_evidence_bundle_requires_source_for_every_passage() -> None:
    source = SourceRecord(
        source_id="source-1", ticker="RELIANCE", source_url="https://example.com/report",
        source_type=SourceType.FILING,
        published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        retrieved_at=datetime(2025, 1, 2, tzinfo=timezone.utc),
        verification_status=VerificationStatus.PENDING, data_mode=DataMode.HISTORICAL,
        provider_id="test-only",
    )
    passage = EvidencePassage(
        passage_id="passage-1", source_id="missing-source",
        text="Synthetic test-only evidence.", start_offset=0, end_offset=30,
        content_sha256=hashlib.sha256(b"Synthetic test-only evidence.").hexdigest(),
    )
    with pytest.raises(ValidationError):
        EvidenceBundle(sources=(source,), passages=(passage,))


def test_evidence_passage_rejects_tampered_hash() -> None:
    with pytest.raises(ValidationError, match="content_sha256"):
        EvidencePassage(
            passage_id="passage-1", source_id="source-1", text="Verifiable excerpt",
            start_offset=0, end_offset=18, content_sha256="0" * 64,
        )


def test_provider_status_rejects_naive_latest_data_timestamp() -> None:
    with pytest.raises(ValidationError):
        ProviderStatus(provider_id="test", configured=True, latest_data_at=datetime(2025, 1, 1))


def test_secret_is_masked_in_settings_representation() -> None:
    from app.config import Settings

    settings = Settings(gemini_api_key="do-not-show")
    assert "do-not-show" not in repr(settings)
    assert "**********" in repr(settings)

