from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.evidence import EvidenceStore
from app.schemas import DataRightsAttestation, EvidenceIngestRequest, SourceType


def rights(**changes: bool) -> DataRightsAttestation:
    values = {
        "license_reference": "public filing terms, reviewed by uploader",
        "display_permitted": True,
        "retention_permitted": True,
        "training_permitted": False,
        "third_party_processing_permitted": False,
        "operator_attested": True,
    }
    values.update(changes)
    return DataRightsAttestation(**values)


def request(
    text: str = "Quarterly report describes revenue growth and cash flow.",
    *,
    ticker: str | None = "reliance",
    source_url: str = "https://www.nseindia.com/reports/quarterly",
    rights_value: DataRightsAttestation | None = None,
) -> EvidenceIngestRequest:
    return EvidenceIngestRequest(
        title="Quarterly results",
        ticker=ticker,
        source_url=source_url,
        source_type=SourceType.FINANCIAL_REPORT,
        published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        text=text,
        rights=rights_value or rights(),
    )


def test_ingestion_creates_source_and_hash_checked_passages() -> None:
    store = EvidenceStore()
    source, passages = store.ingest(request())
    assert source.ticker == "RELIANCE"
    assert str(source.source_url) == "https://www.nseindia.com/reports/quarterly"
    assert source.verification_status.value == "pending"
    assert source.content_is_untrusted is True
    assert source.training_permitted is False
    assert passages[0].source_id == source.source_id
    assert passages[0].text == "Quarterly report describes revenue growth and cash flow."
    assert store.get_source(source.source_id) == source
    assert store.get_passages(source.source_id) == passages


def test_retrieval_ranks_ticker_filtered_passages_with_provenance() -> None:
    store = EvidenceStore()
    reliance, _ = store.ingest(
        request("Revenue growth improved while operating cash flow remained positive.")
    )
    other, _ = store.ingest(
        request(
            "Revenue growth slowed and cash flow weakened.",
            ticker="TCS",
            source_url="https://www.nseindia.com/reports/tcs",
        )
    )
    hits = store.search("revenue cash flow", ticker="RELIANCE", limit=5)
    assert hits
    assert hits[0].source.source_id == reliance.source_id
    assert all(hit.source.source_id != other.source_id for hit in hits)
    assert hits[0].score > 0


def test_retrieval_hides_sources_without_display_permission() -> None:
    store = EvidenceStore()
    # The store rejects content that cannot legally be displayed by its API.
    with pytest.raises(PermissionError):
        store.ingest(request(rights_value=rights(display_permitted=False)))
    assert store.source_count == 0


def test_ingestion_rejects_unattested_or_unretained_content() -> None:
    with pytest.raises(ValueError, match="operator_attested"):
        EvidenceStore().ingest(request(rights_value=rights(operator_attested=False)))
    with pytest.raises(PermissionError, match="display and in-memory retention"):
        EvidenceStore().ingest(request(rights_value=rights(retention_permitted=False)))


def test_malformed_evidence_is_rejected() -> None:
    with pytest.raises(ValidationError):
        request(text="   ")
    with pytest.raises(ValidationError):
        request(source_url="not a URL")
    with pytest.raises(ValidationError):
        EvidenceIngestRequest(
            title="bad time", source_url="https://www.nseindia.com/report",
            source_type=SourceType.NEWS, text="news", rights=rights(),
            published_at=datetime(2025, 1, 1),
        )


def test_large_content_is_chunked_without_losing_offsets() -> None:
    text = ("First paragraph with a reliable source passage.\n\n" * 80).strip()
    source, passages = EvidenceStore().ingest(request(text))
    assert len(passages) > 1
    for passage in passages:
        assert passage.source_id == source.source_id
        assert text[passage.start_offset:passage.end_offset] == passage.text
