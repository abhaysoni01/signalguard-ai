"""Rights-aware bounded retrieval packet and provenance helpers."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from app.evidence import EvidenceStore
from app.schemas import (
    DataMode,
    EvidencePassage,
    ForecastResponse,
    ForecastStatus,
    FreshnessState,
    SourceRecord,
    SourceType,
    VerificationStatus,
)
from app.research.security import screen_and_quarantine


MAX_PACKET_PASSAGES = 16
MAX_PACKET_CHARS = 18_000


def _source_data(source: SourceRecord, passage: EvidencePassage, text: str) -> dict:
    return {
        "source_id": source.source_id,
        "ticker": source.ticker,
        "source_type": source.source_type.value,
        "provider_id": source.provider_id,
        "passage_id": passage.passage_id,
        "source_url": str(source.source_url),
        "title": source.title,
        "published_at": source.published_at.isoformat() if source.published_at else None,
        "retrieved_at": source.retrieved_at.isoformat(),
        "verification_status": source.verification_status.value,
        "source_authenticity_established": False,
        "text": text,
    }


def build_evidence_packet(store: EvidenceStore, ticker: str) -> tuple[list[dict], int, int]:
    quarantined_count = screen_and_quarantine(store, ticker)
    hits_by_id = {}
    withheld_passages = set()
    for query in (f"{ticker} financial results revenue earnings", "growth margins debt valuation", "macro rates market risks"):
        for hit in store.search(query, ticker=ticker, include_global=True, limit=24):
            if hit.source.third_party_processing_permitted is True:
                hits_by_id.setdefault(hit.passage.passage_id, hit)
            else:
                withheld_passages.add(hit.passage.passage_id)
    candidates = sorted(hits_by_id.values(), key=lambda hit: (hit.score, hit.source.retrieved_at), reverse=True)
    packet: list[dict] = []
    used_chars = 0
    for hit in candidates:
        if len(packet) >= MAX_PACKET_PASSAGES or used_chars >= MAX_PACKET_CHARS:
            break
        remaining = MAX_PACKET_CHARS - used_chars
        excerpt = hit.passage.text[:remaining]
        if not excerpt.strip():
            continue
        packet.append(_source_data(hit.source, hit.passage, excerpt))
        used_chars += len(excerpt)
    return packet, quarantined_count, len(withheld_passages)


def forecast_is_processable(forecast: ForecastResponse | None) -> bool:
    if forecast is None or forecast.status != ForecastStatus.AVAILABLE or forecast.probability is None:
        return False
    return bool(forecast.source_provenance) and all(
        item.third_party_processing_permitted for item in forecast.source_provenance
    )


def attach_forecast_passage(store: EvidenceStore, forecast: ForecastResponse) -> dict | None:
    if not forecast_is_processable(forecast):
        return None
    quote = (
        f"SignalGuard quantitative result: {forecast.probability:.6f} probability from {forecast.model_id} "
        f"for event '{forecast.event}', horizon {forecast.forecast_horizon_sessions} trading sessions, "
        f"as of {forecast.as_of.isoformat()}, data freshness {forecast.data_freshness.value}, "
        f"price basis {forecast.price_basis}."
    )
    digest = hashlib.sha256(quote.encode("utf-8")).hexdigest()
    source_id = f"derived-forecast:{digest[:24]}"
    passage_id = f"derived-passage:{digest[:24]}"
    source = store.get_source(source_id)
    if source is None:
        base = forecast.source_provenance[0]
        if base.source_url is None:
            return None
        source = SourceRecord(
            source_id=source_id,
            ticker=forecast.ticker,
            source_url=base.source_url,
            source_type=SourceType.PRICE_HISTORY,
            retrieved_at=datetime.now(timezone.utc),
            verification_status=VerificationStatus.PENDING,
            freshness=forecast.data_freshness,
            data_mode=DataMode.HISTORICAL,
            provider_id="signalguard-derived-forecast",
            title="Derived quantitative forecast; see underlying source IDs",
            content_sha256=digest,
            license_reference="Derived result; underlying source permissions apply",
            display_permitted=True,
            training_permitted=False,
            retention_permitted=True,
            third_party_processing_permitted=True,
            content_is_untrusted=False,
        )
        passage = EvidencePassage(
            passage_id=passage_id,
            source_id=source_id,
            text=quote,
            record_ref="forecast-result",
            content_sha256=digest,
        )
        store.add_source(source, (passage,))
    passages = store.get_passages(source_id) or ()
    if not passages:
        return None
    return _source_data(source, passages[0], passages[0].text)


def packet_json(evidence: list[dict]) -> str:
    return json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))

