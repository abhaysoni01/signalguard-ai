"""Bounded in-memory source catalog and keyword passage retrieval."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from uuid import uuid4

from app.schemas import (
    DataMode,
    EvidenceIngestRequest,
    EvidencePassage,
    EvidenceSearchHit,
    FreshnessState,
    SourceRecord,
    VerificationStatus,
)


MAX_SOURCES = 500
MAX_STORED_CHARACTERS = 8_000_000
PASSAGE_LENGTH = 1400
PASSAGE_OVERLAP = 120
TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


class EvidenceStore:
    """Process-local evidence catalog. Documents remain untrusted and unverified."""

    def __init__(self) -> None:
        self._sources: OrderedDict[str, SourceRecord] = OrderedDict()
        self._passages: dict[str, tuple[EvidencePassage, ...]] = {}
        self._stored_characters = 0

    @property
    def source_count(self) -> int:
        return len(self._sources)

    def add_source(
        self, source: SourceRecord, passages: tuple[EvidencePassage, ...] = ()
    ) -> None:
        if source.source_id in self._sources:
            raise ValueError("source_id already exists")
        if any(passage.source_id != source.source_id for passage in passages):
            raise ValueError("all passages must reference the source being registered")
        self._sources[source.source_id] = source
        self._passages[source.source_id] = passages
        self._stored_characters += sum(len(passage.text) for passage in passages)
        while (
            len(self._sources) > MAX_SOURCES
            or self._stored_characters > MAX_STORED_CHARACTERS
        ):
            oldest_id, _ = self._sources.popitem(last=False)
            removed = self._passages.pop(oldest_id, ())
            self._stored_characters -= sum(len(passage.text) for passage in removed)

    def ingest(self, request: EvidenceIngestRequest) -> tuple[SourceRecord, tuple[EvidencePassage, ...]]:
        rights = request.rights
        if not rights.operator_attested:
            raise ValueError("operator_attested must be true")
        if not rights.display_permitted or not rights.retention_permitted:
            raise PermissionError(
                "Evidence retrieval requires an explicit license permitting display and in-memory retention"
            )
        text = request.text
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        source_id = f"evidence:{uuid4().hex}"
        source = SourceRecord(
            source_id=source_id,
            ticker=request.ticker,
            source_url=request.source_url,
            source_type=request.source_type,
            published_at=request.published_at,
            retrieved_at=datetime.now(timezone.utc),
            verification_status=VerificationStatus.PENDING,
            freshness=FreshnessState.UNKNOWN,
            data_mode=DataMode.NOT_APPLICABLE,
            provider_id="pasted-or-uploaded",
            title=request.title.strip(),
            content_sha256=content_hash,
            license_reference=rights.license_reference,
            display_permitted=rights.display_permitted,
            training_permitted=rights.training_permitted,
            retention_permitted=rights.retention_permitted,
            third_party_processing_permitted=rights.third_party_processing_permitted,
        )
        passages = self._chunk(source_id, text)
        self.add_source(source, passages)
        return source, passages

    def get_source(self, source_id: str) -> SourceRecord | None:
        return self._sources.get(source_id)

    def get_passages(self, source_id: str) -> tuple[EvidencePassage, ...] | None:
        if source_id not in self._sources:
            return None
        return self._passages.get(source_id, ())

    def iter_sources(self):
        """Return a stable bounded snapshot for local security screening."""
        return tuple((source, self._passages.get(source_id, ())) for source_id, source in self._sources.items())

    def quarantine_source(self, source_id: str, reason: str) -> SourceRecord | None:
        source = self._sources.get(source_id)
        if source is None:
            return None
        quarantined = source.model_copy(update={
            "verification_status": VerificationStatus.QUARANTINED,
            "quarantine_reason": reason[:240],
        })
        self._sources[source_id] = quarantined
        return quarantined

    def search(
        self, query: str, *, ticker: str | None = None, limit: int = 10, include_global: bool = False
    ) -> tuple[EvidenceSearchHit, ...]:
        query_terms = self._tokens(query)
        if not query_terms:
            return ()
        ticker_filter = ticker.upper() if ticker else None
        documents: list[tuple[SourceRecord, EvidencePassage, list[str]]] = []
        for source_id, source in self._sources.items():
            if source.verification_status in (VerificationStatus.QUARANTINED, VerificationStatus.REJECTED):
                continue
            if ticker_filter and source.ticker != ticker_filter and not (include_global and source.ticker is None):
                continue
            if source.display_permitted is not True:
                continue
            for passage in self._passages.get(source_id, ()):
                tokens = self._tokens(passage.text)
                if tokens:
                    documents.append((source, passage, tokens))
        if not documents:
            return ()

        document_frequency: Counter[str] = Counter()
        for _, _, tokens in documents:
            document_frequency.update(set(tokens))
        average_length = sum(len(tokens) for _, _, tokens in documents) / len(documents)
        k1 = 1.5
        b = 0.75
        hits: list[EvidenceSearchHit] = []
        for source, passage, tokens in documents:
            frequencies = Counter(tokens)
            score = 0.0
            for term in set(query_terms):
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                doc_frequency = document_frequency[term]
                inverse_frequency = math.log(
                    1 + (len(documents) - doc_frequency + 0.5) / (doc_frequency + 0.5)
                )
                denominator = frequency + k1 * (
                    1 - b + b * len(tokens) / max(average_length, 1.0)
                )
                score += inverse_frequency * frequency * (k1 + 1) / denominator
            if score > 0:
                hits.append(EvidenceSearchHit(source=source, passage=passage, score=score))
        hits.sort(
            key=lambda hit: (hit.score, hit.source.retrieved_at), reverse=True
        )
        return tuple(hits[:limit])

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return [token.casefold() for token in TOKEN_PATTERN.findall(text)]

    @staticmethod
    def _chunk(source_id: str, text: str) -> tuple[EvidencePassage, ...]:
        passages: list[EvidencePassage] = []
        start = 0
        while start < len(text):
            end = min(start + PASSAGE_LENGTH, len(text))
            if end < len(text):
                boundary = text.rfind("\n\n", start + PASSAGE_LENGTH // 2, end)
                if boundary > start:
                    end = boundary
            chunk = text[start:end]
            if chunk.strip():
                passages.append(
                    EvidencePassage(
                        passage_id=f"passage:{uuid4().hex}",
                        source_id=source_id,
                        text=chunk,
                        start_offset=start,
                        end_offset=end,
                        content_sha256=hashlib.sha256(chunk.encode("utf-8")).hexdigest(),
                    )
                )
            if end >= len(text):
                break
            start = max(start + 1, end - PASSAGE_OVERLAP)
        return tuple(passages)
