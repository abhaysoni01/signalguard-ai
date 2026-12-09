"""Low-state provider contracts; outputs are resolved into strict domain schemas locally."""

from __future__ import annotations

from pydantic import Field

from app.schemas import StrictModel


class RebuttalWireRound(StrictModel):
    # One single-line record per rebuttal: agent|target_claim|stance|reason|citation_ids
    rebuttals: str = Field(max_length=6000)


class JudgeWireOutput(StrictModel):
    # Identifiers are comma-separated, then resolved against validated local records.
    thesis: str = Field(max_length=1000)
    thesis_citation_ids: str = Field(max_length=256)
    positive_claim_ids: str = Field(max_length=512)
    negative_claim_ids: str = Field(max_length=512)
    risk_claim_ids: str = Field(max_length=512)
    beginner_explanation: str = Field(max_length=1000)
    beginner_citation_ids: str = Field(max_length=256)
    disagreement_lines: str = Field(max_length=4000)


class CitationAuditWireOutput(StrictModel):
    # One single-line record per audit item: compact_id|status|reason
    assessment_lines: str = Field(max_length=12000)
