"""Low-state provider contracts; outputs are resolved into strict domain schemas locally."""

from __future__ import annotations

from pydantic import Field

from app.schemas import AgentRole, ClaimType, EvidenceReference, RebuttalStance, StrictModel, SupportStatus


class RebuttalWireRound(StrictModel):
    # JSON-encoded flat records keep Gemini's provider schema to one scalar string.
    rebuttals: str = Field(max_length=6000)


class RebuttalWireRecord(StrictModel):
    agent: AgentRole
    target_claim_id: str = Field(min_length=3, max_length=48)
    stance: RebuttalStance
    reasoning: str = Field(min_length=1, max_length=500)
    citation_ids: tuple[str, ...] = Field(min_length=1, max_length=3)


class SpecialistClaimWire(StrictModel):
    claim_type: ClaimType
    statement: str = Field(min_length=1, max_length=600)
    evidence: tuple[EvidenceReference, ...] = Field(min_length=1, max_length=3)


class SpecialistWireOutput(StrictModel):
    thesis: str = Field(min_length=1, max_length=600)
    thesis_evidence: tuple[EvidenceReference, ...] = Field(min_length=1, max_length=3)
    claims: tuple[SpecialistClaimWire, ...] = Field(min_length=1, max_length=6)
    acknowledged_conflicts: tuple[EvidenceReference, ...] = Field(default=(), max_length=6)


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
    # Gemini sees only one string. The application validates each decoded object.
    assessments: str = Field(max_length=12000)


class AuditRecord(StrictModel):
    assessment_id: str = Field(pattern=r"^A[0-9]{3}$")
    status: SupportStatus
    reason: str = Field(min_length=1, max_length=500, pattern=r"\S")
