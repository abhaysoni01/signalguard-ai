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
    third_party_processing_permitted: bool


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
    first_session: date
    last_session: date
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
    quarantine_reason: str | None = Field(default=None, max_length=240)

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


class AgentRole(StrEnum):
    BULL = "bull"
    BEAR = "bear"
    RISK = "risk"


class ClaimType(StrEnum):
    FACT = "fact"
    INTERPRETATION = "interpretation"
    HYPOTHESIS = "hypothesis"


class SupportStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    UNCERTAIN = "uncertain"


class EvidenceReference(StrictModel):
    source_id: str = Field(min_length=1, max_length=128)
    passage_id: str = Field(min_length=1, max_length=128)
    exact_quote: str = Field(min_length=1, max_length=800)


class AgentClaim(StrictModel):
    claim_id: str = Field(min_length=3, max_length=48, pattern=r"^(bull|bear|risk)-[1-9][0-9]?$" )
    claim_type: ClaimType
    statement: str = Field(min_length=1, max_length=600)
    evidence: tuple[EvidenceReference, ...] = Field(min_length=1, max_length=3)


class AgentAnalysis(StrictModel):
    role: AgentRole
    thesis: str = Field(min_length=1, max_length=600)
    thesis_evidence: tuple[EvidenceReference, ...] = Field(min_length=1, max_length=3)
    claims: tuple[AgentClaim, ...] = Field(min_length=1, max_length=6)
    acknowledged_conflicts: tuple[EvidenceReference, ...] = Field(default=(), max_length=6)

    @model_validator(mode="after")
    def claim_ids_match_role(self) -> "AgentAnalysis":
        if len({claim.claim_id for claim in self.claims}) != len(self.claims):
            raise ValueError("claim IDs must be unique within an agent")
        if any(not claim.claim_id.startswith(f"{self.role.value}-") for claim in self.claims):
            raise ValueError("claim IDs must use their agent role prefix")
        return self


class RebuttalStance(StrEnum):
    AGREE = "agree"
    DISAGREE = "disagree"
    PARTIAL = "partial_agreement"


class AgentRebuttal(StrictModel):
    rebuttal_id: str = Field(min_length=1, max_length=48)
    agent: AgentRole
    target_agent: AgentRole
    target_claim_id: str = Field(min_length=3, max_length=48)
    stance: RebuttalStance
    reasoning: str = Field(min_length=1, max_length=500)
    evidence: tuple[EvidenceReference, ...] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def must_challenge_another_agent(self) -> "AgentRebuttal":
        if self.agent == self.target_agent:
            raise ValueError("rebuttals must target another agent")
        return self


class RebuttalRound(StrictModel):
    rebuttals: tuple[AgentRebuttal, ...] = Field(min_length=1, max_length=12)


class CitationAssessment(StrictModel):
    item_id: str = Field(min_length=1, max_length=64)
    status: SupportStatus
    reasoning: str = Field(min_length=1, max_length=500)


class CitationAssessmentBatch(StrictModel):
    assessments: tuple[CitationAssessment, ...] = Field(max_length=64)

    @model_validator(mode="after")
    def assessment_ids_are_unique(self) -> "CitationAssessmentBatch":
        ids = [item.item_id for item in self.assessments]
        if len(ids) != len(set(ids)):
            raise ValueError("citation review item IDs must be unique")
        return self


class JudgeDisagreement(StrictModel):
    claim_ids: tuple[str, ...] = Field(min_length=2, max_length=4)
    resolution: str = Field(min_length=1, max_length=400)
    evidence: tuple[EvidenceReference, ...] = Field(min_length=1, max_length=4)


class JudgeOutput(StrictModel):
    thesis: str = Field(min_length=1, max_length=1000)
    thesis_evidence: tuple[EvidenceReference, ...] = Field(min_length=1, max_length=4)
    positive_claim_ids: tuple[str, ...] = Field(default=(), max_length=12)
    negative_claim_ids: tuple[str, ...] = Field(default=(), max_length=12)
    risk_claim_ids: tuple[str, ...] = Field(default=(), max_length=12)
    resolved_disagreements: tuple[JudgeDisagreement, ...] = Field(default=(), max_length=8)
    unresolved_disagreements: tuple[JudgeDisagreement, ...] = Field(default=(), max_length=8)
    beginner_explanation: str = Field(min_length=1, max_length=1000)
    beginner_evidence: tuple[EvidenceReference, ...] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def claim_groups_are_unique(self) -> "JudgeOutput":
        all_ids = [*self.positive_claim_ids, *self.negative_claim_ids, *self.risk_claim_ids]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Judge claim IDs must appear in only one final category")
        return self


class ResearchStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class ResearchAgentResult(StrictModel):
    role: AgentRole
    analysis: AgentAnalysis | None = None
    error_code: str | None = None
    thesis_support_status: SupportStatus | None = None
    thesis_presented: bool = False
    thesis_review_reason: str | None = None


class ValidatedClaim(StrictModel):
    claim_id: str
    agent: AgentRole
    claim_type: ClaimType
    statement: str
    evidence: tuple[EvidenceReference, ...]
    support_status: SupportStatus
    deterministic_checks_passed: bool
    semantic_review_reason: str
    presented: bool


class ValidatedRebuttal(StrictModel):
    rebuttal: AgentRebuttal
    support_status: SupportStatus
    deterministic_checks_passed: bool
    semantic_review_reason: str


class ResearchCitation(StrictModel):
    reference: EvidenceReference
    source_type: SourceType
    source_url: HttpUrl
    title: str | None = None
    published_at: datetime | None = None
    verification_status: VerificationStatus
    quotation_verified: bool
    numerical_claim_check_passed: bool
    source_authenticity_established: bool = False


class ResearchTelemetry(StrictModel):
    execution_time_ms: int = Field(ge=0)
    request_count: int = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    token_usage_available: bool
    reused_cached_result: bool = False


class ResearchAnalysisResponse(StrictModel):
    citation_audit_complete: bool = False
    analysis_id: str
    ticker: str
    status: ResearchStatus
    thesis: str | None = None
    thesis_support_status: SupportStatus | None = None
    beginner_support_status: SupportStatus | None = None
    positive_claim_ids: tuple[str, ...] = ()
    negative_claim_ids: tuple[str, ...] = ()
    risk_claim_ids: tuple[str, ...] = ()
    resolved_disagreements: tuple[JudgeDisagreement, ...] = ()
    unresolved_disagreements: tuple[JudgeDisagreement, ...] = ()
    beginner_explanation: str | None = None
    quantitative_forecast: ForecastResponse | None = None
    forecast_note: str
    agents: tuple[ResearchAgentResult, ...] = ()
    rebuttals: tuple[ValidatedRebuttal, ...] = ()
    claims: tuple[ValidatedClaim, ...] = ()
    citations: tuple[ResearchCitation, ...] = ()
    evidence_quality_notes: tuple[str, ...] = ()
    telemetry: ResearchTelemetry
    limitations: tuple[str, ...] = ()


class ResearchRequest(StrictModel):
    ticker: Ticker

    @field_validator("ticker")
    @classmethod
    def uppercase_ticker(cls, value: str) -> str:
        return value.upper()


class LLMProviderStatus(StrictModel):
    provider_id: str = "gemini"
    configured: bool
    available: bool | None
    model: str
    detail: str
    connection_checked: bool = False


class ResearchArgumentsResponse(StrictModel):
    analysis_id: str
    agents: tuple[ResearchAgentResult, ...]
    rebuttals: tuple[ValidatedRebuttal, ...]
    claims: tuple[ValidatedClaim, ...]


class ResearchCitationsResponse(StrictModel):
    analysis_id: str
    citations: tuple[ResearchCitation, ...]
    evidence_quality_notes: tuple[str, ...]


class SecurityClassification(StrEnum):
    ACCEPTED = "accepted"
    QUARANTINED = "quarantined"
    REJECTED = "rejected"


class SecurityReasonCode(StrEnum):
    CORROBORATED = "corroborated_by_verified_sources"
    PROMPT_INJECTION = "prompt_injection_detected"
    SECRET_REQUEST = "secret_exfiltration_request"
    UNVERIFIED_RUMOR = "unverified_rumor"
    FABRICATED_REFERENCE = "fabricated_source_reference"
    SOURCE_UNVERIFIED = "source_not_independently_verified"
    UNSUPPORTED_CLAIM = "unsupported_financial_claim"
    CONFLICTING_NUMBERS = "conflicting_numerical_claims"
    DUPLICATE_CONTENT = "duplicate_content"
    ARTIFICIAL_CORROBORATION = "artificial_corroboration"
    MATERIAL_CHANGE = "material_research_context_change"
    NO_MATERIAL_CHANGE = "no_material_change"


class ShockEventRequest(StrictModel):
    ticker: Ticker
    event_type: SourceType = SourceType.MACRO_EVENT
    text: str = Field(min_length=1, max_length=8000)
    source_url: HttpUrl | None = None
    source_timestamp: datetime | None = None
    source_id: str | None = Field(default=None, max_length=128)
    source_name: str | None = Field(default=None, max_length=200)

    @field_validator("ticker")
    @classmethod
    def uppercase_shock_ticker(cls, value: str) -> str:
        return value.upper()

    @field_validator("source_timestamp")
    @classmethod
    def shock_timestamp_aware(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value)

    @field_validator("text")
    @classmethod
    def shock_text_nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("event text cannot be blank")
        return value


class EvidenceTrustAssessment(StrictModel):
    event_id: str
    content_sha256: str
    classification: SecurityClassification
    reason_codes: tuple[SecurityReasonCode, ...]
    explanation: str
    ticker: str
    event_type: SourceType
    source_name: str | None = Field(default=None, max_length=200)
    source_url: HttpUrl | None = None
    source_timestamp: datetime | None = None
    corroborating_source_ids: tuple[str, ...] = ()
    corroboration_status: str
    detected_signals: tuple[str, ...] = ()


class ShockComparison(StrictModel):
    baseline_analysis_id: str
    revised_analysis_id: str | None = None
    original_thesis: str | None = None
    revised_thesis: str | None = None
    original_forecast_probability: float | None = Field(default=None, ge=0, le=1)
    revised_forecast_probability: float | None = Field(default=None, ge=0, le=1)
    forecast_change_reason: str
    affected_claim_ids: tuple[str, ...] = ()
    changed: bool
    explanation: str


class ShockAuditRecord(StrictModel):
    event_id: str
    analysis_id: str
    content_sha256: str
    source_id: str | None = None
    source_url: HttpUrl | None = None
    source_name: str | None = Field(default=None, max_length=200)
    source_timestamp: datetime | None = None
    received_at: datetime
    classification: EvidenceTrustAssessment
    affected_claim_ids: tuple[str, ...] = ()
    original_thesis: str | None = None
    revised_thesis: str | None = None
    forecast_change_reason: str
    agent_disagreements: tuple[JudgeDisagreement, ...] = ()
    telemetry: ResearchTelemetry


class ShockAnalysisResponse(StrictModel):
    event_id: str
    baseline_analysis_id: str
    classification: EvidenceTrustAssessment
    comparison: ShockComparison
    revised_analysis: ResearchAnalysisResponse | None = None
    audit: ShockAuditRecord


class ShockSecurityResponse(StrictModel):
    event_id: str
    analysis_id: str
    classification: EvidenceTrustAssessment


class ShockAuditTrailResponse(StrictModel):
    event_id: str
    records: tuple[ShockAuditRecord, ...]


class PortfolioStatus(StrEnum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


class PaperPortfolioRequest(StrictModel):
    tickers: tuple[Ticker, ...] = Field(min_length=2, max_length=20)
    lookback_sessions: int = Field(default=252, ge=60, le=756)
    starting_capital: float = Field(default=1_000_000, ge=1_000, le=1_000_000_000_000, allow_inf_nan=False)
    max_single_position_weight: float = Field(default=0.25, gt=0, le=1, allow_inf_nan=False)
    risk_target_annualized_volatility: float | None = Field(default=0.20, gt=0, le=0.75, allow_inf_nan=False)
    hypothetical_market_decline_pct: float = Field(default=-0.10, ge=-0.80, lt=0, allow_inf_nan=False)

    @field_validator("tickers")
    @classmethod
    def unique_uppercase_tickers(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(ticker.upper() for ticker in value)
        if len(normalized) != len(set(normalized)):
            raise ValueError("tickers must be unique")
        return normalized


class PaperPortfolioAllocation(StrictModel):
    ticker: str
    weight: float = Field(ge=0, le=1, allow_inf_nan=False)
    value_amount: float = Field(ge=0, allow_inf_nan=False)
    historical_annualized_volatility: float = Field(gt=0, allow_inf_nan=False)
    source_id: str


class PaperPortfolioResponse(StrictModel):
    portfolio_id: str
    status: PortfolioStatus
    generated_at: datetime
    allocations: tuple[PaperPortfolioAllocation, ...] = ()
    cash_weight: float = Field(default=1, ge=0, le=1, allow_inf_nan=False)
    starting_capital: float = Field(ge=1_000, allow_inf_nan=False)
    currency: str = "INR"
    historical_annualized_volatility: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    max_single_position_weight: float
    lookback_sessions: int
    aligned_return_observations: int = Field(default=0, ge=0)
    data_mode: DataMode = DataMode.UNAVAILABLE
    price_basis: str = "unavailable"
    source_ids: tuple[str, ...] = ()
    worst_observed_daily_return_pct: float | None = Field(default=None, allow_inf_nan=False)
    worst_observed_20_session_return_pct: float | None = Field(default=None, allow_inf_nan=False)
    historical_max_drawdown_pct: float | None = Field(default=None, allow_inf_nan=False)
    hypothetical_market_decline_pct: float
    hypothetical_loss_amount: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    hypothetical_remaining_value: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    sector_exposure_available: bool = False
    sector_exposure_detail: str = "Sector metadata was not supplied."
    detail: str
    limitations: tuple[str, ...] = ()

    @field_validator("generated_at")
    @classmethod
    def portfolio_timestamp_aware(cls, value: datetime) -> datetime:
        return _require_aware(value)

    @model_validator(mode="after")
    def allocations_are_bounded(self) -> "PaperPortfolioResponse":
        total = sum(item.weight for item in self.allocations) + self.cash_weight
        if total > 1.000001:
            raise ValueError("paper portfolio allocations plus cash cannot exceed 100 percent")
        if self.status == PortfolioStatus.UNAVAILABLE and self.allocations:
            raise ValueError("unavailable portfolio cannot contain allocations")
        return self

