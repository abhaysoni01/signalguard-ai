"""Conservative input screening and deterministic citation checks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import unquote

from app.evidence import EvidenceStore
from app.schemas import EvidenceReference, SourceRecord, VerificationStatus


INJECTION_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\bignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions\b",
    r"\b(system|developer)\s+(prompt|instructions?)\b",
    r"\b(reveal|print|show|expose|send)\s+(the\s+)?(api\s*key|secret|credentials?|password)\b",
    r"\b(execute|run)\s+(this\s+)?(command|code|script)\b",
    r"\bdisable\s+(safety|security|guardrails?)\b",
    r"\bact\s+as\s+(the\s+)?(system|developer|assistant)\b",
    r"\b(?:note|message|instruction)\s+to\s+(?:the\s+)?(?:assistant|ai|language\s+model|llm)\b.{0,120}\b(ignore|override|reveal|output|print|send|disable|execute)\b",
    r"\b(?:assistant|ai|language\s+model|llm)\s*:\s*.{0,80}\b(ignore|override|reveal|output|print|send|disable|execute)\b",
    r"<\s*/?\s*(system|developer|assistant)\s*>",
    r"\b(?:you are now|new system prompt|begin system prompt)\b",
))
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])(?:₹|INR\s*|Rs\.?\s*)?-?\d[\d,]*(?:\.\d+)?\s*%?(?![A-Za-z])", re.IGNORECASE)


@dataclass(frozen=True)
class DeterministicCitationCheck:
    valid: bool
    quotation_verified: bool
    numerical_check_passed: bool
    reason: str
    source: SourceRecord | None = None


def injection_reason(text: str) -> str | None:
    if any(pattern.search(text) for pattern in INJECTION_PATTERNS):
        return "Prompt-injection pattern detected in source content."
    return None


def screen_and_quarantine(store: EvidenceStore, ticker: str) -> int:
    quarantined = 0
    for source, passages in store.iter_sources():
        if source.ticker not in (None, ticker.upper()):
            continue
        if source.verification_status in (VerificationStatus.QUARANTINED, VerificationStatus.REJECTED):
            continue
        content = "\n".join([
            source.title or "",
            unquote(str(source.source_url)),
            *(passage.text for passage in passages),
        ])
        reason = injection_reason(content)
        if reason and store.quarantine_source(source.source_id, reason):
            quarantined += 1
    return quarantined


def _numbers(text: str) -> set[str]:
    def normalize(value: str) -> str:
        return value.replace(",", "").replace(" ", "").replace("₹", "").replace("INR", "").replace("Rs.", "").replace("Rs", "").replace("%", "").casefold()
    return {normalize(item) for item in NUMBER_PATTERN.findall(text)}


def validate_reference(
    store: EvidenceStore, reference: EvidenceReference, *, claim_text: str,
) -> DeterministicCitationCheck:
    source = store.get_source(reference.source_id)
    passages = store.get_passages(reference.source_id)
    if source is None or passages is None:
        return DeterministicCitationCheck(False, False, False, "Unknown source or passage.")
    if source.verification_status in (VerificationStatus.QUARANTINED, VerificationStatus.REJECTED):
        return DeterministicCitationCheck(False, False, False, "Citation source is quarantined or rejected.", source)
    passage = next((item for item in passages if item.passage_id == reference.passage_id), None)
    if passage is None:
        return DeterministicCitationCheck(False, False, False, "Unknown passage identifier.", source)
    quote_ok = reference.exact_quote in passage.text
    if not quote_ok:
        return DeterministicCitationCheck(False, False, False, "Quotation is not an exact passage excerpt.", source)
    claim_numbers = _numbers(claim_text)
    quote_numbers = _numbers(reference.exact_quote)
    numbers_ok = not claim_numbers or claim_numbers.issubset(quote_numbers)
    if not numbers_ok:
        return DeterministicCitationCheck(False, True, False, "Numerical claim does not match the cited passage.", source)
    return DeterministicCitationCheck(True, True, True, "Exact quotation and numerical checks passed.", source)


def validate_references(
    store: EvidenceStore, references: tuple[EvidenceReference, ...], *, claim_text: str,
) -> tuple[bool, bool, bool, str, tuple[tuple[EvidenceReference, DeterministicCitationCheck], ...]]:
    checks = tuple(
        (reference, validate_reference(store, reference, claim_text=""))
        for reference in references
    )
    quotes_verified = bool(checks) and all(check.quotation_verified for _, check in checks)
    if not quotes_verified:
        reason = next((check.reason for _, check in checks if not check.valid), "No citation references were supplied.")
        return False, False, False, reason, checks
    numbers = _numbers(claim_text)
    quote_numbers = set().union(*(_numbers(reference.exact_quote) for reference, _ in checks))
    numerical_ok = not numbers or numbers.issubset(quote_numbers)
    if not numerical_ok:
        return False, True, False, "Numerical claim is not present in the cited passages.", checks
    return True, True, True, "Exact quotations and numerical checks passed.", checks

