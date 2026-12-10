"""Small, rate-limited reader for official SEC companyfacts disclosures."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timezone
from typing import Any

import httpx

from app.evidence import EvidenceStore
from app.schemas import (
    DataMode,
    EvidencePassage,
    FreshnessState,
    SourceRecord,
    SourceType,
    VerificationStatus,
)


SEC_FAQ = "https://www.sec.gov/about/webmaster-frequently-asked-questions"
SEC_COMPANY_FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/-index.html"
MAX_FACTS_BYTES = 8_000_000
_SEC_REQUEST_LOCK = asyncio.Lock()
_SEC_LAST_REQUEST = 0.0

# Tickers are selected explicitly; a ticker is never converted to a guessed CIK.
ELIGIBLE_COMPANIES = {
    "HDFCBANK": ("0001144967", "HDFC Bank Limited"),
    "INFY": ("0001067491", "Infosys Limited"),
    "WIT": ("0001123799", "Wipro Limited"),
}

METRICS = {
    "Revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "Revenue"),
    "Net income": ("ProfitLoss", "NetIncomeLoss", "ProfitLossAttributableToOwnersOfParent"),
    "Total assets": ("Assets", "AssetsTotal"),
    "Total liabilities": ("Liabilities", "Liabilities"),
}
ELIGIBLE_FORMS = {"20-F", "6-K", "10-K", "10-Q", "40-F"}


class SecEdgarError(RuntimeError):
    pass


async def _respect_fair_access() -> None:
    """Keep this process below SEC's 10 requests/second public ceiling."""
    global _SEC_LAST_REQUEST
    async with _SEC_REQUEST_LOCK:
        loop = asyncio.get_running_loop()
        delay = 0.12 - (loop.time() - _SEC_LAST_REQUEST)
        if delay > 0:
            await asyncio.sleep(delay)
        _SEC_LAST_REQUEST = loop.time()


def _passage_id(cik: str, accession: str, tag: str, end: str, unit: str) -> str:
    raw = f"{cik}:{accession}:{tag}:{end}:{unit}"
    return "sec-fact:" + hashlib.sha256(raw.encode()).hexdigest()[:32]


class SecEdgarProvider:
    def __init__(self, user_agent: str, timeout_seconds: float = 8.0, transport: Any = None) -> None:
        self.user_agent = user_agent
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    async def _get_companyfacts(self, cik: str) -> dict[str, Any]:
        await _respect_fair_access()
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                follow_redirects=False,
                transport=self.transport,
                headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate", "Accept": "application/json"},
            ) as client:
                response = await client.get(SEC_COMPANY_FACTS.format(cik=cik))
        except httpx.TimeoutException as exc:
            raise SecEdgarError("SEC EDGAR request timed out") from exc
        except httpx.HTTPError as exc:
            raise SecEdgarError(f"SEC EDGAR connection failed ({type(exc).__name__})") from exc
        if len(response.content) > MAX_FACTS_BYTES:
            raise SecEdgarError("SEC EDGAR response exceeded the size limit")
        if response.status_code != 200:
            raise SecEdgarError(f"SEC EDGAR returned HTTP {response.status_code}")
        try:
            data = response.json()
        except ValueError as exc:
            raise SecEdgarError("SEC EDGAR returned malformed JSON") from exc
        if not isinstance(data, dict) or not isinstance(data.get("facts"), dict):
            raise SecEdgarError("SEC companyfacts response has no facts object")
        return data

    async def load(self, store: EvidenceStore, ticker: str) -> tuple[SourceRecord, tuple[EvidencePassage, ...]]:
        normalized = ticker.upper()
        company = ELIGIBLE_COMPANIES.get(normalized)
        if company is None:
            raise ValueError("No configured SEC filing mapping for this ticker. Eligible: HDFCBANK, INFY, WIT.")
        cik, company_name = company
        payload = await self._get_companyfacts(cik)
        facts = payload["facts"]
        passages: list[EvidencePassage] = []
        retrieved_at = datetime.now(timezone.utc)
        for namespace, concepts in facts.items():
            if not isinstance(concepts, dict):
                continue
            for label, candidates in METRICS.items():
                selected = next((tag for tag in candidates if isinstance(concepts.get(tag), dict)), None)
                if selected is None:
                    continue
                units = concepts[selected].get("units", {})
                for unit, observations in units.items():
                    eligible = [
                        item for item in observations
                        if isinstance(item, dict) and item.get("form") in ELIGIBLE_FORMS
                        and item.get("end") and item.get("accn") and item.get("filed")
                    ]
                    # Keep recent, filing-backed observations, deduplicated by accession/period.
                    eligible.sort(key=lambda item: (str(item["filed"]), str(item["end"])), reverse=True)
                    seen: set[tuple[str, str]] = set()
                    for item in eligible:
                        key = (str(item["accn"]), str(item["end"]))
                        if key in seen:
                            continue
                        seen.add(key)
                        accession = str(item["accn"])
                        filing_url = SEC_ARCHIVE.format(cik=str(int(cik)), accession=accession.replace("-", ""))
                        value = item.get("val")
                        text = (
                            f"{company_name} ({normalized}) — SEC reported {label}: {value} {unit}; "
                            f"reporting period ended {item['end']}; filed {item['filed']}; "
                            f"form {item['form']}; fiscal year {item.get('fy', 'not stated')} "
                            f"period {item.get('fp', 'not stated')}; XBRL concept {namespace}:{selected}; "
                            f"accession {accession}. Source filing reference: {filing_url}. "
                            "This is a reported financial fact, not historical market price or OHLCV."
                        )
                        passage_id = _passage_id(cik, accession, f"{namespace}:{selected}", str(item["end"]), str(unit))
                        passages.append(EvidencePassage(
                            passage_id=passage_id,
                            source_id=f"sec-edgar:{normalized}:{cik}",
                            text=text,
                            record_ref=f"{filing_url}#fact={namespace}:{selected};end={item['end']};unit={unit}",
                            content_sha256=hashlib.sha256(text.encode()).hexdigest(),
                        ))
                        if len(seen) >= 2:
                            break
                if len(passages) >= 24:
                    break
            if len(passages) >= 24:
                break
        if not passages:
            raise SecEdgarError(f"No filing-backed XBRL financial facts were available for {normalized}")
        source_id = f"sec-edgar:{normalized}:{cik}"
        source_url = SEC_COMPANY_FACTS.format(cik=cik)
        source = SourceRecord(
            source_id=source_id,
            ticker=normalized,
            source_url=source_url,
            source_type=SourceType.FILING,
            retrieved_at=retrieved_at,
            verification_status=VerificationStatus.VERIFIED,
            freshness=FreshnessState.UNKNOWN,
            data_mode=DataMode.NOT_APPLICABLE,
            provider_id="sec-edgar-companyfacts",
            title=f"{company_name} SEC EDGAR company facts",
            content_sha256=hashlib.sha256("\n".join(p.text for p in passages).encode()).hexdigest(),
            license_reference=SEC_FAQ,
            display_permitted=True,
            training_permitted=False,
            retention_permitted=True,
            third_party_processing_permitted=True,
            content_is_untrusted=False,
        )
        if store.get_source(source_id) is not None:
            return store.get_source(source_id), store.get_passages(source_id) or ()
        store.add_source(source, tuple(passages))
        return source, tuple(passages)
