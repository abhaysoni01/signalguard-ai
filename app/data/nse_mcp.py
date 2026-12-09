"""Small, fixed-endpoint Streamable HTTP client for the official NSE MCP."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, time, timedelta, timezone
from itertools import count
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from app.data.providers import (
    MarketDataProvider,
    ProviderError,
    ProviderNoData,
    ProviderPolicyRestricted,
    ProviderTimeout,
)
from app.schemas import (
    DataMode,
    FreshnessState,
    InstrumentType,
    PriceBar,
    PriceHistory,
    PriceHistoryRequest,
    ProviderStatus,
    VerificationStatus,
)


NSE_BHAVCOPY_MCP_URL = "https://mcp.nseindia.in/bhavcopy/cm/mcp"
NSE_MCP_SOURCE_URL = "https://www.nseindia.in/nse-mcp"
NSE_TIMEZONE = ZoneInfo("Asia/Kolkata")
MAX_RESPONSE_BYTES = 2_000_000
MAX_LOOKBACK_DAYS = 5 * 366


def _subtract_months(value: date, months: int) -> date:
    month_index = value.year * 12 + value.month - 1 - months
    year, month_zero = divmod(month_index, 12)
    month = month_zero + 1
    # Keep the day within the destination month.
    next_month = date(year + (month == 12), 1 if month == 12 else month + 1, 1)
    last_day = (next_month - timedelta(days=1)).day
    return date(year, month, min(value.day, last_day))


class NseMcpProvider(MarketDataProvider):
    """NSE official Bhavcopy EOD provider; raw stock history is unadjusted."""

    provider_id = "nse_mcp"

    def __init__(
        self,
        *,
        display_permitted: bool = False,
        timeout_seconds: float = 8.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.display_permitted = display_permitted
        self.timeout_seconds = timeout_seconds
        self.transport = transport
        self._request_ids = count(1)

    async def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "jsonrpc": "2.0",
            "id": next(self._request_ids),
            "method": method,
            "params": params,
        }
        headers = {
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                follow_redirects=False,
                transport=self.transport,
            ) as client:
                response = await client.post(
                    NSE_BHAVCOPY_MCP_URL, json=payload, headers=headers
                )
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("NSE MCP request timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"NSE MCP connection failed ({type(exc).__name__})") from exc

        if len(response.content) > MAX_RESPONSE_BYTES:
            raise ProviderError("NSE MCP response exceeded the configured size limit")
        if response.status_code < 200 or response.status_code >= 300:
            raise ProviderError(f"NSE MCP returned HTTP {response.status_code}")
        try:
            if "text/event-stream" in response.headers.get("content-type", ""):
                data_lines = [
                    line[5:].strip()
                    for line in response.text.splitlines()
                    if line.startswith("data:") and line[5:].strip()
                ]
                if not data_lines:
                    raise ValueError("missing SSE data")
                body = json.loads(data_lines[-1])
            else:
                body = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise ProviderError("NSE MCP returned malformed JSON-RPC data") from exc
        if not isinstance(body, dict) or body.get("error"):
            raise ProviderError("NSE MCP returned a JSON-RPC error")
        result = body.get("result")
        if not isinstance(result, dict):
            raise ProviderError("NSE MCP response did not contain a result object")
        return result

    async def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = await self._rpc(
            "tools/call", {"name": name, "arguments": arguments}
        )
        if result.get("isError"):
            raise ProviderError(f"NSE MCP tool '{name}' reported an error")
        content = result.get("content")
        if not isinstance(content, list):
            raise ProviderError(f"NSE MCP tool '{name}' returned no content")
        text_block = next(
            (block.get("text") for block in content if isinstance(block, dict) and block.get("type") == "text"),
            None,
        )
        if not isinstance(text_block, str):
            raise ProviderError(f"NSE MCP tool '{name}' returned no text result")
        try:
            parsed = json.loads(text_block)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"NSE MCP tool '{name}' returned malformed data") from exc
        if not isinstance(parsed, dict) or parsed.get("error"):
            raise ProviderError(f"NSE MCP tool '{name}' returned a data error")
        return parsed

    async def status(self) -> ProviderStatus:
        try:
            result = await self._rpc(
                "initialize",
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "SignalGuard-AI", "version": "0.2.0"},
                },
            )
            server = result.get("serverInfo") or {}
            return ProviderStatus(
                provider_id=self.provider_id,
                configured=True,
                available=self.display_permitted,
                connected=True,
                data_mode=DataMode.HISTORICAL,
                freshness=FreshnessState.UNKNOWN,
                display_permitted=self.display_permitted,
                training_permitted=False,
                retention_permitted=False,
                third_party_processing_permitted=False,
                detail=(
                    f"Connected to {server.get('name', 'NSE MCP')} ({server.get('version', 'unknown')}); "
                    "daily prices are raw/unadjusted; training and retention are disabled. "
                    + (
                        "Display use is enabled by operator configuration only; this setting does not verify legal rights."
                        if self.display_permitted
                        else "Display is blocked until permitted by the applicable NSE terms."
                    )
                ),
            )
        except ProviderError as exc:
            return ProviderStatus(
                provider_id=self.provider_id,
                configured=True,
                available=False,
                connected=False,
                data_mode=DataMode.UNAVAILABLE,
                freshness=FreshnessState.UNAVAILABLE,
                display_permitted=self.display_permitted,
                training_permitted=False,
                retention_permitted=False,
                third_party_processing_permitted=False,
                detail=str(exc),
            )

    async def fetch_history(self, request: PriceHistoryRequest) -> PriceHistory:
        if not self.display_permitted:
            raise ProviderPolicyRestricted(
                "NSE MCP display is disabled; confirm the applicable terms before enabling it"
            )
        if (request.end_date - request.start_date).days > MAX_LOOKBACK_DAYS:
            raise ProviderError("NSE MCP history is limited to a five-year lookback")

        chunk_months = 12 if request.instrument_type == InstrumentType.INDEX else 3
        tool_name = (
            "get_index_history"
            if request.instrument_type == InstrumentType.INDEX
            else "get_stock_history"
        )
        collected: dict[date, dict[str, Any]] = {}
        chunk_end = request.end_date
        chunks = 0
        while chunk_end >= request.start_date:
            chunks += 1
            if chunks > 21:
                raise ProviderError("NSE MCP history request exceeded the chunk limit")
            args: dict[str, Any] = {
                "months": chunk_months,
                "endDate": chunk_end.isoformat(),
            }
            if request.instrument_type == InstrumentType.INDEX:
                args["indexName"] = request.index_name
            else:
                args["symbol"] = request.ticker
            result = await self._call_tool(tool_name, args)
            rows = result.get("data")
            if not isinstance(rows, list):
                raise ProviderError("NSE MCP history result did not include a data list")
            for row in rows:
                if not isinstance(row, dict):
                    raise ProviderError("NSE MCP returned a malformed price row")
                raw_date = row.get("date")
                try:
                    row_date = date.fromisoformat(str(raw_date))
                except ValueError as exc:
                    raise ProviderError("NSE MCP returned an invalid trading date") from exc
                if request.start_date <= row_date <= request.end_date:
                    collected[row_date] = row
            returned_start = result.get("from_date")
            try:
                next_end = date.fromisoformat(str(returned_start)) - timedelta(days=1)
            except (TypeError, ValueError):
                next_end = _subtract_months(chunk_end, chunk_months)
            if next_end >= chunk_end:
                raise ProviderError("NSE MCP history pagination did not move backwards")
            chunk_end = next_end

        if not collected:
            raise ProviderNoData("NSE MCP returned no rows for the requested date range")

        bars = tuple(self._parse_bar(row, row_date) for row_date, row in sorted(collected.items()))
        retrieved_at = datetime.now(timezone.utc)
        latest_date = max(collected)
        freshness = (
            FreshnessState.FRESH
            if (datetime.now(NSE_TIMEZONE).date() - latest_date).days <= 4
            else FreshnessState.STALE
        )
        canonical = json.dumps(
            [bar.model_dump(mode="json") for bar in bars],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        instrument_name = request.index_name if request.instrument_type == InstrumentType.INDEX else request.ticker
        return PriceHistory(
            ticker=request.ticker,
            benchmark=instrument_name if request.instrument_type == InstrumentType.INDEX else None,
            instrument_type=request.instrument_type,
            provider_id=self.provider_id,
            source_id=f"nse-mcp:{hashlib.sha256(canonical).hexdigest()[:24]}",
            source_url=NSE_MCP_SOURCE_URL,
            content_sha256=hashlib.sha256(canonical).hexdigest(),
            retrieved_at=retrieved_at,
            data_mode=DataMode.HISTORICAL,
            freshness=freshness,
            adjustment_note="NSE Bhavcopy stock OHLC is raw and unadjusted for splits or bonus issues.",
            verification_status=VerificationStatus.VERIFIED,
            display_permitted=True,
            training_permitted=False,
            retention_permitted=False,
            third_party_processing_permitted=False,
            bars=bars,
        )

    @staticmethod
    def _parse_bar(row: dict[str, Any], row_date: date) -> PriceBar:
        def number(name: str) -> float:
            value = row.get(name)
            if value is None or value == "":
                raise ProviderError(f"NSE MCP price row is missing '{name}'")
            try:
                return float(value)
            except (TypeError, ValueError) as exc:
                raise ProviderError(f"NSE MCP price row has invalid '{name}'") from exc

        raw_volume = row.get("volume")
        if raw_volume is None or raw_volume == "":
            raise ProviderError("NSE MCP price row is missing 'volume'")
        try:
            volume = int(raw_volume)
        except (TypeError, ValueError) as exc:
            raise ProviderError("NSE MCP price row has invalid 'volume'") from exc
        try:
            return PriceBar(
                timestamp=datetime.combine(row_date, time(15, 30), tzinfo=NSE_TIMEZONE),
                open=number("open"),
                high=number("high"),
                low=number("low"),
                close=number("close"),
                volume=volume,
            )
        except ValueError as exc:
            raise ProviderError(f"NSE MCP returned an invalid OHLCV record: {exc}") from exc
