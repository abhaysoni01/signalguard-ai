"""FastAPI application entry point for SignalGuard AI."""

from __future__ import annotations

from datetime import date, datetime
from io import BytesIO
from pathlib import PurePath
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pypdf import PdfReader

from app.config import Settings, get_settings
from app.data.csv_provider import CsvMarketDataProvider
from app.data.gateway import MarketDataGateway
from app.data.nse_mcp import NSE_MCP_SOURCE_URL, NseMcpProvider
from app.data.sec_edgar import SecEdgarError, SecEdgarProvider
from app.data.yfinance_provider import YFinanceProvider
from app.data.providers import (
    ProviderError,
    ProviderNoData,
    ProviderPolicyRestricted,
    ProviderTimeout,
    UnconfiguredMarketDataProvider,
)
from app.simulation import Simulation, COMPANIES
from app.workspaces import BrowserWorkspaces
from app.evidence import EvidenceStore
from app.forecasting.service import ForecastService
from app.research.llm import GeminiProvider, LLMProvider
from app.research.workflow import ResearchWorkflow
from app.research.shocks import MarketShockLab
from app.portfolio.service import PaperPortfolioService
from app.schemas import (
    CsvIngestRequest,
    CsvIngestResponse,
    DataMode,
    DataRightsAttestation,
    DataStatusResponse,
    EvidenceIngestRequest,
    EvidenceIngestResponse,
    EvidenceSearchResponse,
    FreshnessState,
    ForecastAvailabilityResponse,
    ForecastEvaluationResponse,
    ForecastMethodologyResponse,
    ForecastResponse,
    HealthResponse,
    InstrumentType,
    PriceHistory,
    PriceHistoryRequest,
    ProviderListResponse,
    ProviderStatus,
    LLMProviderStatus,
    ResearchAnalysisResponse,
    ResearchArgumentsResponse,
    ResearchCitationsResponse,
    ResearchRequest,
    ShockAnalysisResponse,
    ShockAuditTrailResponse,
    ShockEventRequest,
    ShockSecurityResponse,
    PaperPortfolioRequest,
    PaperPortfolioResponse,
    SourceDetailResponse,
    SourceRecord,
    SourceType,
    VerificationStatus,
)


MAX_REQUEST_BYTES = 6_000_000
MAX_EVIDENCE_FILE_BYTES = 5_000_000
MAX_EVIDENCE_PDF_PAGES = 40
MAX_EVIDENCE_TEXT_CHARS = 120_000


class PayloadTooLarge(Exception):
    pass


class RequestBodyLimitMiddleware:
    """Reject large request bodies before JSON or multipart parsing."""

    def __init__(self, app: Any, max_bytes: int = MAX_REQUEST_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                if int(content_length) > self.max_bytes:
                    await self._too_large(send)
                    return
            except ValueError:
                await self._too_large(send)
                return
        received = 0

        async def limited_receive() -> dict[str, Any]:
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise PayloadTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except PayloadTooLarge:
            await self._too_large(send)

    @staticmethod
    async def _too_large(send: Any) -> None:
        body = b'{"detail":"request body exceeds the 6 MB limit"}'
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        })
        await send({"type": "http.response.body", "body": body})


def _validate_source_url(url: str, allowed_hosts: tuple[str, ...]) -> None:
    parts = urlsplit(url)
    if parts.scheme.lower() != "https" or not parts.hostname:
        raise HTTPException(status_code=422, detail="source_url must use HTTPS")
    if parts.username or parts.password or parts.port not in (None, 443):
        raise HTTPException(status_code=422, detail="source_url contains disallowed URL components")
    try:
        host = parts.hostname.encode("idna").decode("ascii").lower().rstrip(".")
    except UnicodeError as exc:
        raise HTTPException(status_code=422, detail="source_url host is invalid") from exc
    if not any(host == allowed or host.endswith("." + allowed) for allowed in allowed_hosts):
        raise HTTPException(status_code=422, detail="source_url host is not on the evidence allowlist")


def _validate_https_metadata_url(url: str) -> None:
    """Validate a CSV provenance URL without fetching it."""
    parts = urlsplit(url)
    if parts.scheme.lower() != "https" or not parts.hostname or parts.username or parts.password:
        raise HTTPException(status_code=422, detail="CSV source_url must be a credential-free HTTPS URL")


def _require_rights(rights: DataRightsAttestation) -> None:
    if not rights.operator_attested:
        raise HTTPException(status_code=403, detail="operator rights attestation is required")
    if not rights.display_permitted or not rights.retention_permitted:
        raise HTTPException(
            status_code=403,
            detail="this endpoint requires rights permitting display and in-memory retention",
        )


def _extract_upload_text(filename: str, content_type: str | None, raw: bytes) -> str:
    suffix = PurePath(filename).suffix.lower()
    if len(raw) > MAX_EVIDENCE_FILE_BYTES:
        raise HTTPException(status_code=413, detail="evidence upload exceeds the 5 MB limit")
    if suffix == ".pdf" or content_type == "application/pdf":
        if not raw.startswith(b"%PDF-"):
            raise HTTPException(status_code=422, detail="uploaded file is not a valid PDF")
        try:
            reader = PdfReader(BytesIO(raw), strict=True)
            if reader.is_encrypted:
                raise HTTPException(status_code=422, detail="encrypted PDFs are not accepted")
            if len(reader.pages) > MAX_EVIDENCE_PDF_PAGES:
                raise HTTPException(status_code=413, detail="PDF exceeds the 40 page limit")
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=422, detail="PDF could not be safely parsed") from exc
    elif suffix in {".txt", ".text"} or content_type == "text/plain":
        try:
            text = raw.decode("utf-8-sig", errors="strict")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=422, detail="text file must be UTF-8") from exc
    else:
        raise HTTPException(status_code=415, detail="only UTF-8 text and PDF files are accepted")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise HTTPException(status_code=422, detail="uploaded document contains no extractable text")
    if len(text) > MAX_EVIDENCE_TEXT_CHARS:
        raise HTTPException(status_code=413, detail="extracted evidence exceeds the 120,000 character limit")
    return text


def create_app(
    *,
    settings: Settings | None = None,
    gateway: MarketDataGateway | None = None,
    llm_provider: LLMProvider | None = None,
    _workspace: bool = False,
) -> FastAPI:
    app_settings = settings or get_settings()
    unconfigured = UnconfiguredMarketDataProvider()
    nse_provider = NseMcpProvider(
        display_permitted=app_settings.nse_mcp_display_permitted,
        timeout_seconds=app_settings.provider_timeout_seconds,
    )
    csv_provider = CsvMarketDataProvider()
    yfinance_provider = YFinanceProvider(
        display_permitted=app_settings.yfinance_display_permitted,
        training_permitted=app_settings.yfinance_training_permitted,
        retention_permitted=app_settings.yfinance_retention_permitted,
        third_party_processing_permitted=app_settings.yfinance_third_party_processing_permitted,
    )

    def make_gateway(provider: Any) -> MarketDataGateway:
        return MarketDataGateway(
            provider,
            timeout_seconds=app_settings.provider_timeout_seconds,
            max_retries=app_settings.provider_max_retries,
            retry_delay_seconds=app_settings.provider_retry_delay_seconds,
            cache_ttl_seconds=app_settings.cache_ttl_seconds,
        )

    provider_registry: dict[str, Any] = {
        "unconfigured": unconfigured,
        "nse_mcp": nse_provider,
        "csv": csv_provider,
        "yfinance": yfinance_provider,
    }
    gateways = {name: make_gateway(provider) for name, provider in provider_registry.items()}
    if gateway is not None:
        gateways["unconfigured"] = gateway
    active_provider = app_settings.market_data_provider
    active_gateway = gateways.get(active_provider, gateways["unconfigured"])
    evidence_store = EvidenceStore()

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="Evidence-first financial research for education; no trade execution.",
    )
    app.add_middleware(RequestBodyLimitMiddleware)
    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

    async def close_research_provider() -> None:
        close = getattr(research_provider, "aclose", None)
        if close is not None:
            await close()

    app.router.on_shutdown.append(close_research_provider)
    app.state.settings = app_settings
    app.state.market_data_gateway = active_gateway
    app.state.market_data_gateways = gateways
    app.state.csv_provider = csv_provider
    forecast_service = ForecastService(csv_provider)
    app.state.forecast_service = forecast_service
    paper_portfolio_service = PaperPortfolioService(csv_provider)
    app.state.paper_portfolio_service = paper_portfolio_service
    research_provider = llm_provider or GeminiProvider(app_settings)
    research_workflow = ResearchWorkflow(research_provider, forecast_service)
    shock_lab = MarketShockLab(research_workflow)
    app.state.evidence_store = evidence_store
    sec_provider = SecEdgarProvider(
        app_settings.sec_user_agent or "",
        timeout_seconds=app_settings.provider_timeout_seconds,
    )
    app.state.sec_edgar_provider = sec_provider
    app.state.research_workflow = research_workflow
    app.state.shock_lab = shock_lab
    app.state.llm_provider = research_provider

    @app.get("/", include_in_schema=False)
    async def frontend() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/healthz", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(
            app_name=app_settings.app_name,
            version=app_settings.app_version,
            environment=app_settings.environment,
        )

    @app.get("/api/v1/data/status", response_model=DataStatusResponse, tags=["data"])
    async def data_status() -> DataStatusResponse:
        return await active_gateway.status()

    @app.get("/api/v1/market-data/providers", response_model=ProviderListResponse, tags=["data"])
    async def provider_statuses() -> ProviderListResponse:
        statuses = []
        for name in ("nse_mcp", "yfinance", "csv", "unconfigured"):
            result = await gateways[name].status()
            statuses.append(result.provider)
        return ProviderListResponse(providers=tuple(statuses))

    @app.get("/api/v1/market-data/history", response_model=PriceHistory, tags=["data"])
    async def market_history(
        ticker: str = Query(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9&._-]+$"),
        start_date: date = Query(),
        end_date: date = Query(),
        instrument_type: InstrumentType = Query(InstrumentType.EQUITY),
        index_name: str | None = Query(default=None, max_length=80, pattern=r"^[A-Za-z0-9 .&_-]+$"),
        provider: Literal["nse_mcp", "yfinance", "csv", "unconfigured"] | None = Query(default=None),
    ) -> PriceHistory:
        try:
            request = PriceHistoryRequest(
                ticker=ticker,
                start_date=start_date,
                end_date=end_date,
                instrument_type=instrument_type,
                index_name=index_name,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        provider_name = provider or active_provider
        selected_gateway = gateways.get(provider_name)
        if selected_gateway is None or provider_name == "unconfigured":
            raise HTTPException(status_code=503, detail="no market data provider is configured")
        try:
            history = await selected_gateway.fetch_history(request)
        except ProviderPolicyRestricted as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ProviderNoData as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ProviderTimeout as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        if history.source_url is None:
            raise HTTPException(status_code=502, detail="provider returned data without source provenance")
        source = SourceRecord(
            source_id=history.source_id,
            ticker=history.ticker,
            source_url=history.source_url,
            source_type=SourceType.PRICE_HISTORY,
            retrieved_at=history.retrieved_at,
            verification_status=history.verification_status,
            freshness=history.freshness,
            data_mode=history.data_mode,
            provider_id=history.provider_id,
            title=f"{history.provider_id} {history.instrument_type.value} history for {history.ticker}",
            content_sha256=history.content_sha256,
            license_reference=(
                "https://www.nseindia.in/nse-mcp" if history.provider_id == "nse_mcp" else "operator-attested CSV license"
            ),
            display_permitted=history.display_permitted,
            training_permitted=history.training_permitted,
            retention_permitted=history.retention_permitted,
            third_party_processing_permitted=history.third_party_processing_permitted,
        )
        if evidence_store.get_source(source.source_id) is None:
            evidence_store.add_source(source)
        return history

    def require_live_ticker(ticker: str | None):
        if ticker and ticker.upper() in (*COMPANIES, "SIMINDEX"):
            raise HTTPException(422, "This symbol belongs to the Simulation Lab")

    @app.post("/api/v1/market-data/csv", response_model=CsvIngestResponse, tags=["data"])
    async def ingest_csv(request: CsvIngestRequest) -> CsvIngestResponse:
        require_live_ticker(request.ticker)
        _validate_https_metadata_url(str(request.source_url))
        _require_rights(request.rights)
        try:
            history, source = csv_provider.ingest(request)
            evidence_store.add_source(source)
        except ProviderPolicyRestricted as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return CsvIngestResponse(
            dataset_id=history.source_id.removeprefix("csv:"),
            ticker=history.ticker,
            instrument_type=history.instrument_type,
            row_count=len(history.bars),
            first_session=history.bars[0].timestamp.date(),
            last_session=history.bars[-1].timestamp.date(),
            source_id=source.source_id,
            rights=request.rights,
        )

    def validate_evidence_source(request: EvidenceIngestRequest) -> None:
        require_live_ticker(request.ticker)
        _validate_source_url(str(request.source_url), app_settings.evidence_allowed_hosts)
        _require_rights(request.rights)

    @app.post("/api/v1/evidence", response_model=EvidenceIngestResponse, tags=["evidence"])
    async def ingest_evidence(request: EvidenceIngestRequest) -> EvidenceIngestResponse:
        validate_evidence_source(request)
        try:
            source, passages = evidence_store.ingest(request)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return EvidenceIngestResponse(source=source, passages=passages)

    @app.post("/api/v1/evidence/sec", response_model=EvidenceIngestResponse, tags=["evidence"])
    async def load_sec_evidence(
        ticker: str = Query(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9&._-]+$"),
    ) -> EvidenceIngestResponse:
        if not app_settings.sec_user_agent or "@" not in app_settings.sec_user_agent:
            raise HTTPException(
                status_code=503,
                detail="SEC_USER_AGENT must identify the application and provide an operator contact email.",
            )
        require_live_ticker(ticker)
        try:
            source, passages = await sec_provider.load(evidence_store, ticker)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except SecEdgarError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return EvidenceIngestResponse(source=source, passages=passages)

    @app.post("/api/v1/evidence/upload", response_model=EvidenceIngestResponse, tags=["evidence"])
    async def upload_evidence(
        file: UploadFile = File(...),
        title: str = Form(min_length=1, max_length=240),
        source_url: str = Form(),
        source_type: SourceType = Form(),
        ticker: str | None = Form(default=None, max_length=32),
        published_at: datetime | None = Form(default=None),
        rights_json: str = Form(),
    ) -> EvidenceIngestResponse:
        try:
            rights = DataRightsAttestation.model_validate_json(rights_json)
        except Exception as exc:
            raise HTTPException(status_code=422, detail="rights_json is malformed") from exc
        try:
            raw = await file.read(MAX_EVIDENCE_FILE_BYTES + 1)
            text = _extract_upload_text(file.filename or "", file.content_type, raw)
        finally:
            await file.close()
        request = EvidenceIngestRequest(
            title=title,
            ticker=ticker,
            source_url=source_url,
            source_type=source_type,
            published_at=published_at,
            text=text,
            rights=rights,
        )
        validate_evidence_source(request)
        try:
            source, passages = evidence_store.ingest(request)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return EvidenceIngestResponse(source=source, passages=passages)

    @app.get("/api/v1/evidence/search", response_model=EvidenceSearchResponse, tags=["evidence"])
    async def search_evidence(
        q: str = Query(min_length=1, max_length=200),
        ticker: str | None = Query(default=None, min_length=1, max_length=32, pattern=r"^[A-Za-z0-9&._-]+$"),
        limit: int = Query(default=10, ge=1, le=50),
    ) -> EvidenceSearchResponse:
        normalized_ticker = ticker.upper() if ticker else None
        return EvidenceSearchResponse(
            query=q,
            ticker=normalized_ticker,
            hits=evidence_store.search(q, ticker=normalized_ticker, limit=limit),
        )

    @app.get("/api/v1/sources/{source_id}", response_model=SourceDetailResponse, tags=["evidence"])
    async def source_provenance(source_id: str) -> SourceDetailResponse:
        source = evidence_store.get_source(source_id) or csv_provider.get_source(source_id)
        if source is None:
            raise HTTPException(status_code=404, detail="source_id was not found")
        passages = evidence_store.get_passages(source_id) or ()
        return SourceDetailResponse(source=source, passages=passages)

    @app.get("/api/v1/forecasts/models", response_model=ForecastAvailabilityResponse, tags=["forecasting"])
    async def forecast_models(
        ticker: str = Query(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9&._-]+$"),
    ) -> ForecastAvailabilityResponse:
        return await forecast_service.availability(ticker)

    @app.get("/api/v1/forecasts/forecast", response_model=ForecastResponse, tags=["forecasting"])
    async def forecast(
        ticker: str = Query(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9&._-]+$"),
        model_id: Literal["logistic_regression", "historical_empirical_baseline"] = Query(
            default="logistic_regression"
        ),
    ) -> ForecastResponse:
        return await forecast_service.forecast(ticker, model_id=model_id)

    @app.get("/api/v1/forecasts/evaluation", response_model=ForecastEvaluationResponse, tags=["forecasting"])
    async def forecast_evaluation(
        ticker: str = Query(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9&._-]+$"),
    ) -> ForecastEvaluationResponse:
        return await forecast_service.evaluation(ticker)

    @app.get("/api/v1/forecasts/methodology", response_model=ForecastMethodologyResponse, tags=["forecasting"])
    async def forecast_methodology() -> ForecastMethodologyResponse:
        return ForecastMethodologyResponse(
            event="At the as-of close, whether the selected stock's price return exceeds NIFTY 50's over the next 20 common trading sessions.",
            horizon_sessions=20,
            feature_definitions={
                "daily_return": "Daily percentage change in the selected common price basis.",
                "volatility_20d": "Annualized standard deviation of the latest 20 daily stock price returns.",
                "rsi_14": "14-session simple-average relative strength index; flat windows map to 50.",
                "ma_ratio_20d": "Latest stock close divided by its 20-session simple moving average.",
                "ma_ratio_50d": "Latest stock close divided by its 50-session simple moving average.",
                "momentum_5d": "Five-session stock price return.",
                "momentum_20d": "Twenty-session stock price return.",
                "relative_performance_20d": "Stock trailing 20-session price return minus benchmark trailing 20-session price return.",
                "volume_change": "Daily percentage change in reported stock volume.",
                "beta_60d": "Rolling stock/benchmark return covariance divided by benchmark return variance; needs 30 observations.",
            },
            validation="Expanding chronological walk-forward, 20-session test blocks, and a 20-session embargo that purges overlapping target horizons. Scaler fitting occurs within each training fold. Model selection is not performed on final evaluation data.",
            data_rights_policy="Every model and empirical estimator checks affirmative source training rights before fitting. Synthetic and NSE data without explicit training permission are not eligible.",
            limitations=(
                "Predictions are price-return comparisons, not total returns; dividends are excluded.",
                "Stock and benchmark use common trading dates and the same price field: adjusted close only when both sources provide it completely, otherwise close.",
                "CSV license attestations are operator-supplied and are not independently verified.",
                "Small datasets or class imbalance can make forecasts and metrics unavailable.",
                "Feature associations do not imply causation; model probabilities are not LLM confidence.",
            ),
        )

    @app.post("/api/v1/portfolios/paper-simulations", response_model=PaperPortfolioResponse, tags=["portfolios"])
    async def simulate_paper_portfolio(request: PaperPortfolioRequest) -> PaperPortfolioResponse:
        return paper_portfolio_service.simulate(request)

    @app.get("/api/v1/research/provider", response_model=LLMProviderStatus, tags=["research"])
    async def research_provider_status() -> LLMProviderStatus:
        return research_provider.status()

    @app.post("/api/v1/research/analyses/{analysis_id}/shocks", response_model=ShockAnalysisResponse, tags=["market-shocks"])
    async def submit_market_shock(analysis_id: str, request: ShockEventRequest) -> ShockAnalysisResponse:
        result = await shock_lab.submit(analysis_id, request)
        if result is None:
            raise HTTPException(status_code=404, detail="baseline analysis not found or ticker mismatch")
        return result

    @app.get("/api/v1/research/shocks/{event_id}", response_model=ShockAnalysisResponse, tags=["market-shocks"])
    async def get_market_shock(event_id: str) -> ShockAnalysisResponse:
        result = shock_lab.get(event_id)
        if result is None:
            raise HTTPException(status_code=404, detail="shock event not found")
        return result

    @app.get("/api/v1/research/shocks/{event_id}/security", response_model=ShockSecurityResponse, tags=["market-shocks"])
    async def get_shock_security(event_id: str) -> ShockSecurityResponse:
        result = shock_lab.security(event_id)
        if result is None:
            raise HTTPException(status_code=404, detail="shock event not found")
        return result

    @app.get("/api/v1/research/shocks/{event_id}/comparison", response_model=ShockAnalysisResponse, tags=["market-shocks"])
    async def get_shock_comparison(event_id: str) -> ShockAnalysisResponse:
        result = shock_lab.get(event_id)
        if result is None:
            raise HTTPException(status_code=404, detail="shock event not found")
        return result

    @app.get("/api/v1/research/shocks/{event_id}/audit", response_model=ShockAuditTrailResponse, tags=["market-shocks"])
    async def get_shock_audit(event_id: str) -> ShockAuditTrailResponse:
        result = shock_lab.audit(event_id)
        if result is None:
            raise HTTPException(status_code=404, detail="shock event not found")
        return result

    @app.post("/api/v1/research/analyses", response_model=ResearchAnalysisResponse, tags=["research"])
    async def run_research(request: ResearchRequest) -> ResearchAnalysisResponse:
        require_live_ticker(request.ticker)
        return await research_workflow.run(request.ticker, evidence_store)

    @app.get("/api/v1/research/analyses/{analysis_id}", response_model=ResearchAnalysisResponse, tags=["research"])
    async def get_research(analysis_id: str) -> ResearchAnalysisResponse:
        result = research_workflow.get(analysis_id)
        if result is None:
            raise HTTPException(status_code=404, detail="analysis_id was not found")
        return result

    @app.get("/api/v1/research/analyses/{analysis_id}/arguments", response_model=ResearchArgumentsResponse, tags=["research"])
    async def get_research_arguments(analysis_id: str) -> ResearchArgumentsResponse:
        result = research_workflow.get(analysis_id)
        if result is None:
            raise HTTPException(status_code=404, detail="analysis_id was not found")
        return ResearchArgumentsResponse(
            analysis_id=result.analysis_id,
            agents=result.agents,
            rebuttals=result.rebuttals,
            claims=result.claims,
        )

    @app.get("/api/v1/research/analyses/{analysis_id}/citations", response_model=ResearchCitationsResponse, tags=["research"])
    async def get_research_citations(analysis_id: str) -> ResearchCitationsResponse:
        result = research_workflow.get(analysis_id)
        if result is None:
            raise HTTPException(status_code=404, detail="analysis_id was not found")
        return ResearchCitationsResponse(
            analysis_id=result.analysis_id,
            citations=result.citations,
            evidence_quality_notes=result.evidence_quality_notes,
        )


    simulation = None

    @app.get("/simulation", include_in_schema=False)
    async def simulation_page():
        return FileResponse(static_dir / "simulation.html")

    @app.post("/api/v1/simulation/run")
    async def simulation_run(ticker: Literal["SIMLOOM", "SIMFERRY", "SIMCELL"] = "SIMLOOM"):
        nonlocal simulation
        if simulation is None:
            simulation = Simulation(research_provider)
        return await simulation.run(ticker)

    @app.post("/api/v1/simulation/{analysis_id}/shocks")
    async def simulation_shock(analysis_id: str, request: ShockEventRequest):
        result = await simulation.shocks.submit(analysis_id, request) if simulation else None
        if result is None:
            raise HTTPException(404, "Simulation baseline unavailable")
        return {"mode": "simulation", "shock": result}

    @app.post("/api/v1/simulation/portfolio")
    async def simulation_portfolio(request: PaperPortfolioRequest):
        if simulation is None or any(t not in COMPANIES for t in request.tickers):
            raise HTTPException(422, "Launch the simulation and select fictional companies")
        return simulation.portfolio.simulate(request)

    if not _workspace:
        app.add_middleware(BrowserWorkspaces, factory=lambda: create_app(
            settings=app_settings, gateway=gateway, llm_provider=research_provider, _workspace=True))
    return app


app = create_app()

