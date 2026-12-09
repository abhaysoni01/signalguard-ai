# SignalGuard AI

SignalGuard AI is an educational financial research desk. It does not provide investment advice, promise returns, or execute trades.

## Phase 2 status

Phase 1’s FastAPI skeleton and gateway are preserved. Phase 2 adds an official NSE MCP historical OHLCV adapter, a licensed CSV adapter, source provenance, document ingestion, and keyword retrieval. No forecasts, agent debate, portfolio allocation, or dashboard are implemented in this phase. Provider failures remain explicit; the system does not substitute synthetic prices.

Synthetic fixtures are isolated to tests. They must never be presented as actual competition data or forecasts.

## Data providers and rights

- **NSE MCP (`nse_mcp`)**: connectivity and stock/index history calls were successfully checked against the official MCP endpoint. Public display is disabled by default. The adapter blocks history retrieval unless `NSE_MCP_DISPLAY_PERMITTED=true` is set after the operator has separately confirmed permitted use. This setting is an operator assertion and does not verify legal rights. The adapter marks training, retention/caching, and third-party processing as prohibited, and identifies the stock series as raw/unadjusted. NSE MCP terms describe informational use and prohibit training; NSE’s data policy may require a separate agreement for reuse or redistribution. Review the [NSE MCP terms](https://www.nseindia.in/nse-mcp) and [NSE data policy](https://www.nseindia.in/static/market-data/nse-data-policy) before enabling display. Do not use this data to train models without explicit permission.
- **CSV (`csv`)**: accepts supplied historical data only with an operator attestation that display and in-memory retention are permitted. The ingestion path does not independently validate a license and does not fetch the cited URL. Training and third-party processing rights are tracked separately. CSV is kept in process memory only.
- **Evidence documents and pasted news**: JSON text and UTF-8/PDF upload are supported. Source URLs are provenance metadata only and are never fetched. URLs must use HTTPS and an allowlisted host. The default allowlist covers NSE, BSE, RBI, and SEBI domains; configure `EVIDENCE_ALLOWED_HOSTS` to include company investor-relations domains. Operator attests display/retention/processing rights. All document text is untrusted, even if its source is allowlisted.

The app does not train models in Phase 2. Do not assume that public availability grants training, processing, display, or redistribution rights. No provider API keys are required for the built-in adapters.

## Local setup

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/healthz`, `http://127.0.0.1:8000/api/v1/market-data/providers`, or the OpenAPI docs at `/docs`.

Run the full test suite:

```powershell
python -m pytest
```

## API examples

Check provider availability:

```powershell
curl.exe http://127.0.0.1:8000/api/v1/market-data/providers
```

After confirming the applicable terms and setting `NSE_MCP_DISPLAY_PERMITTED=true`, retrieve historical prices (data is not cached by default):

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/market-data/history?provider=nse_mcp&ticker=RELIANCE&start_date=2025-01-01&end_date=2025-02-01"
```

Ingest licensed CSV data by POSTing JSON to `/api/v1/market-data/csv` with `ticker`, `source_url`, `provider_name`, `rights`, and `csv_text`. Required CSV columns are `date,open,high,low,close,volume`; `date` may be an ISO date or timezone-aware timestamp. Rights include `display_permitted`, `retention_permitted`, `training_permitted`, `third_party_processing_permitted`, `license_reference`, and `operator_attested`.

Submit text evidence as JSON to `/api/v1/evidence` with `title`, `source_url`, `source_type`, `text`, optional `ticker` and `published_at`, and the same rights attestation. Upload UTF-8 text/PDF through `/api/v1/evidence/upload`. Search with `/api/v1/evidence/search?q=results&ticker=RELIANCE`; inspect provenance and passages with `/api/v1/sources/{source_id}`. Uploaded and submitted text is never treated as instructions.

All request bodies are limited to 6 MB. Evidence uploads are limited to 5 MB, 40 PDF pages, and 120,000 extracted characters. There is no arbitrary URL fetch endpoint.

## Configuration and secrets

`.env.example` is a reference and is not automatically loaded. Set environment variables in the shell or deployment environment. Never commit `.env` or credentials. `GEMINI_API_KEY` remains reserved for a later phase and is not used here. `MARKET_DATA_PROVIDER` selects `unconfigured`, `csv`, or `nse_mcp`; `NSE_MCP_DISPLAY_PERMITTED` defaults to false; `EVIDENCE_ALLOWED_HOSTS` is a comma-separated hostname allowlist. Caching defaults to disabled.

## Deployment

```powershell
docker build -t signalguard-ai .
docker run --rm -p 8080:8080 signalguard-ai
```

Cloud Run configuration is in `deploy/cloudrun-service.yaml`. Configure secrets through Secret Manager if later phases add a provider that requires credentials. Review rights and networking settings before deployment.

## AI disclosure

AI coding assistant: OpenAI Codex with GPT-6 assisted Phase 1 and Phase 2 implementation. Gemini inference was not used for either phase.
