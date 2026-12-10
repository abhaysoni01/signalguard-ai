# SignalGuard AI

## Judge quick start

1. Start one worker with `python -m uvicorn app.main:app --port 8000`. Configure the server's existing Gemini key and model in the ignored local environment file.
2. Open http://127.0.0.1:8000/ and choose **Launch Simulation**. This starts a real Gemini committee on Loomvale Textiles. The other fictional companies are Quillwake Ferries and Emberglass Batteries. The 380 weekday sessions ending December 31, 2025, the Fictional Lab Index and all financial records are generated locally.
3. Inspect the simulated 20-session forecast, walk-forward metrics, individual arguments, cited passages, Judge thesis and audit status. Gemini outputs can vary. Missing credentials, quota exhaustion or malformed responses leave the actual stages unavailable or partial.
4. Choose the adverse announcement to challenge the thesis against the fictional carrier log and depot register. The fraud rumor is quarantined. The simulation rejects embedded prompt instructions. Compare both theses and inspect the audit ID and reason codes. Arbitrary event text submitted here may be sent to Gemini if accepted. Use fictional material only.
5. Change the position cap, annual risk target or hypothetical decline to explore paper allocations and cash. The position slider starts at 25% and allows up to 35%; the server ceiling is 35% per position and 25% estimated annual volatility. These are demo policy choices. Realized losses can exceed historical estimates.

**Live Research** opens a separate evidence store, CSV provider, forecast service, committee cache and shock history. For the licensed CSV path see Phase 7A below. Use the same browser session for uploads and research. PowerShell clients must reuse the same WebRequestSession for all API calls. A separate browser profile gets a different workspace.

Use **Load Financial Evidence** to retrieve official SEC companyfacts for HDFC Bank (`HDFCBANK`, CIK 0001144967), Infosys (`INFY`, CIK 0001067491), or Wipro (`WIT`, CIK 0001123799). Facts retain the XBRL concept, reporting end date, unit, filing date/form/accession, and a filing index reference. These are reported financial disclosures, never market prices or OHLCV. Configure `SEC_USER_AGENT` with the application name and a real operator contact email before enabling SEC requests; requests use the fixed official `data.sec.gov` companyfacts endpoint and are paced below SEC's 10 requests/second ceiling. Public EDGAR content is permitted for reuse under the [SEC Webmaster FAQ](https://www.sec.gov/about/webmaster-frequently-asked-questions). Display, temporary in-memory retention and evidence processing are enabled; model training remains disabled. Facts are issuer-reported and are not independently audited by this application.

### Operation and limits

Anonymous workspaces use random HttpOnly, SameSite=Strict cookies (Secure on HTTPS). One process admits 16 workspaces, expires idle handles after 30 minutes and limits each workspace to 12 POSTs per minute. One research or shock call can run per workspace, up to three concurrently per process. Each live workspace accepts up to 12 price files and 25,000 total bars. The Gemini provider and its pacing and daily budget are shared. The app keeps data in memory. Restarting clears sessions and the process-local quota counter; simulation prices and evidence rebuild from fixed inputs. Persistent quota accounting, authenticated admission and shared storage are required for a public multi-worker service. The browser runs in a single workspace across its tabs.

The original records marked verified **inside the scenario** are authored fictional exhibits. Shock corroboration compares source provenance, text overlap and numeric support; it cannot certify truth. Synthetic metrics describe this fixed scenario. The [MoSPI CPI catalog](https://data.gov.in/catalog/all-india-consumer-price-index-ruralurban-0) and [GODL-India](https://data.gov.in/Godl) identify a macro research path with attribution and resource-specific exclusions. [RBI's policy](https://www.rbi.org.in/Scripts/Disclaimer.aspx) addresses accurate reproduction with acknowledgement. No RBI publication was added to the Gemini packet.

Use `python scripts/simulation_smoke.py` for the live fictional committee and shock check, or `python -m pytest` for offline regressions.


SignalGuard AI is an educational financial research desk. It does not provide investment advice, promise returns, or execute trades.

## Implemented phases

SignalGuard AI is an educational financial research desk that helps users inspect the evidence behind a company thesis, compare opposing analyst perspectives, and keep quantitative signals distinct from narrative claims. Provider failures remain explicit; real-market prices are never substituted with synthetic prices.

Synthetic fixtures are isolated to tests. They must never be presented as actual competition data or forecasts.

## Project overview

Financial research can be distorted by unsupported claims, stale facts, fabricated sources, and unexamined assumptions. SignalGuard organizes source passages with provenance, separates qualitative debate from quantitative estimates, screens shock inputs for manipulation, and makes uncertainty visible. It is a research demonstration, not an investment recommendation system.

### Core features

- Live Research workspace for permitted filings and submitted evidence, with Bull, Bear and Risk agents, rebuttals, an independent Judge, and citation audit.
- SEC EDGAR XBRL financial facts for HDFC Bank, Infosys and Wipro, with reporting dates, units, accession IDs and original filing references.
- Rights-gated NSE MCP and Yahoo history retrieval; licensed CSV remains the quantitative training and portfolio path.
- Historical empirical baseline, logistic regression and walk-forward evaluation only when data rights and data-quality requirements are met.
- Market Shock Lab with quarantine/rejection checks, baseline preservation and audit records.
- Separate Simulation Lab with synthetic companies and prices, committee workflow, adversarial shocks, and paper allocations.
- Process-local anonymous workspaces, request limits, bounded Gemini pacing and no trade execution.

### Architecture and technology

FastAPI serves the API and static Modernist Lab interface. Pydantic validates requests and provenance. Market data providers implement a shared gateway; the licensed CSV adapter feeds pandas/NumPy feature engineering and scikit-learn models. Gemini powers sequential research agents through the Google GenAI SDK. Evidence, provider status, paper portfolio and simulation state stay process-local and are cleared on restart. Run one worker: rate limits, workspaces and in-memory evidence are not shared across processes.

### Installation and deployment

Use Python 3.11 or newer. Install dependencies with `python -m pip install -r requirements.txt`, configure `GEMINI_API_KEY` and `GEMINI_MODEL` in a local ignored `.env` or secret manager, then run `python -m uvicorn app.main:app --port 8000`. The app listens on `0.0.0.0` and uses `PORT` when launched in a container. The Dockerfile starts one Uvicorn worker. Render should use one instance/worker for process-local isolation and provider budgets. Never commit `.env`, credentials or provider downloads.

For SEC automated access, set `SEC_USER_AGENT` to an identifying application string plus an operator contact email; do not use a placeholder. For NSE or Yahoo, configure only separately permitted capabilities. The Yahoo capability variables are `YFINANCE_DISPLAY_PERMITTED`, `YFINANCE_TRAINING_PERMITTED`, `YFINANCE_RETENTION_PERMITTED`, and `YFINANCE_THIRD_PARTY_PROCESSING_PERMITTED`; all default to false. These settings are operator assertions, not legal determinations. SEC public facts can be displayed and processed in memory with training disabled, but the SEC user-agent configuration is required.

### Judge quick start

1. Open `/` and choose **Launch Simulation** for the reliable full demonstration. Simulation Lab is separate from real-company research and labels its companies and prices as fictional.
2. Run the committee on SIMLOOM. Review its synthetic forecast, source passages, three agents, rebuttals, Judge and citation audit.
3. In Market Shock Lab, use the supported adverse event, unsupported fraud rumor and prompt-injection examples. Confirm the first is handled according to corroboration, the rumor is quarantined, and injection is rejected. Try a custom fictional event.
4. Calculate simulated paper portfolio weights, cash and hypothetical stress. No trades occur.
5. For Live Research, select a supported company, use **Load Financial Evidence**, inspect exact SEC facts and filing references, then run research. Market forecasts and portfolios remain unavailable until eligible, licensed historical company and NIFTY 50 series are loaded.

### Data sources, limitations and disclosure

Official SEC EDGAR companyfacts are used for structured issuer-reported disclosures. NSE MCP is an official historical daily data endpoint, but display and training are restricted in this deployment; do not enable its display without applicable permission. Yahoo history/corporate actions remain behind explicit operator capability flags and no fetched data is presumed redistributable. The default deployment configuration therefore may retrieve zero market rows. The CSV importer requires an operator attestation; it does not validate a license or fetch the cited URL. Forecasts are suppressed unless both aligned series permit training and display. Simulation Lab prices and companies are synthetic fixtures and must never be described as real-market evidence. Data coverage, corporate-action semantics and issuer-reported financial facts can have limitations.

AI coding assistant: OpenAI Codex assisted with implementation and verification. Gemini is the replaceable inference provider used by the application. SignalGuard AI is for educational research only, is not investment advice, makes no promise of returns and executes no trades.

### Final verification commands

Run `python -m pytest`, `python -m compileall -q app scripts`, `node --check app/static/assets/app.js`, `git diff --check`, and `python scripts/market_data_diagnostics.py`. The provider diagnostic reports real row counts only when access rights permit fetching. `python scripts/simulation_smoke.py` runs a live Gemini-backed fictional demonstration and consumes configured Gemini request quota.

## Data providers and rights

- **NSE MCP (`nse_mcp`)**: connectivity and stock/index history calls were successfully checked against the official MCP endpoint. Public display is disabled by default. The adapter blocks history retrieval unless `NSE_MCP_DISPLAY_PERMITTED=true` is set after the operator has separately confirmed permitted use. This setting is an operator assertion and does not verify legal rights. The adapter marks training, retention/caching, and third-party processing as prohibited, and identifies the stock series as raw/unadjusted. NSE MCP terms describe informational use and prohibit training; NSE’s data policy may require a separate agreement for reuse or redistribution. Review the [NSE MCP terms](https://www.nseindia.in/nse-mcp) and [NSE data policy](https://www.nseindia.in/static/market-data/nse-data-policy) before enabling display. Do not use this data to train models without explicit permission.
- **CSV (`csv`)**: accepts supplied historical data only with an operator attestation that display and in-memory retention are permitted. The ingestion path does not independently validate a license and does not fetch the cited URL. Training and third-party processing rights are tracked separately. CSV is kept in process memory only.
- **Evidence documents and pasted news**: JSON text and UTF-8/PDF upload are supported. Source URLs are provenance metadata only and are never fetched. URLs must use HTTPS and an allowlisted host. The default allowlist covers NSE, BSE, RBI, and SEBI domains; configure `EVIDENCE_ALLOWED_HOSTS` to include company investor-relations domains. Operator attests display/retention/processing rights. All document text is untrusted, even if its source is allowlisted.

No research model training occurs in Phase 4. Do not assume public availability grants training, processing, display, or redistribution rights. Built-in market data adapters do not require API keys.

### Forecasting and training eligibility

Forecasts are available only when both the selected stock and `NIFTY50` index CSV records are loaded, the operator explicitly attests to display and training rights for both, both histories are historical (not synthetic), and there are enough aligned observations and both target classes. CSV rights are not independently verified. NSE MCP records always declare `training_permitted=false` and cannot be used by the forecasting engine. If eligible historical data is missing, the API returns `status=unavailable` and a null probability. No competition forecast or model performance is reported until eligible official data is supplied.

The event is whether the selected stock's price return exceeds NIFTY 50's over the next 20 common trading sessions. Returns use adjusted close only when both histories provide it for all common dates; otherwise both use close. These are price returns, not total returns, and exclude dividends. Features include daily return, 20-session annualized rolling volatility, 14-session RSI, 20/50-session moving-average ratios, 5/20-session momentum, 20-session relative performance, volume change, and rolling beta when enough observations exist.

The primary trained model is standardized logistic regression. A historical empirical frequency baseline is available as a comparator. Each estimator checks training permission before fitting. The logistic scaler is inside the fitted pipeline, so each walk-forward fold fits preprocessing on training observations only. Evaluation uses expanding chronological folds, 20-session test blocks, and a 20-session embargo to purge overlapping target horizons. It reports Brier score, log loss, directional accuracy, and expected calibration error only when at least 30 out-of-sample observations exist. The model is fixed in advance; evaluation results are not used to select it. Fitted models and evaluation outputs are cached in process by source fingerprint so requests do not repeatedly fit the same dataset.

Logistic feature contributions are standardized coefficient contributions to the model logit. They are descriptive associations and do not establish causation. The quantitative probability field is separate from LLM confidence; Phase 3 does not call an LLM. Neural networks are not implemented and TensorFlow/PyTorch are not dependencies.

Forecast endpoints:

- `GET /api/v1/forecasts/models?ticker=RELIANCE` — model availability and training eligibility.
- `GET /api/v1/forecasts/forecast?ticker=RELIANCE&model_id=logistic_regression` — structured 20-session forecast or explicit unavailability.
- `GET /api/v1/forecasts/evaluation?ticker=RELIANCE` — actual walk-forward metrics when eligible; otherwise metric values are absent.
- `GET /api/v1/forecasts/methodology` — event, feature definitions, validation and limitations.
- `POST /api/v1/portfolios/paper-simulations` — produce bounded, long-only educational weights from historical CSV volatility/covariance; unavailable data yields no allocations and no trades are executed.

To make these endpoints eligible, ingest permitted stock and benchmark CSV files through `POST /api/v1/market-data/csv`. Use `ticker=RELIANCE` with `instrument_type=equity`, and `ticker=NIFTY50` with `instrument_type=index`. Both rights records must affirm display, in-memory retention, and training permission. The API's standard `/docs` page shows the request schemas.

### Multi-agent research

`POST /api/v1/research/analyses` accepts a ticker and retrieves bounded evidence from the existing store. Bull, Bear, and Risk analyses run sequentially to respect provider pacing. The backend assigns role-specific claim IDs only after specialist content passes strict validation. One bounded call produces cross-agent rebuttals using a JSON-encoded flat record string and compact citation IDs; the app resolves IDs locally before validating evidence. An independent Judge reviews original evidence and arguments, then a separate semantic citation audit reviews claims. Normal execution makes six Gemini calls (three specialists, one rebuttal, one Judge, one citation audit). Retries are bounded. Actual attempts, elapsed time, and token usage returned by Google are recorded when available.

Evidence packets are capped by passage count, characters, and prompt bytes. Evidence is sent to Gemini only when its source explicitly permits third-party processing. A quantitative forecast is included only when every underlying source permits third-party processing. An unavailable or restricted forecast is never replaced with an LLM probability; the Judge schema has no probability field.

Citation checks verify source and passage IDs, exact quotations, and numerical values. The independent semantic review classifies support as supported, partially supported, unsupported, or uncertain; it is fallible and is not proof. Unsupported claims are excluded from final claim groups or explicitly flagged in argument inspection. A source URL does not authenticate pasted content.

Evidence is untrusted data. Basic prompt-injection patterns quarantine the entire source before retrieval. Prompts prohibit following embedded instructions; Gemini receives no tools, arbitrary network access, command execution, or credentials. Results and reusable analysis cache are bounded and process-local.

### Manipulation resistance and Market Shock Lab

Shock events receive one of three classifications: accepted, quarantined, or rejected, with machine-readable reason codes, a human explanation, provenance, corroboration status, and warning signals. Acceptance requires at least two distinct source records already marked verified in the baseline snapshot, with distinct URLs and content hashes; a recognized host or a submitted URL alone never establishes authenticity. Exact duplicates are rejected, while rumors, injection patterns, unsupported claims, and conflicting numbers are quarantined. Quarantine means unverified, not necessarily false. Sentiment alone is not a rejection signal.

`POST /api/v1/research/analyses/{analysis_id}/shocks` submits an event. Only accepted events can trigger an isolated committee rerun. The baseline and its evidence snapshot are immutable; shock content is never added to the shared evidence store. Rejected or quarantined events preserve the trusted thesis. Text-only shocks preserve the quantitative forecast because they do not change eligible numerical price inputs. Event hash, source metadata, classification, affected claim IDs, thesis comparison, forecast rationale, disagreement summary, actual request attempts, and execution time are available in the audit response.

- `GET /api/v1/research/shocks/{event_id}` — shock classification and full result.
- `GET /api/v1/research/shocks/{event_id}/security` — trust assessment.
- `GET /api/v1/research/shocks/{event_id}/comparison` — baseline and revised thesis/forecast comparison.
- `GET /api/v1/research/shocks/{event_id}/audit` — event provenance and usage audit.

The in-memory baseline and shock audit stores are bounded and process-local; they are not durable across restarts or shared across workers. Deterministic checks and LLM citation review can still miss sophisticated manipulation.

Research endpoints:

- `GET /api/v1/research/provider` — Gemini key/model configuration; reachability is checked during generation.
- `POST /api/v1/research/analyses` with `{"ticker":"RELIANCE"}` — run the analysis.
- `GET /api/v1/research/analyses/{analysis_id}` — retrieve the report.
- `GET /api/v1/research/analyses/{analysis_id}/arguments` — inspect specialist arguments and rebuttals.
- `GET /api/v1/research/analyses/{analysis_id}/citations` — inspect citation checks and evidence quality.

Use only evidence whose terms permit third-party processing. NSE data is not eligible. Keep Gemini credentials local or in Secret Manager.

## Local setup

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/` for the Modernist Lab research desk, `http://127.0.0.1:8000/healthz` for health, or `/docs` for the OpenAPI reference. The UI is served by FastAPI and uses the existing `/api/v1` endpoints; no separate frontend build is required. Market forecasts and portfolio simulations remain unavailable until appropriately licensed historical CSV data has been loaded. Gemini-backed research requires a configured key and network access. The UI does not execute or submit real trades.

Run `python scripts/gemini_stage_diagnostics.py` to exercise specialist, rebuttal, Judge, and citation-audit schemas one at a time in a single paced process, or pass `--stage judge` to isolate one stage. Then run `python scripts/gemini_live_smoke.py` for the single-specialist preflight followed by the complete committee. The smoke fixture includes clearly fictional positive, negative, and uncertain evidence and prints each stage outcome, rejection reasons, and citation-audit status. Diagnostics use only labeled fictional fixture text, print sanitized response/schema failures only for that fixture, and never print credentials or real evidence. `python scripts/gemini_diagnostics.py` compares plain text, minimal JSON, and compatible specialist schema behavior. All scripts load the standard `.env` through application config and exit without a request if the key is absent. Test fixtures are not market evidence.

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

`.env.example` is a reference. For local development, `python-dotenv` loads `.env` with process environment variables taking precedence; `.env` is ignored by Git. Never commit credentials. `GEMINI_API_KEY` and `GEMINI_MODEL` configure Gemini; the configured model identifier is passed verbatim and is never silently substituted. The provider pins the Google GenAI SDK to the tested major-2 line and explicitly uses Developer API `v1beta`. Specialist output uses the compatible JSON Schema and strict Pydantic validation. Rebuttal, Judge, and citation-audit responses use flat string wire schemas with compact claim/citation IDs; the application resolves IDs against existing records and constructs the strict internal models locally. A malformed response gets one repair request with bounded field/type/message feedback; failure remains unavailable or partial and does not fabricate claims or citations. Actual token usage is captured before validation, while diagnostic response capture is disabled except in fictional-only scripts. Permanent client-side 4xx errors are not retried; transient network/timeouts, rate limits, and server errors use bounded exponential backoff. A process-wide gate enforces at least six seconds between request starts (maximum 10 RPM) and a configurable default budget of 100 requests per UTC day. Specialist execution is sequential by default. The gate is process-local; use one worker or add a shared limiter before multi-worker deployment. `GEMINI_TIMEOUT_SECONDS`, retries, concurrency, request interval, RPM ceiling, and daily budget are bounded configuration settings. `tzdata` provides IANA timezone data on Windows and deployment hosts. In Cloud Run use Secret Manager. `MARKET_DATA_PROVIDER` selects `unconfigured`, `csv`, or `nse_mcp`; `NSE_MCP_DISPLAY_PERMITTED` defaults to false; `EVIDENCE_ALLOWED_HOSTS` is a comma-separated hostname allowlist. Market data caching defaults to disabled.

## Deployment

```powershell
docker build -t signalguard-ai .
docker run --rm -p 8080:8080 signalguard-ai
```

Cloud Run configuration is in `deploy/cloudrun-service.yaml`. Configure Gemini through Secret Manager before enabling research. Review data rights and networking settings before deployment.

## AI disclosure

AI coding assistant: OpenAI Codex with GPT-6 assisted Phases 1–6 and the Gemini reliability fixes. Gemini is the replaceable application inference provider. Mocked provider/workflow tests cover successful, malformed, repaired, and failed responses. Test evidence is fictional and must not be presented as market information.

## Phase 7A demonstration

Launch one worker with `python -m uvicorn app.main:app --port 8000` and open http://127.0.0.1:8000/. Prices and evidence are process-local. Restarting clears imports.

### Data provenance

The [TejHQ dataset card](https://huggingface.co/datasets/tejhq/indian-markets) attributes its equity data to exchange bhavcopies and labels it `exchange-public-data`. No upstream agreement covering training and public demo display or separately licensed NIFTY 50 benchmark was established. No partitions were downloaded. The [NSE data policy](https://nsearchives.nseindia.com/s3fs-public/inline-files/NSE_Data_Sharing_and_Usage_Policy_0.pdf) ties usage to the applicable agreement. The existing NSE MCP adapter disables training. [BharatStock](https://bharatstockapi.com/reference) specifies a separate written licence for training. No such licence was obtained.

### Import operator-licensed history

Use daily RELIANCE, TCS or HDFCBANK equity history and the NIFTY 50 price index over the same three to five years where available. Keep private source files and agreements outside Git. In Forecasting, expand **Import historical prices**, download the header and import each series once. Record the original provider, HTTPS provenance URL and licence reference separately for each. Check each permission against the agreement.

Supply actual OHLC and integer volume by ISO trading day. Missing index volume is a blocker; do not fill it with zero. An optional adjusted_close column must cover every session. Verify dates against the exchange calendar and reconcile splits, bonuses and demergers against the provider's action ledger. Software checks cannot certify the adjustment methodology. Choose comparable conventions for both series and distinguish price returns from returns with reinvested dividends.

Check a pair before import with the actual authorized cutoff (illustrative date below). Review common sessions, unmatched dates and days behind cutoff.

```powershell
python scripts/check_history_pair.py C:/Data/TCS.csv C:/Data/NIFTY50.csv --cutoff 2025-03-31
```

For scripted import, create one JSON metadata file per instrument. Replace the placeholders and set permissions according to the actual agreement. Use ticker NIFTY50 and instrument type index for the benchmark.

```json
{"ticker":"TCS","instrument_type":"equity","provider_name":"REPLACE","source_url":"https://example.org/replace","rights":{"license_reference":"REPLACE","display_permitted":false,"retention_permitted":false,"operator_attested":false,"training_permitted":false,"third_party_processing_permitted":false}}
```

```powershell
$desk = New-Object Microsoft.PowerShell.Commands.WebRequestSession
./scripts/import_history.ps1 -WebSession $desk -CsvPath C:/Data/TCS.csv -MetadataPath C:/Data/TCS.json
./scripts/import_history.ps1 -WebSession $desk -CsvPath C:/Data/NIFTY50.csv -MetadataPath C:/Data/NIFTY50.json
```

Both clients use `POST /api/v1/market-data/csv`. The receipt includes count, first and last sessions and source ID. Inspect provenance at `GET /api/v1/sources/{source_id}`.

### Walk through TCS

1. Inspect the [demo source notes](app/static/assets/demo-sources.html) in the evidence panel. They link to dated issuer results, a board announcement, annual report passages and an RBI policy decision. Use only evidence published by the applicable cutoff. AI processing rights for these publications remain unconfirmed. For live research, submit separately cleared material tagged TCS, search its passages and run the committee for TCS.
2. Import both eligible histories and refresh Forecasting. Inspect the 20-session event and as-of date. Compare the models at `GET /api/v1/forecasts/evaluation?ticker=TCS` and request either model at `GET /api/v1/forecasts/forecast?ticker=TCS&model_id=historical_empirical_baseline` or with `model_id=logistic_regression`.
3. Open Market Shock Lab with that analysis selected. Submit a cleared event at `POST /api/v1/research/analyses/{analysis_id}/shocks` and inspect the security decision and comparison.
4. Select the imported equities in Paper Portfolio, set position and volatility limits and inspect allocations, residual cash and hypothetical decline at `POST /api/v1/portfolios/paper-simulations`. Run fictional diagnostics in their separate smoke process.

No real prices were bundled. Both models returned null probabilities for all three equities and the portfolio returned unavailable. Real-data Brier score, log loss and directional accuracy are unavailable.

### Historical market retrieval
Fetch Historical Data requests five years of company and NIFTY 50 history and reports provider row counts, date coverage, source IDs, corporate-action notes and errors. Providers are capability-gated: NSE display remains off unless operator rights permit it; the Yahoo fallback defaults to no display, model training, retention or third-party processing. Configuring a capability is an operator assertion, not a rights determination. Training, forecasts and walk-forward metrics remain unavailable unless both aligned series affirmatively permit training/display and are imported into the existing licensed history workflow. No provider data is silently copied into that workflow. The Yahoo adapter reports dividend/split actions returned with its history, validates required OHLCV fields and keeps adjusted close separate. python scripts/market_data_diagnostics.py provides local real-provider checks; its row counts are only available when configured provider capabilities permit retrieval.
