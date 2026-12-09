# SignalGuard AI

SignalGuard AI is an educational financial research desk. It is not investment advice, does not promise returns, and does not execute trades or connect to a brokerage.

## Phase 1 status

This repository currently contains the application skeleton, shared data/evidence contracts, provider-independent market-data gateway, initial tests, and deployment configuration. No live data provider or forecasting model is enabled. The default provider reports **unavailable** rather than fabricating market data.

Market-data training, display, caching, and redistribution rights must be checked for the chosen provider before use. In particular, do not train on NSE MCP data without explicit permission and do not expose provider data publicly unless the applicable terms permit it. Synthetic records belong in tests only and must never be presented as real forecasts.

## Local setup

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/healthz` and `http://127.0.0.1:8000/api/v1/data/status`.

Run tests:

```powershell
python -m pytest
```

## Configuration

Set configuration values in your shell or local environment as needed; `.env.example` is a reference and is not automatically loaded. Never commit `.env` or credentials. `GEMINI_API_KEY` is read as a masked secret for later phases; Phase 1 does not call Gemini. Market-data provider is intentionally `unconfigured` until a provider adapter and its permitted use are confirmed.

## Docker

```powershell
docker build -t signalguard-ai .
docker run --rm -p 8080:8080 signalguard-ai
```

## Cloud Run

Replace the Artifact Registry image in `deploy/cloudrun-service.yaml` with the project image. Deploy only after configuring permitted data sources and reviewing their display, retention, and training terms. Do not put API keys in this YAML; use Secret Manager when a later phase needs credentials.

## Data sources and restrictions

No external market data is used in Phase 1. The gateway is provider-neutral and the default provider is unavailable. Before enabling a provider, document its name, source URL, data mode/freshness, intended use, and any display, retention, training, attribution, or redistribution restrictions here.

## Forecasting design (planned)

The planned common model interface will support an empirical baseline and logistic regression, with logistic regression as the primary trained MVP model. Every trained model requires verified permission for training and deployment. Use chronological walk-forward validation with purging for overlapping 20-session targets. Report Brier score, log loss, directional accuracy, and calibration only when actually measured. Keep model probabilities separate from LLM confidence. LSTM/GRU is optional and will not enter the main dependency set without evidence that it is justified.

## AI disclosure

AI coding assistant: OpenAI Codex with GPT-6 assisted Phase 1 implementation. Gemini inference was not used in Phase 1. Update this section if additional assistants or models are used in later phases.

## Submission checklist

- Keep the public repository below 10 MB and maintain one Git branch.
- Include actual data sources and usage restrictions in this README when adapters are enabled.
- Devfolio final submission requires a deployed application, repository, screenshots, and working demo video.
