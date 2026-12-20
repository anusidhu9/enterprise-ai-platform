# Enterprise AI Platform

[![Tests](https://github.com/anusidhu9/enterprise-ai-platform/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/anusidhu9/enterprise-ai-platform/actions/workflows/tests.yml)

An LLM-powered workspace for business teams: a conversational assistant, content generation,
information extraction, document intelligence, workflow automation and data analysis, with a
versioned prompt library and usage analytics behind every call.

By default it runs on a **free local model** through [Ollama](https://ollama.com): no API key,
nothing leaves your machine. Switch to **Claude** with one setting, or to the built-in **offline
demo** provider, which needs no model at all and produces real outputs from the input with local
NLP.

![Home dashboard](docs/screenshots/01_home.png)

## Features

| Area | What it does |
|---|---|
| **AI Assistant** | Multi-turn chat with conversation memory and personas. Attach an uploaded document and ask questions about it. |
| **Content Studio** | Drafts emails, reports, proposals, announcements and social posts from structured inputs; rewrites text in a chosen style; summarises long material. |
| **Information Extraction** | Entities (people, organisations, dates, amounts...), user-defined fields returned as JSON (null when absent, never invented), and classification with sentiment and urgency. |
| **Document Intelligence** | Upload PDF, Word, text or Markdown. Get statistics, a full analysis (summary, entities, dates, action items, risks), grounded Q&A with supporting quotes, and structured summaries. |
| **Data Analysis** | Upload CSV, TSV or Excel. Messy exports are cleaned (currency, percentages, dates). Profiles, correlations, trends, anomalies, segments and clusters are computed in code; the LLM interprets them into insights. Includes a chart builder. |
| **Workflows** | Chain AI steps into pipelines with templated inputs, conditional steps (`when`) and per-step error handling. Four built-ins (meeting follow-up, ticket triage, contract review, content repurposing), plus your own. |
| **Prompt Library** | Every feature runs on a versioned prompt template. Inspect, preview the exact prompt, test with your inputs, clone and edit, or try drafts in a playground. |
| **Usage Analytics** | Every LLM call is recorded: volume, success rate, tokens, estimated cost, median and p95 latency, by feature, model and day, plus a failure log. |

## Quick start

Requires **Python 3.11+** and [Ollama](https://ollama.com) with a model pulled (or use the
offline demo, below):

```bash
ollama pull qwen2.5:3b
```

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```

Run the backend and the frontend in two terminals:

```bash
uvicorn app.main:app --app-dir backend --reload        # API on http://localhost:8000
streamlit run frontend/streamlit_app.py                # UI  on http://localhost:8501
```

Open http://localhost:8501. Interactive API docs are at http://localhost:8000/docs.

To try things quickly, upload `sample_data/meeting_notes.txt` on the Documents page and click
**Load sample sales data** on the Data Analysis page.

### Local model (Ollama, the default)

Real AI answers, free and private: the model runs on your machine and no API key is needed.
Ollama must be running, with the model pulled. Any chat model works; larger ones give better
answers. Choose it in `.env`:

```ini
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_BASE_URL=http://localhost:11434
```

Structured features (extraction, document analysis, insights) use Ollama's JSON-schema output.
Small models are slower and less precise than Claude: expect 5–100 seconds per call on a laptop.
Local calls are recorded in usage analytics at zero cost.

### Offline demo (no model)

Without Ollama, set `LLM_PROVIDER=mock` in `.env` (or pick **Offline demo** on the Settings page).
Every feature still works, with outputs computed from the input by local NLP instead of a model.
The test suite always uses this provider.

### Using Claude

Set these in `.env` and restart the backend:

```ini
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...      # or leave empty and sign in with `ant auth login`
LLM_MODEL=claude-opus-5-5
```

The provider, model and effort can also be switched at runtime on the **Settings** page (until
the backend restarts). API keys are never accepted through the UI or API; they stay in the
environment.

## Configuration

All settings come from environment variables or `.env` (see `.env.example` for every option).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` (local model), `mock` (offline demo) or `anthropic` (Claude) |
| `LLM_MODEL` / `LLM_EFFORT` / `LLM_MAX_TOKENS` | `claude-opus-5-5` / `medium` / `16000` | Claude model and request settings (`LLM_MAX_TOKENS` applies to Ollama too) |
| `OLLAMA_MODEL` / `OLLAMA_BASE_URL` / `OLLAMA_NUM_CTX` | `qwen2.5:3b` / `http://localhost:11434` / `16384` | Local model, server address and context window |
| `DATABASE_URL` | `sqlite:///./data/enterprise_ai.db` | SQLite database (relative to the project root) |
| `UPLOAD_DIR` / `MAX_UPLOAD_MB` | `./data/uploads` / `20` | Stored datasets and the upload limit |
| `API_AUTH_KEY` | empty | When set, every API request must send `X-API-Key`; the frontend sends it too |
| `LLM_INPUT_COST_PER_MTOK` / `LLM_OUTPUT_COST_PER_MTOK` | `4.0` / `20.0` | Prices used for cost estimates (USD per million tokens) |
| `BACKEND_URL` | `http://localhost:8000` | Where the frontend finds the API |

## Architecture

```mermaid
flowchart LR
    UI["Streamlit frontend<br/>frontend/"] -->|HTTP / JSON| API["FastAPI routes<br/>/api/v1"]
    API --> SVC["Services<br/>assistant, content, extraction,<br/>documents, workflows, datasets"]
    SVC --> WF["Workflow engine<br/>sandboxed Jinja steps"]
    SVC --> AN["Analysis engine<br/>pandas, scikit-learn"]
    SVC --> GW["LLM gateway"]
    WF --> GW
    GW --> PL["Prompt library<br/>versioned templates"]
    GW --> P{"Provider"}
    P --> MOCK["Mock<br/>local NLP, offline"]
    P --> OLLAMA["Ollama<br/>local model"]
    P --> CLAUDE["Claude<br/>Anthropic API"]
    GW --> DB[("SQLite<br/>usage, results, runs")]
    SVC --> DB
```

Key design decisions:

- **One gateway for every model call.** Services never talk to a provider directly. The gateway
  renders the prompt template, calls the provider, validates structured output against a
  Pydantic model, and records every call (success or failure) with tokens, latency and cost.
  This is what makes usage analytics and provider switching possible.
- **Provider-neutral contracts.** `LLMRequest`/`LLMResponse` hide the vendor. The mock provider
  computes outputs from the input (TF-IDF summarisation, heuristic entity recognition, lexicon
  sentiment) and always satisfies the requested JSON schema, so the whole app and test suite
  run without credentials.
- **Structured outputs are schema-constrained and validated.** JSON schemas are generated from
  Pydantic models in `app/schemas/ai_outputs.py`; malformed output is rejected, not passed on.
- **Numbers are computed, not generated.** Data analysis statistics come from deterministic
  code with conservative thresholds; the LLM only interprets them, so figures are exact and
  reproducible.
- **Prompts are data.** Built-in templates are defined in code, seeded into the database and
  re-seeded when they change (with a version bump). Custom templates are versioned too.
- **Untrusted input is contained.** User-authored templates and workflow steps render in a
  sandboxed Jinja environment with `StrictUndefined`. Uploads are checked against their magic
  bytes, parsed in memory, and stored under random names. Errors reach clients as one
  consistent JSON shape, never as tracebacks.

## API overview

All routes are under `/api/v1`; full schemas are in the OpenAPI docs at `/docs`.

| Group | Routes |
|---|---|
| Health | `GET /health` |
| Assistant | `/assistant/conversations` (CRUD), `POST /assistant/conversations/{id}/messages` |
| Content | `POST /content/generate`, `/content/rewrite`, `/content/summarize` |
| Extraction | `POST /extraction/entities`, `/extraction/custom`, `/extraction/classify` |
| Documents | `/documents` (upload, list, get, delete), `POST /documents/{id}/analyze`, `/ask`, `/summary` |
| Datasets | `/datasets` (upload, list, get, delete), `GET /datasets/{id}/preview`, `/analysis`, `/aggregate`, `POST /datasets/{id}/insights` |
| Workflows | `/workflows` (CRUD), `/workflows/{id}/clone`, `/workflows/{id}/runs`, `/workflows/runs/{run_id}`, `/workflows/step-types` |
| Prompts | `/prompts` (CRUD), `/prompts/{key}/render`, `/test`, `/clone`, `/prompts/draft/test`, `/prompts/categories` |
| Usage | `GET /usage/overview`, `/summary`, `/breakdown`, `/timeseries`, `/calls` |
| Settings | `GET/PUT /settings/llm`, `POST /settings/llm/reset` |
| History | `/history` (list, get, delete) |

Example: run the built-in ticket triage workflow from the command line.

```bash
curl -s localhost:8000/api/v1/workflows | jq '.[] | {id, name}'
curl -s -X POST localhost:8000/api/v1/workflows/2/runs \
     -H 'Content-Type: application/json' \
     -d '{"input_text": "URGENT: the dashboard is down and blocking sales. Please escalate."}' | jq .status
```

### Workflow definitions

A workflow is a list of steps. Each step's `input` is a template over `input` (the run's text),
`previous` (the last step's output) and `steps.<id>` (an earlier step's output). Definitions are
validated when saved, including references to steps that do not run earlier.

```json
{
  "name": "Ticket reply",
  "steps": [
    {"id": "triage", "type": "classify", "input": "{{ input }}",
     "config": {"categories": ["billing", "technical issue", "other"]}},
    {"id": "escalation", "type": "summarize", "input": "{{ input }}",
     "when": "steps.triage.urgency == 'high'", "config": {"length": "short"}},
    {"id": "reply", "type": "generate", "input": "{{ input }}",
     "config": {"content_type": "email", "tone": "empathetic",
                "topic": "your {{ steps.triage.category }} request"}}
  ]
}
```

Step types: `summarize`, `rewrite`, `generate`, `extract_entities`, `extract_fields`,
`classify`, `structured_summary`, `answer`, and `prompt` (any Prompt Library template).

## Project structure

```
backend/app/
  api/routes/     HTTP routes, one module per feature
  services/       business logic used by the routes
  llm/            gateway, provider contracts, mock, Ollama and Anthropic providers
  prompts/        prompt template models, registry and built-in library
  workflows/      workflow definitions, step types and execution engine
  analysis/       dataset loading, profiling and statistics
  documents/      PDF / Word / text parsing
  db/             SQLAlchemy models, session handling, seeding
  schemas/        API and structured-output Pydantic models
  core/           configuration, logging, error types
frontend/
  streamlit_app.py  entry point;  navigation.py  page registry
  views/            one module per page
  components/       shared UI helpers and chart styling
  api_client.py     HTTP client for the backend
tests/            unit, integration (API) and frontend (Streamlit AppTest) tests
sample_data/      sample meeting notes, service agreement and sales dataset
scripts/          make_samples.py, capture_screenshots.py
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest                         # everything except live tests (mock provider; no network needed)
pytest -m integration          # API tests only
pytest -m frontend             # Streamlit page tests, run against the real backend in-process
pytest --cov                   # with coverage
pytest -m live                 # real local model through Ollama: slow (~6 min), opt-in
```

Each test gets its own temporary database. The frontend tests drive every page with Streamlit's
`AppTest`, with the API client pointed at the backend in-process, so contract drift between the
UI and the API fails the build.

## Screenshots

| | |
|---|---|
| ![Data analysis findings](docs/screenshots/05_analysis_findings.png) | ![Data profile](docs/screenshots/06_analysis_overview.png) |
| ![Document analysis](docs/screenshots/04_documents.png) | ![Workflows](docs/screenshots/07_workflows.png) |
| ![Prompt library](docs/screenshots/08_prompts.png) | ![Usage analytics](docs/screenshots/09_usage.png) |

Regenerate them with `python scripts/capture_screenshots.py` while the app runs against a scratch
database (see the script's docstring).

## License

MIT. See [LICENSE](LICENSE).
