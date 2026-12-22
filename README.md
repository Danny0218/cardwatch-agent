# CardWatch — Trading Card Category Monitor Agent

**CardWatch** is a cloud-agnostic, production-ready multi-agent system built with the **Google Agent Development Kit (ADK)**. It monitors public trading-card category feeds (configured strictly via environment variables — no login or hardcoded marketplace URLs), verifies listings with **semantic disambiguation** and **multimodal Gemini Vision slab verification**, suppresses duplicate spam via persistent deduplication memory, enforces **Human-in-the-Loop (HITL)** confirmation for high-value alerts, and ships with end-to-end **AgentOps observability, security guardrails, golden evaluations, and Terraform IaC**.

> **Public-Safe & Local-First**: Runs out-of-the-box on any laptop with zero GCP account using SQLite, `.env`, and a deterministic synthetic catalog (`mock`). Switch to a public JSON endpoint (`http_json`), switch LLM providers (`google_ai`, `vertexai`, or `litellm` for OpenAI/Anthropic/Ollama), or deploy to Google Cloud Run / Vertex AI Agent Runtime via environment variables alone.

---

## Architecture Overview

Full specification & BDD acceptance scenarios live in [`specs/architecture_spec.md`](specs/architecture_spec.md) (v1.5).

```text
Scheduler / Pub/Sub OIDC Push (/poll) / CLI Trigger (session_id = "monitor-{rule_id}")
  │
  ▼ [SafetyGuardrailPlugin: before_agent / before/after_model / before/after_tool]
┌────────────────────────────────────────────────────────────────────────────┐
│ ADK App (EventsCompactionConfig + ResumabilityConfig + SafetyPlugin)       │
│                                                                            │
│  [0. monitor_coordinator (SequentialAgent)]                                │
│       ├──► [1. intake_and_prefilter_agent (BaseAgent — 0 LLM Tokens)]      │
│       │       • Fetches feed via env-configured CatalogProvider            │
│       │       • Scrubs PII on ALL text fields & quarantines injections     │
│       │       • Enforces hard budget, grade (RAW exempt), & DedupStore     │
│       │       • Sets active_short_circuit=True if 0 new candidates survive │
│       │                                                                    │
│       ├──► [2. parallel_recon_team (ParallelAgent)]                        │
│       │       ├── semantic_match_agent      (FAST)  — title vs seller_name │
│       │       ├── listing_risk_agent        (FAST)  — risk + seller memory │
│       │       └── visual_verification_agent (VISION)— slab photo vs title  │
│       │                                                                    │
│       ├──► [3. alert_decision_agent (PRO, tool-free, output_schema)]       │
│       │       • Outputs strict AlertPlan; untrusted data stays in user role│
│       │                                                                    │
│       └──► [4. notification_dispatch_agent (FAST)]                         │
│               • Authoritative state checks + idempotent DedupStore         │
│               • High-value (>= $500) or unreadable/no_image photo          │
│                 ──► HITL request_confirmation (/resume)                    │
│                     • approved=True  ──► dispatch + DedupStore(notified)   │
│                     • approved=False ──► suppress + DedupStore(dismissed)  │
│                                                                            │
│  [after_agent_callback — Tracked Async Memory + Graceful flush()]          │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## Quickstart (Local-First, Zero GCP Required)

```bash
# 1. Clone and create virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the full TDD unit + ADK Runner / DatabaseSessionService E2E suite (zero API keys)
pytest

# 3. Run the automated golden evaluation regression gate
python eval/run_eval.py --mode offline

# 4. Run zero-token Stage 1 CLI dry-run against mock catalog
cardwatch --dry-run
```

### Switching Models or Marketplace Endpoints

Copy `.env.example` to `.env` and set your preferred backend without modifying code:

- **Google AI Studio (API Key)**: `CARDWATCH_MODEL_BACKEND=google_ai` + `GEMINI_API_KEY=...`
- **Vertex AI (GCP ADC)**: `CARDWATCH_MODEL_BACKEND=vertexai` + `GOOGLE_CLOUD_PROJECT=...` + `GOOGLE_CLOUD_LOCATION=global`
- **OpenAI / Anthropic / Local Ollama**: install `pip install -e ".[litellm]"` and set `CARDWATCH_MODEL_BACKEND=litellm`, `CARDWATCH_FAST_MODEL=ollama/qwen2.5:14b`, `CARDWATCH_PRO_MODEL=openai/gpt-4o`
- **Custom Public Category Feed (No Login)**: set `CARD_MARKETPLACE_PROVIDER=http_json`, `CARD_MARKETPLACE_BASE_URL=https://...`, `CARD_MARKETPLACE_CATEGORY_PATH=/listings`

---

## Cloud Deployment (`agents-cli` & Terraform IaC)

For enterprise Google Cloud hosting (Cloud Run / Vertex AI Agent Runtime + Cloud SQL + Secret Manager + Cloud Trace + Cloud Scheduler):

```bash
# Option A: Deploy via Agents CLI (manifest in agents-cli-manifest.yaml)
uvx google-agents-cli setup
agents-cli deploy --dry-run
agents-cli deploy --project <YOUR_PROJECT_ID> --region us-central1

# Option B: Provision full infrastructure via Terraform
# Note: `cardwatch-db-url` and `cardwatch-resume-token` (sent via `X-Resume-Token` on `POST /resume`)
# are populated automatically via `random_password`.
# Populate the two external secrets (`cardwatch-marketplace-base-url`, `cardwatch-webhook-url`)
# via a targeted apply + `gcloud secrets versions add` before creating the Cloud Run revision,
# and store Terraform state in an encrypted remote backend (e.g. GCS with CMEK).
cd infra/terraform
terraform init
terraform apply -target=google_secret_manager_secret.marketplace_base_url -target=google_secret_manager_secret.webhook_url -var="project_id=<YOUR_PROJECT_ID>" -var="container_image=<IMAGE_URI>"
echo -n "https://your-public-feed.example.com" | gcloud secrets versions add cardwatch-marketplace-base-url --data-file=-
echo -n "https://your-webhook.example.com/hook" | gcloud secrets versions add cardwatch-webhook-url --data-file=-
terraform apply -var="project_id=<YOUR_PROJECT_ID>" -var="container_image=<IMAGE_URI>"
```

---

## AgentOps Architecture Checklist

| Category | Capability | Code Evidence |
| :--- | :--- | :--- |
| **1. Tool & Interface** | Comprehensive Docstrings | Google-style docstrings on all 8 tools in [`src/cardwatch/tools/card_tools.py`](src/cardwatch/tools/card_tools.py) |
| | Descriptive Naming | `fetch_category_card_listings`, `filter_unnotified_listings`, `evaluate_semantic_match_heuristics`, `inspect_listing_risk_and_authenticity`, `query_seller_memory_notes`, `verify_card_image_matches_rule`, `dispatch_card_alert_notification`, `record_notified_listing` |
| | Explicit JSON Schemas | Strict Pydantic v2 single + `*Batch` models (`extra="forbid"`; `CardListing` uses `extra="ignore"` for upstream feed compatibility) in [`src/cardwatch/schemas/models.py`](src/cardwatch/schemas/models.py) & `output_schema=AlertPlan` |
| | Guided Error Handling | `GuidedToolError` with `error_code` and `recovery_hint` in tools, [`catalog_provider.py`](src/cardwatch/adapters/catalog_provider.py), & [`notifier.py`](src/cardwatch/adapters/notifier.py) |
| **2. Context & Memory** | Robust System Instructions | Static per-agent constitutions + delimited `<UNTRUSTED_MARKETPLACE_DATA>` user-role injection in [`src/cardwatch/agents/workflow.py`](src/cardwatch/agents/workflow.py) |
| | History Compaction | `EventsCompactionConfig(compaction_interval=5, overlap_size=1)` + long-lived `monitor-{rule_id}` session |
| | Persistent Session State | `DatabaseSessionService` (`sqlalchemy[asyncio]` SQLite/Cloud SQL) / opt-in `VertexAiSessionService` + SQLAlchemy [`dedup_store.py`](src/cardwatch/storage/dedup_store.py) |
| | Async Memory Operations | SQLAlchemy-backed tracked background tasks + `flush()` + `dedup_key` idempotency + seller-indexed read in [`memory_pipeline.py`](src/cardwatch/storage/memory_pipeline.py) & opt-in `VertexAiMemoryBankService` |
| **3. Orchestration** | Multi-Agent Patterns | `SequentialAgent` (`monitor_coordinator`) → zero-token `intake_and_prefilter_agent` → `ParallelAgent` (Semantic + Risk + Vision) → `alert_decision_agent` → `notification_dispatch_agent` |
| | Strategic Model Routing | [`src/cardwatch/agents/model_router.py`](src/cardwatch/agents/model_router.py) routing `FAST`, `PRO`, and `VISION` via `client_kwargs` |
| | Guardrails & Policy Plugins | [`src/cardwatch/security/safety_plugin.py`](src/cardwatch/security/safety_plugin.py) (all 5 ADK hooks, single-source `policies.yaml`, authoritative state checks, opt-in Model Armor v1 client, fail-closed) |
| | Human-in-the-Loop Hooks | `tool_context.request_confirmation(...)` + `ResumabilityConfig` + `resume_poll_cycle()` + `POST /resume` with `notified`/`dismissed` closure |
| **4. Observability** | Structured JSON Logging | [`src/cardwatch/observability/json_logger.py`](src/cardwatch/observability/json_logger.py) (zero bare `print()` enforced by AST test) |
| | Intent vs. Outcome Capture | Paired `phase="intent"` & `phase="outcome"` JSON records with latency, session ID & trace ID |
| | Distributed Tracing | [`src/cardwatch/observability/tracing.py`](src/cardwatch/observability/tracing.py) (global `TracerProvider` + `RedactingSpanProcessor` + `console`/`otlp`/`gcp_cloud_trace`) |
| | PII Redaction | [`src/cardwatch/observability/pii_redactor.py`](src/cardwatch/observability/pii_redactor.py) across all untrusted listing fields, tool/model callbacks, logs, global spans, and memory (+ opt-in Cloud DLP) |
| **5. Infra & CI/CD** | Automated Evaluation Suites | [`eval/golden_cases.json`](eval/golden_cases.json), [`eval/run_eval.py`](eval/run_eval.py) (offline CI gate w/ `SafetyGuardrailPlugin` + live vision mode), and [`tests/`](tests/) (`pytest`) |
| | Infrastructure as Code | [`infra/terraform/`](infra/terraform/) (Cloud Run, Cloud SQL, Pub/Sub push + DLT, Scheduler, per-secret IAM), [`Dockerfile`](Dockerfile), [`agents-cli-manifest.yaml`](agents-cli-manifest.yaml), and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |
| | Secure Secret Management | Pydantic `SecretStr` + [`SecretProvider`](src/cardwatch/config/settings.py) (Env / Google Cloud Secret Manager), `.env.example`, zero hardcoded keys |
