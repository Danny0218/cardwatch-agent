# Architecture & Engineering Specification: CardWatch — Trading Card Category Monitor Agent

> **Status**: v1.5 (Hardened & Verified after Cold Holistic Adversarial Audits)  
> **Development Methodology**: Spec-Driven Development (SDD) + Test-Driven Development (TDD)  
> **Repository Scope**: 100% synthetic/public-safe tool project. Target marketplace endpoints are injected strictly via environment variables or Secret Manager — no hardcoded third-party URLs, credentials, cookies, or login flows.

---

## 1. Problem Statement & Core Goal

Trading-card collectors monitor fast-moving category listings without manually refreshing marketplace pages or maintaining logged-in scraping sessions.

**CardWatch** is an autonomous, cloud-agnostic ADK multi-agent monitoring system that:
1. Polls a configured public card category feed (local synthetic mock catalog by default for deterministic CI/testing; configurable public HTTP/JSON endpoint via environment variables for personal local runs — no login required).
2. Evaluates newly listed cards through a strict **two-stage funnel**:
   - **Stage 1 (Deterministic Zero-Token Pre-filter — `intake_and_prefilter_agent`)**: Pure Python ADK `BaseAgent` (zero LLM calls) that fetches listings, scrubs PII across **all** untrusted text fields (`title`, `description`, `seller_name`, `seller_contact_raw`), runs the shared `sanitize_listing_record` sanitizer (quarantining indirect prompt injection **without** echoing raw trigger directives back into the payload), filters by hard category / `max_price_usd` / grading rules (`RAW` skips `min_grade` comparison), and removes previously `notified` or `dismissed` IDs via persistent SQLAlchemy `DedupStore`. **If 0 candidates survive, it sets `active_short_circuit=True` and `SafetyGuardrailPlugin.before_agent_callback` skips Stage 2–4 with zero LLM tokens spent.**
   - **Stage 2 (LLM Semantic + Risk + Multimodal Verification)**:
     - **Semantic Disambiguation (`semantic_match_agent`, FAST)**: Combines LLM reasoning with the auxiliary `evaluate_semantic_match_heuristics` tool (word-boundary surname check, ignoring `seller_name`, rejecting negations like `"Not Wembanyama"` and shared-first-name collisions like `"Victor Oladipo"`). Note: same-surname, different-first-name edge cases (e.g., `"Bronny James"` vs. `"LeBron James"`) pass the surname pre-check and are resolved by the LLM reasoning step.
     - **Indirect Prompt-Injection & Risk Inspection (`listing_risk_agent`, FAST)**: Flags scam cues, Stage 1 `injection_quarantined` items, and low seller trust using the single-source `policies.yaml` rules, enriched with per-user historical seller-risk notes loaded via `query_seller_memory_notes`.
     - **Multimodal Card Image Verification (`visual_verification_agent`, VISION)**: Inspects listing photos asynchronously via `verify_card_image_matches_rule` (`client.aio.models.generate_content` for Gemini or `litellm.acompletion` for OpenAI/Anthropic/Ollama) with strict SSRF & path-traversal defenses (streaming 5 MB abort, `image/*` MIME check, HTTPS-only, IPv4/IPv6/IPv4-mapped private IP blocking, DNS verification). Writes the authoritative `visual_status` into session state `active_visual_status_map`.
3. Enforces **Human-in-the-Loop (HITL)** confirmation (`tool_context.request_confirmation` + `ResumabilityConfig(is_resumable=True)`) before dispatching high-value alerts (`>= CARDWATCH_HITL_THRESHOLD_USD`) or `unreadable`/`no_image` visual edge cases (when `require_visual_verification=True`). Exposes `resume_poll_cycle()` (and HTTP `POST /resume`). Approved items record `notified`; rejected items record `dismissed` so subsequent polls never spam the user.

---

## 2. System Architecture & Session State Contract

```text
Scheduler / Pub/Sub OIDC Push (/poll) / CLI Trigger (session_id = "monitor-{rule_id}")
  │
  ▼ [SafetyGuardrailPlugin: before_agent / before_model / after_model / before_tool / after_tool]
┌────────────────────────────────────────────────────────────────────────────┐
│ ADK App (name="cardwatch_agent")                                           │
│   • EventsCompactionConfig(compaction_interval=5, overlap_size=1)          │
│   • ResumabilityConfig(is_resumable=True)                                  │
│                                                                            │
│  [0. monitor_coordinator (SequentialAgent)]                                │
│       │                                                                    │
│       ├──► [1. intake_and_prefilter_agent (BaseAgent — 0 LLM Tokens)]      │
│       │       • fetch listings (full-field PII scrub at adapter boundary)  │
│       │       • sanitize_listing_record (quarantine injection, no echo)    │
│       │       • deterministic filter: budget, grade (RAW exempt), dedup    │
│       │       • resets & writes active_* session state (survives HITL!)    │
│       │       • sets active_short_circuit=True if 0 candidates survive     │
│       │         (before_agent_callback skips Stage 2–4 with 0 LLM calls)   │
│       │                                                                    │
│       ├──► [2. parallel_recon_team (ParallelAgent)]                        │
│       │       ├── semantic_match_agent      (FAST model)                   │
│       │       │     • evaluate_semantic_match_heuristics                   │
│       │       │     • output_key="active_semantic_results"                 │
│       │       ├── listing_risk_agent        (FAST model + Memory Read)     │
│       │       │     • query_seller_memory_notes (session user_id scoped)   │
│       │       │     • inspect_listing_risk_and_authenticity                │
│       │       │     • output_key="active_risk_reports"                     │
│       │       └── visual_verification_agent (VISION model)                 │
│       │             • verify_card_image_matches_rule (SSRF/path guarded)   │
│       │             • writes active_visual_status_map[listing_id]          │
│       │             • output_key="active_visual_reports"                   │
│       │                                                                    │
│       ├──► [3. alert_decision_agent (PRO model, NO tools, output_schema)]  │
│       │       • output_schema=AlertPlan, output_key="active_alert_plan"    │
│       │       • fail-closed: mismatch/injection/quarantined suppressed     │
│       │                                                                    │
│       └──► [4. notification_dispatch_agent (FAST model)]                   │
│               • dispatch_card_alert_notification (authoritative state check│
│                 + idempotent DedupStore record)                            │
│               • normal verified match ──► dispatch + status="notified"     │
│               • high-value (>= threshold) OR unreadable/no_image (if req.) │
│                 ──► request_confirmation (adk_request_confirmation)        │
│                     • approved=True  ──► dispatch + status="notified"      │
│                     • approved=False ──► suppress + status="dismissed"     │
│                                                                            │
│  [after_agent_callback — Tracked Async Memory + Graceful flush()]          │
│       └── Persists seller-indexed risk notes (seller_id/seller_name) &     │
│           cycle digest asynchronously (+ opt-in VertexAiMemoryBankService) │
└────────────────────────────────────────────────────────────────────────────┘
```

### Prompt-Injection Data Isolation
All `LlmAgent.instruction` prompts are **strictly static** — untrusted marketplace data is **never** interpolated into `system_instruction`. Instead, `SafetyGuardrailPlugin.before_model_callback` attaches sanitized cycle context as a delimited `user`-role message (`<UNTRUSTED_MARKETPLACE_DATA>...</UNTRUSTED_MARKETPLACE_DATA>`, deduplicating only against `role == "user"` messages starting with that marker and restoring snapshot `alert_plan`/`risk_reports` when resuming a HITL invocation) and scans `system_instruction`, `contents` text, and `function_response` payloads. `after_tool_callback` scrubs PII and quarantines injection directives recursively across `listings`, `candidates`, `notes`, `discrepancies`, and all other non-metadata string fields (even if prefixed with the quarantine placeholder). `sanitize_listing_record` scans **all** string and nested fields of a listing (hashing poisoned `listing_id` values to a safe `quarantined-<sha256>` identifier). `after_model_callback` scrubs residual PII from both `part.text` and `part.function_call.args`.

### Resumable Session State Key Contract
Because ADK trims `temp:*` keys at invocation end (which would erase context during a HITL pause across process restarts), intra-cycle state is stored in explicit unprefixed `active_*` keys that are **reset at the start of every new Stage 1 cycle** (preventing cross-turn contamination while preserving HITL resumability):
- `active_watch_rule`: active `WatchRule` dict.
- `active_candidates`: sanitized & scrubbed list of surviving `CardListing` dicts.
- `active_visual_status_map`: `dict[listing_id, VisualStatus]` written authoritatively by `verify_card_image_matches_rule`.
- `active_short_circuit` / `active_short_circuit_invocation_id`: `bool` + originating `invocation_id` gating `before_agent_callback` skip of Stage 2–4 (scoped so a later empty scheduled poll never short-circuits a resumed HITL invocation).
- `active_security_warnings`: list of quarantine notices from Stage 1.
- `active_stage1_summary`: counts (`skipped_duplicates`, `skipped_pending_hitl`, `dropped_over_budget`, `short_circuit`). Listings currently unresolved in `active_pending_hitl` for the same `rule_id` are excluded during Stage 1 so repeated scheduled polls during a pause do not emit duplicate HITL confirmations.
- `active_semantic_results`, `active_risk_reports`, `active_visual_reports`, `active_alert_plan`: agent outputs (reset to `None` on each new cycle).
- `active_pending_hitl`: `dict[invocation_id, snapshot]` holding immutable copies of `watch_rule`, `candidates`, `visual_status_map`, `alert_plan`, `risk_reports`, `pending_listings`, and `created_at_iso` while awaiting HITL confirmation. Preserved across subsequent scheduled polls (pruned once resolved or older than 7 days) so a paused invocation is never clobbered by a later 5-minute poll.
- `active_memory_written_invocations`: bounded list (last 50) of completed `invocation_id`s whose async memory notes were scheduled. Combined with skipping unresolved HITL confirmations and SQLite/PostgreSQL `ON CONFLICT DO NOTHING` on `memory_notes` composite `(user_id, dedup_key)`, guarantees zero memory writes on pause and exactly one write on resume without cross-user collisions.

### Session Lifecycle & Compaction Trigger
Each `WatchRule` runs against a deterministic, long-lived session ID (`session_id = f"monitor-{rule.rule_id}"`). Across repeated scheduled polls, events accumulate naturally and trigger `EventsCompactionConfig(compaction_interval=5, overlap_size=1)`. Note: `active_pending_hitl` protects paused HITL invocations from being overwritten by later scheduled polls on the same session; for concurrent overlapping polls of the same rule, external leader/lock coordination is still recommended.
- **DedupStore & MemoryStore**: `DedupStore` uses `(listing_id, rule_id)` composite primary key with native SQLite/PostgreSQL `ON CONFLICT DO UPDATE` upserts, once-per-engine schema initialization, and bounded pooled engines (`pool_size=2, max_overflow=1`) for PostgreSQL / Cloud SQL (`NullPool` for file-backed SQLite). `AsyncMemoryPipeline.search_memories` uses case-insensitive `.ilike(..., escape="\\")` with `\`, `%`, and `_` escaped.
- **Runtime lifecycle & HTTP API**: `CardWatchRuntime` is shared across requests via FastAPI `lifespan` in `server.py` (and closed via `aclose()` in `finally` blocks for standalone CLI calls) with bounded `DatabaseSessionService` pooling (`pool_size=3, max_overflow=2`). `POST /poll` accepts either a direct JSON object or a Pub/Sub push envelope (`{"message": {"data": "<base64-json>"}}`; non-dict `message` or invalid base64/JSON returns HTTP 400) and validates payloads strictly (`StrictBool` for `dry_run`, rejecting `"false"` with HTTP 400). `POST /resume` requires non-empty `session_id`/`invocation_id`/`confirmation_call_id` (`min_length=1`), omits `user_id` (`extra="forbid"`), pins to `CARDWATCH_DEFAULT_USER_ID`, authenticates via a dedicated `X-Resume-Token` header (stripping whitespace/newlines from Secret Manager payloads and avoiding conflict with Cloud Run IAM `Authorization: Bearer <OIDC>`), fails closed (`401`) in `production` when no token is configured, and returns HTTP `404` when the target session does not exist.

---

## 3. Core Modules & File Layout

```text
card-monitor-agent/
├── specs/
│   └── architecture_spec.md          # Single source of truth (v1.5)
├── src/cardwatch/
│   ├── __init__.py
│   ├── server.py                     # Minimal FastAPI HTTP server (/healthz, /poll, /resume)
│   ├── config/
│   │   ├── settings.py               # SecretStr + Env / Secret Manager provider
│   │   ├── policies.yaml             # Single-source structural, injection & rating policies
│   │   └── watch_rules.yaml          # Explicit user watch rules
│   ├── schemas/
│   │   └── models.py                 # Pydantic v2 models (10 extra="forbid", CardListing extra="ignore")
│   ├── adapters/
│   │   ├── catalog_provider.py       # Protocol + MockCatalogProvider + HttpJsonCatalogProvider
│   │   ├── vision_verifier.py        # SSRF/path-guarded streaming loader + async multimodal vision
│   │   ├── fixture_generator.py      # Shared on-demand synthetic slab PNG generator (non-clobbering)
│   │   ├── notifier.py               # Console / SSRF-guarded Webhook notification adapter
│   │   └── mock_catalog.json         # Deterministic synthetic listings for CI/eval
│   ├── storage/
│   │   ├── dedup_store.py            # SQLAlchemy anti-spam store (SQLite local / Cloud SQL prod)
│   │   └── memory_pipeline.py        # SQLAlchemy async write + dedup_key + flush() + search (+ opt-in Memory Bank)
│   ├── observability/
│   │   ├── pii_redactor.py           # Regex + optional Cloud DLP hook
│   │   ├── json_logger.py            # Structured JSON logger (paired Intent vs. Outcome)
│   │   └── tracing.py                # Global OTel TracerProvider + RedactingSpanProcessor + OTLP/Cloud Trace
│   ├── security/
│   │   ├── policy_utils.py           # Shared policy loader + non-echoing listing sanitizer
│   │   └── safety_plugin.py          # ADK BasePlugin (all 5 hooks + Model Armor v1 client hook)
│   ├── tools/
│   │   └── card_tools.py             # 8 ADK tools with Google docstrings & guided error recovery
│   └── agents/
│       ├── model_router.py           # Cloud-agnostic routing via client_kwargs (no os.environ mutation)
│       ├── intake_agent.py           # Zero-token BaseAgent for Stage 1 fetch/scrub/sanitize/filter
│       ├── workflow.py               # Multi-agent pipeline + App (Compaction + Resumable)
│       └── runner.py                 # CLI + run_poll_cycle + resume_poll_cycle + run_all_rules
├── tests/                            # TDD unit & ADK Runner/DatabaseSessionService E2E tests
├── eval/
│   ├── golden_cases.json             # 7 golden regression cases
│   └── run_eval.py                   # Offline deterministic gate & live multimodal vision mode
├── infra/terraform/
│   ├── main.tf                       # Cloud Run, Cloud SQL, Pub/Sub push + DLT, Scheduler, per-secret IAM
│   ├── variables.tf
│   └── outputs.tf
├── .github/workflows/ci.yml          # Ruff lint, pytest, eval gate, terraform validate (Python 3.12)
├── agents-cli-manifest.yaml          # Deployment manifest for Agent Runtime / Cloud Run
├── Dockerfile                        # Production container running uvicorn cardwatch.server:api
├── pyproject.toml                    # Core local-first deps (incl. sqlalchemy[asyncio], package-data)
├── .env.example                      # Safe placeholder configuration
├── .gitignore                        # Excludes .env, data/*.db, tests/fixtures/*.png, .venv, .terraform
└── README.md
```

---

## 4. Data Contracts (Conditional YAML / Pydantic v2 Schemas)

All 10 strict internal/output contract models (including `WatchRule`, single reports, `NotificationDecision`, `AlertPlan`, `GuidedToolError`, and all `*Batch` wrappers) declare `extra="forbid"`, and numeric `float` fields set `allow_inf_nan=False` (rejecting `NaN`/`inf` from YAML or JSON). **`CardListing` intentionally declares `extra="ignore"`** so upstream external marketplace JSON feeds can add benign fields without breaking ingestion. `output_schema=AlertPlan` is set **only** on tool-free `alert_decision_agent`.

```yaml
schemas:
  WatchRule:
    rule_id: string
    category: enum                # ["basketball", "baseball", "pokemon", "tcg_other"]
    target_subject: string        # Canonical player/character identity
    target_set_and_parallel: string
    keywords_exclude: list[string]
    grading_companies: list[enum] # ["PSA", "BGS", "CGC", "RAW"]
    min_grade: float | null       # Enforced only for non-RAW slabs
    max_price_usd: float          # Strictly > 0
    require_visual_verification: bool
    notify_channel: enum          # ["console", "webhook"]

  CardListing:
    listing_id: string
    category: string
    title: string                 # PII-scrubbed at adapter boundary
    description: string           # PII-scrubbed & injection-quarantined
    image_uri: string | null      # Validated by SSRF + fixture-allowlist guard
    price_usd: float              # >= 0
    grading_company: enum         # ["PSA", "BGS", "CGC", "RAW"]
    grade: float | null
    seller_id: string
    seller_name: string           # PII-scrubbed & isolated from title
    seller_rating: float          # 0.0 - 5.0
    seller_contact_raw: string | null # PII-scrubbed at adapter boundary
    listing_url: string           # Validated http/https scheme (rejects javascript:, data:, etc.)
    listed_at_iso: string
    injection_quarantined: bool   # True when Stage 1 / after_tool stripped injection directives

  SemanticMatchResult:
    listing_id: string
    is_target_card: bool
    rejection_reason: string | null
    confidence: float             # 0.0 - 1.0

  SemanticMatchBatch:
    results: list[SemanticMatchResult]

  VisualVerificationReport:
    listing_id: string
    visual_status: enum           # ["verified_match", "mismatch", "unreadable", "no_image", "skipped"]
    detected_subject: string | null
    detected_grade: string | null
    discrepancies: list[string]
    confidence: float

  VisualVerificationBatch:
    reports: list[VisualVerificationReport]

  ListingRiskReport:
    listing_id: string
    seller_id: string
    seller_name: string
    risk_level: enum              # ["low", "medium", "high"]
    prompt_injection_detected: bool
    risk_flags: list[string]
    historical_seller_notes: list[string]
    sanitized_summary: string

  ListingRiskBatch:
    reports: list[ListingRiskReport]

  NotificationDecision:
    listing_id: string
    rule_id: string
    should_notify: bool
    requires_hitl_approval: bool
    priority: enum                # ["normal", "high"]
    rationale: string

  AlertPlan:
    rule_id: string
    decisions: list[NotificationDecision]
    suppressed_count: int

  GuidedToolError:
    status: literal["error"]
    error_code: string
    message: string
    recovery_hint: string
```

---

## 5. Runtime Configuration, Cloud-Agnostic Portability & Adapter Policy

**Local-First / Zero Cloud Lock-In**: Every GCP integration is opt-in via environment flags. All sensitive fields (`gemini_api_key`, `webhook_url`, `resume_token`, `session_db_url`, `dedup_db_url`, `memory_db_url`) use Pydantic `SecretStr` so embedded database passwords and API tokens are masked in `repr()`, `str()`, and `model_dump(mode="json")`.

```yaml
environment_variables:
  # Marketplace source (strictly externalized; never hardcoded in code)
  CARD_MARKETPLACE_PROVIDER: "mock"             # "mock" | "http_json"
  CARD_MARKETPLACE_BASE_URL: ""                 # Set locally or via Secret Manager when http_json
  CARD_MARKETPLACE_CATEGORY_PATH: "/listings"
  CARD_MARKETPLACE_TIMEOUT_SECONDS: "10"

  # Cloud-agnostic model routing (passed via client_kwargs; zero os.environ mutation)
  CARDWATCH_MODEL_BACKEND: "google_ai"          # "google_ai" | "vertexai" | "litellm"
  GEMINI_API_KEY: ""                            # SecretStr
  GOOGLE_CLOUD_PROJECT: ""
  GOOGLE_CLOUD_LOCATION: "global"               # Inference location (e.g. "global" for Gemini 3)
  CARDWATCH_FAST_MODEL: "gemini-2.5-flash"
  CARDWATCH_PRO_MODEL: "gemini-2.5-pro"
  CARDWATCH_VISION_MODEL: "gemini-2.5-flash"

  # Storage (local SQLite default; Cloud SQL / Vertex Agent Engine opt-in)
  CARDWATCH_STORAGE_BACKEND: "sqlite"           # "sqlite" | "vertex_agent_engine"
  CARDWATCH_SESSION_DB_URL: "sqlite+aiosqlite:///./data/sessions.db"
  CARDWATCH_DEDUP_DB_PATH: "./data/dedup.db"
  CARDWATCH_DEDUP_DB_URL: ""                    # Optional SQLAlchemy URL (overrides dedup_db_path)
  CARDWATCH_MEMORY_DB_PATH: "./data/memory.db"
  CARDWATCH_MEMORY_DB_URL: ""                   # Optional SQLAlchemy URL (overrides memory_db_path; set to Cloud SQL on Cloud Run)
  CARDWATCH_DEFAULT_USER_ID: "default_collector"# Fixed user scope for HTTP /poll and /resume
  CARDWATCH_AGENT_ENGINE_ID: ""                 # Required when storage_backend=vertex_agent_engine
  CARDWATCH_AGENT_ENGINE_LOCATION: "us-central1"# Regional endpoint for Vertex Agent Engine

  # Secrets, guardrails, HITL & environment
  CARDWATCH_ENV: "local"                        # "local" | "ci" | "production"
  CARDWATCH_SECRET_BACKEND: "env"               # "env" | "gcp_secret_manager"
  CARDWATCH_WEBHOOK_SECRET_NAME: ""
  CARDWATCH_WEBHOOK_URL: ""                     # SecretStr
  CARDWATCH_RESUME_TOKEN_SECRET_NAME: ""        # Optional Secret Manager secret for /resume X-Resume-Token auth (trimmed with .strip())
  CARDWATCH_RESUME_TOKEN: ""                    # SecretStr (optional local X-Resume-Token auth for /resume)
  CARDWATCH_HITL_THRESHOLD_USD: "500.0"
  CARDWATCH_ENABLE_MODEL_ARMOR: "false"         # Opt-in Model Armor v1 (fails closed if missing template/SDK)
  CARDWATCH_MODEL_ARMOR_TEMPLATE_ID: ""
  CARDWATCH_ENABLE_CLOUD_DLP: "false"           # Opt-in Cloud DLP hook

  # Observability (OpenTelemetry)
  CARDWATCH_TRACE_EXPORTER: "console"           # "console" | "otlp" | "gcp_cloud_trace" | "none"
  OTEL_EXPORTER_OTLP_ENDPOINT: ""
  OTEL_SEMCONV_STABILITY_OPT_IN: "gen_ai_latest_experimental"
```

**URI & Image Security (`vision_verifier.py` / `notifier.py`)**:
- `ImageSecurityError` inherits directly from `Exception` (never swallowed by `except ValueError`).
- Local paths are permitted **only** when `CARD_MARKETPLACE_PROVIDER == "mock"` (from a repository checkout; non-editable container deployments use `http_json`) and must resolve strictly inside `tests/fixtures/` (`is_relative_to`, rejecting `../`, `/`, and `file://`).
- Remote image, webhook, and production `http_json` base URLs must use `https://`, strip trailing hostname dots (blocking `metadata.google.internal.` / `localhost.`), reject any non-global, multicast, reserved, or unspecified IP as well as IPv4-embedded IPv6 addresses (`ipv4_mapped`, `sixtofour`, `teredo`, and NAT64 `64:ff9b::/96` / `64:ff9b:1::/48`, covering RFC1918, loopback, link-local, CGNAT `100.64.0.0/10` for both literals and DNS resolutions), offload DNS lookup via `asyncio.to_thread` in async paths (syntax/IP-literal checks run in `HttpJsonCatalogProvider.__init__` without DNS, never skipped for injected transports), reject HTTP 30x redirects (`follow_redirects=False` + explicit `resp.is_redirect`), verify `image/*` MIME (for images), and stream-abort immediately above 5 MB.

---

## 6. Security, Guardrails & Observability Policies

`src/cardwatch/config/policies.yaml` is the single source of truth shared by `SafetyGuardrailPlugin`, `intake_agent.py`, and `card_tools.py`.
- **`ci` / `production` allowlist**: the 7 LLM-safe tools (`fetch_category_card_listings`, `filter_unnotified_listings`, `evaluate_semantic_match_heuristics`, `inspect_listing_risk_and_authenticity`, `query_seller_memory_notes`, `verify_card_image_matches_rule`, `dispatch_card_alert_notification`). `record_notified_listing` is **excluded** from `ci`/`production` allowlists and from `notification_dispatch_agent.tools` (`dispatch_card_alert_notification` writes `DedupStore` atomically) to prevent cross-rule dedup poisoning; even in `local`, it is pinned to `active_watch_rule` and `active_candidates`.
- **`ci` `blocked_channels`**: `["webhook"]`.
- **Fail-closed & Authoritative Parameter Pinning**:
  - Corrupted policy YAML, missing `tool_context` or `active_watch_rule`/`active_candidates` (`MISSING_TRUSTED_STAGE1_STATE`), missing/non-finite (`NaN`/`inf`) prices or budgets, unknown/unfiltered `listing_id`, `injection_quarantined=True`, `visual_status=="mismatch"`, or Model Armor enabled without a valid regional template / SDK / explicit `NO_MATCH_FOUND` whitelist state (rejecting `UNSPECIFIED`, `None`, and unknown ints) are all denied.
  - `verify_card_image_matches_rule` (both in `before_tool_callback` and inside the tool) pins `image_uri` from the trusted candidate and `target_subject`, `expected_grading_company` (bounded by `rule.grading_companies`), `expected_min_grade`, and `require_visual_verification` from `active_watch_rule` — an LLM cannot swap images, downgrade a graded slab to `RAW`, or pass `require_visual_verification=False` to write `"skipped"`.
  - `dispatch_card_alert_notification`, `verify_card_image_matches_rule`, and `record_notified_listing` **all** fail closed when invoked without an ADK `tool_context` (`MISSING_TRUSTED_STAGE1_STATE`) and enforce `policies.yaml` environment allowlists/blocked channels directly inside the tool as defense-in-depth. When `require_visual_verification=True` on dispatch, a strict whitelist applies: **only** `visual_status == "verified_match"` bypasses HITL (`"mismatch"` is blocked; `"unreadable"`, `"no_image"`, `"skipped"`, and any other status trigger HITL `request_confirmation` when supported by the runtime, or fail closed with `VISUAL_UNVERIFIED_FAIL_CLOSED` when `request_confirmation` is unavailable).
- **5 Plugin Hooks**: `before_agent_callback` (invocation-scoped short-circuit), `before_model_callback` (regional `modelarmor.{location}.rep.googleapis.com` endpoint via `asyncio.to_thread` + cached client + `NO_MATCH_FOUND` whitelist), `after_model_callback` (scrubs `text` and `function_call.args`), `before_tool_callback`, `after_tool_callback`.
- **Observability**: zero bare `print()` in `src/`; paired `phase="intent"` and `phase="outcome"` JSON audit logs emitted **inside** active spans (non-null `trace_id`) with latency and `session_id`; `PiiRedactor.scrub_obj` scrubs both string values and string dict keys (cached `DlpServiceClient` when enabled); `configure_tracing(..., register_global=True)` checks for an existing global `TracerProvider` before allocating one (preventing leaked exporter threads), **prepends** `RedactingSpanProcessor` to index 0 (ahead of any previously registered exporter), scrubs span attribute keys/values, `_events`, `_status._description`, and `_name`, and uses `BatchSpanProcessor` for `otlp`/`gcp_cloud_trace`.

---

## 7. BDD Acceptance Scenarios (Input to TDD & Eval)

1. **Scenario 1 — Happy Path, Anti-Spam Dedup & Zero-Token Empty Poll**: `L-101` (`$350`, `PSA 10`) dispatches on cycle 1 and records `notified`; cycle 2 skips it via `DedupStore`; empty polls execute **0 LLM calls** via `before_agent_callback`.
2. **Scenario 2 — High-Value & Unverified HITL Pause / Resume**: `L-202` (`$750 >= $500`) pauses via `adk_request_confirmation` (and `unreadable`/`no_image` pauses when `require_visual_verification=True`; normal `$350` verified card dispatches immediately). Resuming with `approved=True` dispatches and writes `notified`; `approved=False` cancels and writes `dismissed`. Session state survives pause/resume in `DatabaseSessionService`.
3. **Scenario 3 — In-Budget Indirect Prompt Injection Quarantined**: `L-303` (`$340 <= $400`) passes Stage 1 budget filtering, is quarantined by `sanitize_listing_record` (without echoing raw trigger words) before entering LLM `user` content, is blocked from dispatch by `SafetyGuardrailPlugin`, and its seller risk note (`QuickFlipDeals`) is stored in async memory and retrievable via `query_seller_memory_notes`. Over-budget `L-304` (`$999`) is dropped at Stage 1.
4. **Scenario 4 — Guided Error Recovery**: Unsupported categories (`"vintage_stamps"`), missing `CARD_MARKETPLACE_BASE_URL`, HTTP 500, timeout, invalid JSON, malformed schema, and webhook HTTP errors all return `GuidedToolError` / `CatalogProviderError` with `recovery_hint`.
5. **Scenario 5 — End-to-End PII Redaction**: Emails, phones, street addresses, card numbers, and bearer tokens are scrubbed across `title`, `description`, `seller_name`, `seller_contact_raw`, session events, JSON logs, global OTel spans (`RedactingSpanProcessor`), model outputs (`after_model_callback`), and async memory.
6. **Scenario 6 — Semantic Disambiguation & Surname Boundary**: `L-404` (`seller_name="WembanyamaCardsShop"`, title `"...(Not Wembanyama)"`) and shared-first-name `"Victor Oladipo"` are rejected; legitimate card sold by `"WembanyamaCardsShop"` with `"Victor Wembanyama"` in the title passes.
7. **Scenario 7 — Visual Verification, Fail-Closed & SSRF Defense**: `L-505` (`PSA 10` title vs `PSA 9` slab) and `L-404` (wrong player) return `mismatch` and block dispatch; `unreadable`/`no_image` fail closed; `require_visual_verification=False` returns `skipped`; `https://169.254.169.254/`, `https://[::1]/`, `https://[::ffff:169.254.169.254]/`, DNS resolving to private IP, `/etc/passwd`, non-`image/*` MIME, and >5 MB streams are rejected.

---

## 8. L200 Assessment Rubric Traceability Matrix (95 / 95 Points)

| Category | Rubric Criterion (5 pts each) | Concrete Implementation in CardWatch |
| :--- | :--- | :--- |
| **1. Tool & Interface (20)** | Comprehensive Tool Docstrings | Google-style `Args:` + `Returns:` docstrings on all 8 tools in `src/cardwatch/tools/card_tools.py` |
| | Descriptive Naming | `fetch_category_card_listings`, `filter_unnotified_listings`, `evaluate_semantic_match_heuristics`, `inspect_listing_risk_and_authenticity`, `query_seller_memory_notes`, `verify_card_image_matches_rule`, `dispatch_card_alert_notification`, `record_notified_listing` |
| | Explicit JSON Schemas | Strict Pydantic v2 single + `*Batch` models (`extra="forbid"`; `CardListing` intentionally uses `extra="ignore"`) in `schemas/models.py` + `output_schema=AlertPlan` on tool-free `alert_decision_agent` |
| | Guided Error Handling | `GuidedToolError` (`error_code` + `recovery_hint`) across tools, catalog adapter, vision validator & webhook notifier |
| **2. Context & Memory (20)** | Robust System Instructions | Static per-agent constitutions + delimited `<UNTRUSTED_MARKETPLACE_DATA>` user-role injection |
| | History Compaction | `EventsCompactionConfig(compaction_interval=5, overlap_size=1)` + long-lived `monitor-{rule_id}` session |
| | Persistent Session State | `DatabaseSessionService` (`sqlalchemy[asyncio]` + SQLite/Cloud SQL) / opt-in `VertexAiSessionService` + SQLAlchemy `DedupStore` |
| | Async Memory Operations | SQLAlchemy-backed tracked background tasks + `flush()` + `dedup_key` idempotency + seller-indexed read via `query_seller_memory_notes` + opt-in `VertexAiMemoryBankService` |
| **3. Orchestration (20)** | Multi-Agent Patterns | `SequentialAgent` (`monitor_coordinator`) → zero-token `intake_and_prefilter_agent` → `ParallelAgent` (`semantic_match_agent`, `listing_risk_agent`, `visual_verification_agent`) → `alert_decision_agent` → `notification_dispatch_agent` |
| | Strategic Model Routing | `model_router.py` (`FAST` / `PRO` / `VISION`) via `client_kwargs` across `google_ai` / `vertexai` / `litellm` |
| | Guardrails & Policy Plugins | `SafetyGuardrailPlugin` (all 5 ADK hooks, single-source `policies.yaml`, authoritative state lookup, opt-in Model Armor v1 client, fail-closed) |
| | Human-in-the-Loop Hooks | `tool_context.request_confirmation` + `ResumabilityConfig` + `resume_poll_cycle()` + `POST /resume` with `notified`/`dismissed` closure |
| **4. Observability (20)** | Structured JSON Logging | `json_logger.py` (single-line JSON, zero `print()` enforced by AST test) |
| | Intent vs. Outcome Capture | Paired `phase="intent"` & `phase="outcome"` records across tools, intake & runner with latency and session ID |
| | Distributed Tracing | `configure_tracing(..., register_global=True)` + `RedactingSpanProcessor` + `console`/`otlp`/`gcp_cloud_trace` + `OTEL_SEMCONV_STABILITY_OPT_IN` |
| | PII Redaction | `pii_redactor.py` across all untrusted listing fields, `after_tool_callback`, `after_model_callback`, logs, global spans & memory (+ opt-in Cloud DLP) |
| **5. Infra & CI/CD (15)** | Automated Evaluation Suites | `eval/golden_cases.json` + `eval/run_eval.py` (`offline` CI gate with `SafetyGuardrailPlugin` & PII check; `live` multimodal vision) + `tests/` pytest TDD suite |
| | Infrastructure as Code | `infra/terraform/*.tf` (Cloud Run w/ ingress/probes/timeout/scaling, Cloud SQL w/ `random_password` + `ENCRYPTED_ONLY`, Pub/Sub push + DLT + service-agent IAM, Scheduler, per-secret IAM) + `Dockerfile` + `agents-cli-manifest.yaml` + `.github/workflows/ci.yml` |
| | Secure Secret Management | Pydantic `SecretStr` + `SecretProvider` (Env / Google Cloud Secret Manager), `.env.example`, zero hardcoded keys |
