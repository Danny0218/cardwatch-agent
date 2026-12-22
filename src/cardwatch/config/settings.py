"""Cloud-agnostic settings, SecretStr handling, Secret Manager integration, and rule loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from cardwatch.schemas.models import WatchRule

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PACKAGE_ROOT / "config"
PROJECT_ROOT = PACKAGE_ROOT.parent.parent


class CardWatchSettings(BaseSettings):
    """Runtime settings with local-first defaults and opt-in GCP cloud backends."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Marketplace provider (zero hardcoded third-party URLs)
    marketplace_provider: Literal["mock", "http_json"] = Field(default="mock", alias="CARD_MARKETPLACE_PROVIDER")
    marketplace_base_url: str = Field(default="", alias="CARD_MARKETPLACE_BASE_URL")
    marketplace_category_path: str = Field(default="/listings", alias="CARD_MARKETPLACE_CATEGORY_PATH")
    marketplace_timeout_seconds: float = Field(
        default=10.0, gt=0.0, allow_inf_nan=False, alias="CARD_MARKETPLACE_TIMEOUT_SECONDS"
    )

    # Cloud-agnostic LLM routing
    model_backend: Literal["google_ai", "vertexai", "litellm"] = Field(
        default="google_ai", alias="CARDWATCH_MODEL_BACKEND"
    )
    gemini_api_key: SecretStr = Field(default=SecretStr(""), alias="GEMINI_API_KEY")
    google_cloud_project: str = Field(default="", alias="GOOGLE_CLOUD_PROJECT")
    google_cloud_location: str = Field(default="global", alias="GOOGLE_CLOUD_LOCATION")
    fast_model: str = Field(default="gemini-2.5-flash", alias="CARDWATCH_FAST_MODEL")
    pro_model: str = Field(default="gemini-2.5-pro", alias="CARDWATCH_PRO_MODEL")
    vision_model: str = Field(default="gemini-2.5-flash", alias="CARDWATCH_VISION_MODEL")

    # Persistence (local SQLite by default; optional Vertex Agent Engine)
    storage_backend: Literal["sqlite", "vertex_agent_engine"] = Field(
        default="sqlite", alias="CARDWATCH_STORAGE_BACKEND"
    )
    session_db_url: SecretStr = Field(
        default=SecretStr("sqlite+aiosqlite:///./data/sessions.db"),
        alias="CARDWATCH_SESSION_DB_URL",
    )
    dedup_db_path: str = Field(default="./data/dedup.db", alias="CARDWATCH_DEDUP_DB_PATH")
    dedup_db_url: SecretStr = Field(default=SecretStr(""), alias="CARDWATCH_DEDUP_DB_URL")
    memory_db_path: str = Field(default="./data/memory.db", alias="CARDWATCH_MEMORY_DB_PATH")
    memory_db_url: SecretStr = Field(default=SecretStr(""), alias="CARDWATCH_MEMORY_DB_URL")
    default_user_id: str = Field(default="default_collector", alias="CARDWATCH_DEFAULT_USER_ID")
    agent_engine_id: str = Field(default="", alias="CARDWATCH_AGENT_ENGINE_ID")
    agent_engine_location: str = Field(default="us-central1", alias="CARDWATCH_AGENT_ENGINE_LOCATION")

    # Secrets, guardrails & HITL
    secret_backend: Literal["env", "gcp_secret_manager"] = Field(default="env", alias="CARDWATCH_SECRET_BACKEND")
    webhook_secret_name: str = Field(default="", alias="CARDWATCH_WEBHOOK_SECRET_NAME")
    webhook_url: SecretStr = Field(default=SecretStr(""), alias="CARDWATCH_WEBHOOK_URL")
    resume_token_secret_name: str = Field(default="", alias="CARDWATCH_RESUME_TOKEN_SECRET_NAME")
    resume_token: SecretStr = Field(default=SecretStr(""), alias="CARDWATCH_RESUME_TOKEN")
    environment: Literal["local", "ci", "production"] = Field(default="local", alias="CARDWATCH_ENV")
    hitl_threshold_usd: float = Field(
        default=500.0, ge=0.0, allow_inf_nan=False, alias="CARDWATCH_HITL_THRESHOLD_USD"
    )
    enable_model_armor: bool = Field(default=False, alias="CARDWATCH_ENABLE_MODEL_ARMOR")
    model_armor_template_id: str = Field(default="", alias="CARDWATCH_MODEL_ARMOR_TEMPLATE_ID")
    enable_cloud_dlp: bool = Field(default=False, alias="CARDWATCH_ENABLE_CLOUD_DLP")

    # Observability
    trace_exporter: Literal["console", "otlp", "gcp_cloud_trace", "none"] = Field(
        default="console", alias="CARDWATCH_TRACE_EXPORTER"
    )
    otlp_endpoint: str = Field(default="", alias="OTEL_EXPORTER_OTLP_ENDPOINT")

    @property
    def resolved_session_url(self) -> str:
        """Return unwrapped SQLAlchemy session DB URL."""
        return self.session_db_url.get_secret_value().strip()

    @property
    def resolved_dedup_url(self) -> str:
        """Return explicit SQLAlchemy DB URL when set, else local SQLite path URL."""
        raw = self.dedup_db_url.get_secret_value().strip()
        if raw:
            return raw
        return f"sqlite:///{self.dedup_db_path}"

    @property
    def resolved_memory_url(self) -> str:
        """Return explicit SQLAlchemy memory DB URL when set, else local SQLite path URL."""
        raw = self.memory_db_url.get_secret_value().strip()
        if raw:
            return raw
        return f"sqlite:///{self.memory_db_path}"


class SecretProvider:
    """Secure secret lookup backed by environment variables or GCP Secret Manager.

    Never hardcodes API keys or webhook URLs. Defaults to local environment variables
    so the project runs cleanly outside GCP, and switches seamlessly to Google Cloud
    Secret Manager when `CARDWATCH_SECRET_BACKEND=gcp_secret_manager`.
    """

    def __init__(self, settings: CardWatchSettings | None = None) -> None:
        self._settings = settings or CardWatchSettings()
        self._sm_client: object | None = None

    def get_secret(self, name: str, version: str = "latest") -> str | None:
        """Retrieve a secret value by name from the configured backend."""
        if self._settings.secret_backend == "gcp_secret_manager":
            return self._fetch_from_gcp_secret_manager(name=name, version=version)

        # Local-first environment lookup (also supports SecretStr fields on settings)
        env_val = os.getenv(name)
        if env_val:
            return env_val
        if name == "GEMINI_API_KEY":
            raw = self._settings.gemini_api_key.get_secret_value()
            return raw or None
        if name == "CARDWATCH_WEBHOOK_URL":
            raw = self._settings.webhook_url.get_secret_value()
            return raw or None
        if name == "CARDWATCH_RESUME_TOKEN":
            raw = self._settings.resume_token.get_secret_value()
            return raw or None
        return None

    def _fetch_from_gcp_secret_manager(self, name: str, version: str = "latest") -> str | None:
        """Fetch a secret payload from Google Cloud Secret Manager (opt-in `[gcp]` extra)."""
        if not self._settings.google_cloud_project:
            raise ValueError("GOOGLE_CLOUD_PROJECT must be set when CARDWATCH_SECRET_BACKEND=gcp_secret_manager")
        if self._sm_client is None:
            from google.cloud import secretmanager  # type: ignore[import-not-found]

            self._sm_client = secretmanager.SecretManagerServiceClient()
        resource_name = f"projects/{self._settings.google_cloud_project}/secrets/{name}/versions/{version}"
        response = self._sm_client.access_secret_version(request={"name": resource_name})  # type: ignore[attr-defined]
        return response.payload.data.decode("utf-8")


def load_watch_rules(rules_path: Path | None = None) -> list[WatchRule]:
    """Load and validate WatchRule definitions from YAML."""
    target = rules_path or (CONFIG_DIR / "watch_rules.yaml")
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return [WatchRule.model_validate(item) for item in raw.get("rules", [])]
