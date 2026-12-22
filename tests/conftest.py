"""Shared pytest fixtures delegating synthetic slab generation to cardwatch.adapters."""

from __future__ import annotations

from pathlib import Path

import pytest

from cardwatch.adapters.fixture_generator import DEFAULT_FIXTURES_DIR, ensure_synthetic_card_images


@pytest.fixture(scope="session", autouse=True)
def synthetic_card_images() -> dict[str, Path]:
    """Ensure synthetic slab PNG fixtures exist without overwriting existing files."""
    return ensure_synthetic_card_images(DEFAULT_FIXTURES_DIR, overwrite=False)


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Configure local-first, zero-GCP env vars pointing to temp SQLite databases."""
    for host_var in (
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_GENAI_USE_ENTERPRISE",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "CARDWATCH_ENABLE_CLOUD_DLP",
        "CARDWATCH_ENABLE_MODEL_ARMOR",
        "CARDWATCH_MODEL_ARMOR_TEMPLATE_ID",
        "CARDWATCH_AGENT_ENGINE_ID",
        "CARDWATCH_AGENT_ENGINE_LOCATION",
        "CARDWATCH_WEBHOOK_URL",
        "CARDWATCH_WEBHOOK_SECRET_NAME",
        "CARDWATCH_RESUME_TOKEN",
        "CARDWATCH_RESUME_TOKEN_SECRET_NAME",
        "CARDWATCH_DEFAULT_USER_ID",
        "CARDWATCH_DEDUP_DB_URL",
        "CARDWATCH_MEMORY_DB_URL",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "GOOGLE_API_KEY",
    ):
        monkeypatch.delenv(host_var, raising=False)

    monkeypatch.setenv("CARD_MARKETPLACE_PROVIDER", "mock")
    monkeypatch.setenv("CARD_MARKETPLACE_BASE_URL", "")
    monkeypatch.setenv("CARDWATCH_MODEL_BACKEND", "google_ai")
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder-not-real")
    monkeypatch.setenv("CARDWATCH_STORAGE_BACKEND", "sqlite")
    monkeypatch.setenv("CARDWATCH_SESSION_DB_URL", f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}")
    monkeypatch.setenv("CARDWATCH_DEDUP_DB_PATH", str(tmp_path / "dedup.db"))
    monkeypatch.setenv("CARDWATCH_MEMORY_DB_PATH", str(tmp_path / "memory.db"))
    monkeypatch.setenv("CARDWATCH_SECRET_BACKEND", "env")
    monkeypatch.setenv("CARDWATCH_TRACE_EXPORTER", "none")
    monkeypatch.setenv("CARDWATCH_ENV", "local")
    monkeypatch.setenv("CARDWATCH_HITL_THRESHOLD_USD", "500.0")
    return tmp_path
