"""TDD tests for DedupStore, AsyncMemoryPipeline, CatalogProviders, and Notifier adapters."""

from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path

import httpx
import pytest

from cardwatch.adapters.catalog_provider import (
    CatalogProviderError,
    HttpJsonCatalogProvider,
    MockCatalogProvider,
    create_catalog_provider,
)
from cardwatch.adapters.notifier import send_console_notification, send_webhook_notification
from cardwatch.config.settings import CardWatchSettings
from cardwatch.observability.json_logger import JsonAuditLogger
from cardwatch.storage.dedup_store import DedupStore
from cardwatch.storage.memory_pipeline import AsyncMemoryPipeline


def test_scenario_1_and_2_dedup_store_persists_isolates_rules_and_normalizes_async_url(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "dedup.db"
    # Async SQLite URL is automatically normalized for sync SQLAlchemy engine
    store1 = DedupStore(f"sqlite+aiosqlite:///{db_path}")
    assert store1.is_processed("L-101", "rule-a") is False

    store1.mark_status("L-101", "rule-a", status="notified", title="Wemby", price_usd=350.0)
    store1.mark_status("L-202", "rule-b", status="dismissed", title="Auto", price_usd=750.0)
    store1.close()

    store2 = DedupStore(db_path)
    assert store2.get_status("L-101", "rule-a") == "notified"
    assert store2.get_status("L-202", "rule-b") == "dismissed"
    assert store2.is_processed("L-101", "rule-b") is False  # multi-rule isolation
    store2.mark_status("L-101", "rule-a", status="dismissed", title="Updated", price_usd=350.0)
    assert store2.get_status("L-101", "rule-a") == "dismissed"
    assert store2.filter_new_ids(["L-101", "L-505"], "rule-a") == ["L-505"]
    assert len(store2.list_records(rule_id="rule-a")) == 1
    store2.close()


@pytest.mark.asyncio
async def test_async_memory_pipeline_writes_flushes_reopens_and_scrubs_pii(tmp_path: Path) -> None:
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'memory.db'}"
    pipeline = AsyncMemoryPipeline(db_path_or_url=db_url)
    task = pipeline.schedule_background_consolidation(
        user_id="collector-1",
        session_id="monitor-r1",
        summary_text="Seller QuickFlipDeals (S-003) flagged. Contact bob@example.com / +1-415-555-0199.",
        tags=["seller_risk", "S-003"],
        dedup_key="inv-1:seller:L-303",
    )
    # Duplicate dedup_key is ignored idempotently
    pipeline.schedule_background_consolidation(
        user_id="collector-1",
        session_id="monitor-r1",
        summary_text="Duplicate write for same invocation",
        tags=["seller_risk"],
        dedup_key="inv-1:seller:L-303",
    )
    assert isinstance(task, asyncio.Task)
    await pipeline.flush()
    pipeline.close()

    reopened = AsyncMemoryPipeline(db_path=tmp_path / "memory.db")
    # Case-insensitive .ilike search
    records = await reopened.search_memories(user_id="collector-1", query="quickflipdeals")
    assert len(records) == 1
    assert "bob@example.com" not in records[0]["content"]
    assert "415-555-0199" not in records[0]["content"]
    assert "[REDACTED_EMAIL]" in records[0]["content"]
    # Wildcard escaping: '%', '_', and '\\' must NOT act as unescaped SQL wildcards
    for wild in ("%", "QuickFlip_eals", "\\"):
        assert await reopened.search_memories(user_id="collector-1", query=wild) == []
    # Composite (user_id, dedup_key): another user can reuse the same dedup_key without collision
    reopened.schedule_background_consolidation(
        user_id="collector-2",
        session_id="monitor-r1",
        summary_text="Separate collector note",
        tags=["seller_risk"],
        dedup_key="inv-1:seller:L-303",
    )
    await reopened.flush()
    assert len(await reopened.search_memories(user_id="collector-2", query="Separate")) == 1
    reopened.close()


@pytest.mark.asyncio
async def test_scenario_4_and_5_catalog_providers_scrub_all_fields_and_guide_all_errors(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_provider = MockCatalogProvider()
    listings = await mock_provider.fetch_listings(category="basketball")
    l101 = next(item for item in listings if item.listing_id == "L-101")
    assert "seller.mint@example.com" not in (l101.seller_contact_raw or "")

    with pytest.raises(CatalogProviderError) as exc_info:
        await mock_provider.fetch_listings(category="vintage_stamps")
    assert exc_info.value.error_code == "UNKNOWN_CATEGORY"
    assert "basketball" in exc_info.value.recovery_hint

    # PII embedded in title, description, AND seller_name is scrubbed at ingestion boundary
    leaky_payload = [
        {
            "listing_id": "EXT-1",
            "category": "pokemon",
            "title": "Charizard ex - email me at title@example.com",
            "description": "Call +1-415-555-0199 or visit 123 Market St, San Francisco, CA",
            "image_uri": None,
            "price_usd": 255.0,
            "grading_company": "PSA",
            "grade": 10.0,
            "seller_id": "EXT-S1",
            "seller_name": "shop_owner@example.com",
            "seller_rating": 4.9,
            "seller_contact_raw": "raw@example.com",
            "listing_url": "https://public-feed.example.test/listings/EXT-1",
            "listed_at_iso": "2026-12-22T02:00:00Z",
        }
    ]
    http_provider = HttpJsonCatalogProvider(
        base_url="https://public-feed.example.test",
        category_path="/api/listings",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text=json.dumps(leaky_payload))),
    )
    ext = await http_provider.fetch_listings(category="pokemon")
    blob = ext[0].model_dump_json()
    for leaked in ("title@example.com", "415-555-0199", "123 Market St", "shop_owner@example.com", "raw@example.com"):
        assert leaked not in blob

    # Missing base URL
    monkeypatch.setenv("CARD_MARKETPLACE_PROVIDER", "http_json")
    monkeypatch.setenv("CARD_MARKETPLACE_BASE_URL", "")
    with pytest.raises(CatalogProviderError) as cfg_err:
        create_catalog_provider(CardWatchSettings())
    assert cfg_err.value.error_code == "MISSING_BASE_URL"

    # Production environment rejects HTTP or private-IP base URLs (even with transport!) without DNS in __init__
    dns_calls = 0

    def _counting_dns(host, port, *a, **kw):
        nonlocal dns_calls
        dns_calls += 1
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", _counting_dns)
    monkeypatch.setenv("CARDWATCH_ENV", "production")
    for bad_base in ("http://public-feed.example.test", "https://127.0.0.1", "https://100.64.0.1", "ftp://bad"):
        monkeypatch.setenv("CARD_MARKETPLACE_BASE_URL", bad_base)
        with pytest.raises(CatalogProviderError) as unsafe_err:
            create_catalog_provider(CardWatchSettings())
        assert unsafe_err.value.error_code == "UNSAFE_BASE_URL"
    with pytest.raises(CatalogProviderError) as injected_err:
        HttpJsonCatalogProvider(
            base_url="http://169.254.169.254",
            require_public_https=True,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text="[]")),
        )
    assert injected_err.value.error_code == "UNSAFE_BASE_URL"

    prod_prov = HttpJsonCatalogProvider(
        base_url="https://public-feed.example.test",
        require_public_https=True,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(302, headers={"location": "http://169.254.169.254/"})
        ),
    )
    assert dns_calls == 0  # __init__ did NOT perform blocking DNS lookup
    with pytest.raises(CatalogProviderError) as redir_err:
        await prod_prov.fetch_listings(category="pokemon")
    assert dns_calls == 1 and redir_err.value.error_code == "UNSAFE_BASE_URL"
    monkeypatch.setenv("CARDWATCH_ENV", "local")

    # HTTP 500, timeout, invalid JSON string, malformed non-list, and Pydantic ValidationError
    for transport, expected_code in (
        (httpx.MockTransport(lambda req: httpx.Response(500, text="err")), "PROVIDER_HTTP_ERROR"),
        (httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("timeout"))), "PROVIDER_TIMEOUT"),
        (httpx.MockTransport(lambda req: httpx.Response(200, text="not-valid-json{")), "INVALID_JSON_FEED"),
        (httpx.MockTransport(lambda req: httpx.Response(200, text='{"not_items": 1}')), "MALFORMED_FEED"),
        (
            httpx.MockTransport(lambda req: httpx.Response(200, text='[{"category":"pokemon","price_usd":-9}]')),
            "INVALID_LISTING_SCHEMA",
        ),
    ):
        prov = HttpJsonCatalogProvider(base_url="https://public-feed.example.test", transport=transport)
        with pytest.raises(CatalogProviderError) as err:
            await prov.fetch_listings(category="pokemon")
        assert err.value.error_code == expected_code


def test_notifier_console_webhook_http_error_and_ssrf_guard(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    from cardwatch.adapters import notifier as notifier_mod

    stream = io.StringIO()
    test_logger = JsonAuditLogger(name="test.notifier", stream=stream)
    monkeypatch.setattr(notifier_mod, "get_audit_logger", lambda: test_logger)

    assert send_console_notification({"listing_id": "L-101"}, session_id="sess-99")["delivered"] is True
    assert json.loads(stream.getvalue().strip())["session_id"] == "sess-99"

    missing = send_webhook_notification({"listing_id": "L-101"}, settings=CardWatchSettings())
    assert missing["delivered"] is False and missing["error_code"] == "MISSING_WEBHOOK_URL"

    # SecretProvider exception returns structured SECRET_LOOKUP_FAILED instead of crashing
    monkeypatch.setenv("CARDWATCH_SECRET_BACKEND", "gcp_secret_manager")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "")
    sec_err = send_webhook_notification({"listing_id": "L-101"}, settings=CardWatchSettings())
    assert sec_err["delivered"] is False and sec_err["error_code"] == "SECRET_LOOKUP_FAILED"
    monkeypatch.setenv("CARDWATCH_SECRET_BACKEND", "env")

    # SSRF private webhook blocked
    monkeypatch.setenv("CARDWATCH_WEBHOOK_URL", "https://169.254.169.254/hook")
    ssrf = send_webhook_notification({"listing_id": "L-101"}, settings=CardWatchSettings())
    assert ssrf["delivered"] is False and ssrf["error_code"] == "UNSAFE_WEBHOOK_URL"

    # Monkeypatch DNS to a public IP for safe HTTPS webhook tests
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    monkeypatch.setenv("CARDWATCH_WEBHOOK_URL", "https://hooks.example.test/notify")
    ok = send_webhook_notification(
        {"listing_id": "L-101"},
        settings=CardWatchSettings(),
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text="ok")),
    )
    assert ok["delivered"] is True and ok["http_status"] == 200

    # HTTP 302 redirect on webhook is blocked as UNSAFE_WEBHOOK_URL
    redir = send_webhook_notification(
        {"listing_id": "L-101"},
        settings=CardWatchSettings(),
        transport=httpx.MockTransport(
            lambda req: httpx.Response(302, headers={"location": "http://169.254.169.254/"})
        ),
    )
    assert redir["delivered"] is False and redir["error_code"] == "UNSAFE_WEBHOOK_URL"

    # Webhook HTTP 500 returns guided error dict (does not crash)
    fail = send_webhook_notification(
        {"listing_id": "L-101"},
        settings=CardWatchSettings(),
        transport=httpx.MockTransport(lambda req: httpx.Response(500, text="boom")),
    )
    assert fail["delivered"] is False and fail["error_code"] == "WEBHOOK_HTTP_ERROR"
    assert "notify_channel='console'" not in fail["recovery_hint"]


def test_fixture_generator_overwrite_false_preserves_existing_file(tmp_path: Path) -> None:
    from cardwatch.adapters.fixture_generator import ensure_synthetic_card_images

    created = ensure_synthetic_card_images(tmp_path, overwrite=False)
    sample_path = next(iter(created.values()))
    sample_path.write_bytes(b"custom-sentinel")
    ensure_synthetic_card_images(tmp_path, overwrite=False)
    assert sample_path.read_bytes() == b"custom-sentinel"


@pytest.mark.asyncio
async def test_analyze_card_image_multimodal_genai_and_litellm_branches(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    from types import ModuleType, SimpleNamespace

    from cardwatch.adapters.vision_verifier import analyze_card_image_multimodal

    # 1. litellm branch
    monkeypatch.setenv("CARDWATCH_MODEL_BACKEND", "litellm")
    monkeypatch.setenv("CARDWATCH_VISION_MODEL", "openai/gpt-4o-mini")

    async def _fake_acompletion(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "detected_subject": "Victor Wembanyama",
                                "detected_grade": "PSA 10",
                                "is_readable": True,
                                "confidence": 0.99,
                            }
                        )
                    )
                )
            ]
        )

    fake_ll = ModuleType("litellm")
    fake_ll.acompletion = _fake_acompletion  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", fake_ll)
    res_ll = await analyze_card_image_multimodal(
        image_bytes=b"\x89PNG",
        mime_type="image/png",
        target_subject="Victor Wembanyama",
        expected_grade="PSA 10",
        settings=CardWatchSettings(),
    )
    assert res_ll["detected_grade"] == "PSA 10"

    # 2. google_ai genai branch
    monkeypatch.setenv("CARDWATCH_MODEL_BACKEND", "google_ai")
    from google import genai

    class _FakeAioModels:
        async def generate_content(self, **kwargs):
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "detected_subject": "Victor Wembanyama",
                        "detected_grade": "PSA 9",
                        "is_readable": True,
                        "confidence": 0.92,
                    }
                )
            )

    class _FakeClient:
        def __init__(self, **kwargs) -> None:
            self.aio = SimpleNamespace(models=_FakeAioModels())

    monkeypatch.setattr(genai, "Client", _FakeClient)
    res_ga = await analyze_card_image_multimodal(
        image_bytes=b"\x89PNG",
        mime_type="image/png",
        target_subject="Victor Wembanyama",
        expected_grade="PSA 10",
        settings=CardWatchSettings(),
    )
    assert res_ga["detected_grade"] == "PSA 9"
