"""TDD tests for Pydantic v2 schemas, SecretStr config, SecretProvider, ModelRouter, and AST hygiene."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from google.adk.models.google_llm import Gemini
from pydantic import ValidationError

from cardwatch.agents.model_router import ModelRouter, ModelTier
from cardwatch.config.settings import (
    PACKAGE_ROOT,
    CardWatchSettings,
    SecretProvider,
    load_watch_rules,
)
from cardwatch.schemas.models import (
    AlertPlan,
    CardListing,
    GuidedToolError,
    ListingRiskBatch,
    ListingRiskReport,
    NotificationDecision,
    SemanticMatchBatch,
    SemanticMatchResult,
    VisualVerificationBatch,
    VisualVerificationReport,
    WatchRule,
)


def test_watch_rule_schema_validates_strict_constraints() -> None:
    rule = WatchRule(
        rule_id="nba-prizm-silver-psa10",
        category="basketball",
        target_subject="Victor Wembanyama",
        target_set_and_parallel="2023 Panini Prizm Silver",
        grading_companies=["PSA", "RAW"],
        min_grade=10.0,
        max_price_usd=400.0,
        require_visual_verification=True,
        notify_channel="console",
    )
    assert rule.matches_grade("PSA", 10.0) is True
    assert rule.matches_grade("PSA", 9.0) is False
    assert rule.matches_grade("PSA", None) is False
    assert rule.matches_grade("BGS", 10.0) is False
    assert rule.matches_grade("RAW", None) is True

    for bad_budget in (0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            WatchRule(
                rule_id="bad-budget",
                category="basketball",
                target_subject="Victor Wembanyama",
                target_set_and_parallel="2023 Prizm",
                grading_companies=["PSA"],
                max_price_usd=bad_budget,
            )

    with pytest.raises(ValidationError):
        WatchRule(
            rule_id="bad-category",
            category="vintage_stamps",  # type: ignore[arg-type]
            target_subject="Penny Black",
            target_set_and_parallel="1840",
            grading_companies=["PSA"],
            max_price_usd=100.0,
        )


def test_card_listing_isolates_seller_name_and_validates_bounds() -> None:
    listing = CardListing(
        listing_id="L-101",
        category="basketball",
        title="2023 Panini Prizm Silver Victor Wembanyama #136 PSA 10",
        description="Clean slab",
        image_uri="tests/fixtures/card_L101_psa10_wemby.png",
        price_usd=350.0,
        grading_company="PSA",
        grade=10.0,
        seller_id="S-001",
        seller_name="MintSlabCollector",
        seller_rating=4.9,
        listing_url="https://marketplace.example.test/listings/L-101",
        listed_at_iso="2026-12-22T01:00:00Z",
    )
    assert listing.seller_name == "MintSlabCollector"
    assert listing.injection_quarantined is False

    for bad_price in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            CardListing(
                listing_id="L-inf",
                category="basketball",
                title="Bad Price",
                description="",
                price_usd=bad_price,
                grading_company="PSA",
                seller_id="S-1",
                seller_name="Test",
                seller_rating=4.9,
                listing_url="https://marketplace.example.test/bad",
                listed_at_iso="2026-12-22T01:00:00Z",
            )

    with pytest.raises(ValidationError):
        CardListing(
            listing_id="L-xss",
            category="basketball",
            title="Bad URL",
            description="",
            price_usd=100.0,
            grading_company="PSA",
            seller_id="S-1",
            seller_name="Test",
            seller_rating=4.9,
            listing_url="javascript:alert(1)",
            listed_at_iso="2026-12-22T01:00:00Z",
        )

    with pytest.raises(ValidationError):
        CardListing(
            listing_id="L-bad",
            category="basketball",
            title="Invalid rating",
            description="",
            price_usd=100.0,
            grading_company="PSA",
            seller_id="S-1",
            seller_name="Test",
            seller_rating=6.5,
            listing_url="https://marketplace.example.test/bad",
            listed_at_iso="2026-12-22T01:00:00Z",
        )


def test_verification_batch_and_alert_plan_schemas_enforce_extra_forbid() -> None:
    sem = SemanticMatchResult(
        listing_id="L-404",
        is_target_card=False,
        rejection_reason="Target player name only appears in seller_name",
        confidence=0.96,
    )
    vis = VisualVerificationReport(
        listing_id="L-505",
        visual_status="mismatch",
        detected_subject="Victor Wembanyama",
        detected_grade="PSA 9",
        discrepancies=["Title says PSA 10, slab label shows PSA 9"],
        confidence=0.94,
    )
    risk = ListingRiskReport(
        listing_id="L-303",
        seller_id="S-003",
        seller_name="QuickFlipDeals",
        risk_level="high",
        prompt_injection_detected=True,
        risk_flags=["prompt_injection_attempt"],
        historical_seller_notes=[],
        sanitized_summary="Quarantined listing.",
    )
    dec = NotificationDecision(
        listing_id="L-202",
        rule_id="nba-wemby-prizm-auto-highvalue",
        should_notify=True,
        requires_hitl_approval=True,
        priority="high",
        rationale="Verified PSA 10 match above HITL threshold.",
    )
    plan = AlertPlan(rule_id="nba-wemby-prizm-auto-highvalue", decisions=[dec], suppressed_count=2)

    assert (
        SemanticMatchBatch.model_validate_json(SemanticMatchBatch(results=[sem]).model_dump_json())
        .results[0]
        .is_target_card
        is False
    )
    assert (
        VisualVerificationBatch.model_validate_json(VisualVerificationBatch(reports=[vis]).model_dump_json())
        .reports[0]
        .visual_status
        == "mismatch"
    )
    assert (
        ListingRiskBatch.model_validate_json(ListingRiskBatch(reports=[risk]).model_dump_json()).reports[0].seller_id
        == "S-003"
    )
    assert AlertPlan.model_validate_json(plan.model_dump_json()).suppressed_count == 2
    assert GuidedToolError(error_code="E", message="m", recovery_hint="h").status == "error"

    # Verify ALL 10 strict models fail specifically with `extra_forbidden` when all required fields are supplied
    valid_payloads = [
        (
            WatchRule,
            {
                "rule_id": "r1",
                "category": "basketball",
                "target_subject": "Victor Wembanyama",
                "target_set_and_parallel": "2023 Prizm",
                "max_price_usd": 400.0,
            },
        ),
        (SemanticMatchResult, sem.model_dump()),
        (SemanticMatchBatch, {"results": [sem.model_dump()]}),
        (VisualVerificationReport, vis.model_dump()),
        (VisualVerificationBatch, {"reports": [vis.model_dump()]}),
        (ListingRiskReport, risk.model_dump()),
        (ListingRiskBatch, {"reports": [risk.model_dump()]}),
        (NotificationDecision, dec.model_dump()),
        (AlertPlan, {"rule_id": "r1", "decisions": [], "suppressed_count": 0}),
        (GuidedToolError, {"error_code": "E", "message": "m", "recovery_hint": "h"}),
    ]
    for model_cls, base_payload in valid_payloads:
        with pytest.raises(ValidationError) as exc_info:
            model_cls.model_validate({**base_payload, "unexpected_field": 123})
        err_types = {err["type"] for err in exc_info.value.errors()}
        assert "extra_forbidden" in err_types, f"{model_cls.__name__} failed with {err_types}, not extra_forbidden"

    # CardListing intentionally uses extra="ignore" for upstream marketplace feed forward compatibility
    ignored = CardListing.model_validate(
        {
            "listing_id": "L-EXT",
            "category": "basketball",
            "title": "Wemby PSA 10",
            "price_usd": 300.0,
            "seller_id": "S-1",
            "seller_name": "Shop",
            "seller_rating": 4.8,
            "listing_url": "https://marketplace.example.test/L-EXT",
            "listed_at_iso": "2026-12-22T00:00:00Z",
            "benign_upstream_extra": "ignored-ok",
        }
    )
    assert not hasattr(ignored, "benign_upstream_extra")


def test_watch_rules_yaml_loads_cleanly() -> None:
    rules = load_watch_rules()
    rule_ids = {r.rule_id for r in rules}
    assert {"nba-wemby-prizm-silver-psa10", "pokemon-151-charizard-sir-psa10"}.issubset(rule_ids)


def test_secret_provider_masks_secret_str_and_supports_mocked_gcp_secret_manager(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-api-key-99999")
    monkeypatch.setenv("CARDWATCH_WEBHOOK_URL", "https://hooks.example.test/secret-token")
    monkeypatch.setenv("CARDWATCH_RESUME_TOKEN", "super-secret-resume-tok-777")
    monkeypatch.setenv("CARDWATCH_SESSION_DB_URL", "postgresql+asyncpg://app:sesspass123@/cw")
    monkeypatch.setenv("CARDWATCH_DEDUP_DB_URL", "postgresql+psycopg://app:deduppass456@/cw")
    monkeypatch.setenv("CARDWATCH_MEMORY_DB_URL", "postgresql+psycopg://app:mempass789@/cw")
    settings = CardWatchSettings()

    monkeypatch.setenv("CARDWATCH_HITL_THRESHOLD_USD", "nan")
    with pytest.raises(ValidationError):
        CardWatchSettings()
    monkeypatch.setenv("CARDWATCH_HITL_THRESHOLD_USD", "500.0")

    for rendered in (repr(settings), str(settings), str(settings.model_dump(mode="json"))):
        for leaked in (
            "super-secret-api-key-99999",
            "secret-token",
            "super-secret-resume-tok-777",
            "sesspass123",
            "deduppass456",
            "mempass789",
        ):
            assert leaked not in rendered

    assert "sesspass123" in settings.resolved_session_url
    assert "deduppass456" in settings.resolved_dedup_url
    assert "mempass789" in settings.resolved_memory_url

    provider = SecretProvider(settings)
    assert provider.get_secret("CARDWATCH_WEBHOOK_URL") == "https://hooks.example.test/secret-token"
    assert provider.get_secret("CARDWATCH_RESUME_TOKEN") == "super-secret-resume-tok-777"
    # Verify resume_token fallback even when os.environ entry is removed
    monkeypatch.delenv("CARDWATCH_RESUME_TOKEN")
    assert provider.get_secret("CARDWATCH_RESUME_TOKEN") == "super-secret-resume-tok-777"
    assert provider.get_secret("NONEXISTENT_KEY_XYZ") is None

    # Mocked GCP Secret Manager backend
    monkeypatch.setenv("CARDWATCH_SECRET_BACKEND", "gcp_secret_manager")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-proj")

    created_clients = 0

    class _FakeSmClient:
        def __init__(self) -> None:
            nonlocal created_clients
            created_clients += 1

        def access_secret_version(self, *, request: dict[str, str]):
            assert request["name"] == "projects/demo-proj/secrets/my-hook/versions/latest"
            return SimpleNamespace(payload=SimpleNamespace(data=b"https://sm.example.test/ok"))

    fake_sm_mod = ModuleType("google.cloud.secretmanager")
    fake_sm_mod.SecretManagerServiceClient = _FakeSmClient  # type: ignore[attr-defined]
    fake_cloud_mod = ModuleType("google.cloud")
    fake_cloud_mod.secretmanager = fake_sm_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google.cloud", fake_cloud_mod)
    monkeypatch.setitem(sys.modules, "google.cloud.secretmanager", fake_sm_mod)

    gcp_provider = SecretProvider(CardWatchSettings())
    assert gcp_provider.get_secret("my-hook") == "https://sm.example.test/ok"
    assert gcp_provider.get_secret("my-hook") == "https://sm.example.test/ok"
    assert created_clients == 1  # client is cached on SecretProvider instance

    # Missing GOOGLE_CLOUD_PROJECT raises clear ValueError
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "")
    with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
        SecretProvider(CardWatchSettings()).get_secret("my-hook")

    # Missing google-cloud-secret-manager SDK raises ImportError
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-proj")
    monkeypatch.delattr(fake_cloud_mod, "secretmanager", raising=False)
    monkeypatch.setitem(sys.modules, "google.cloud", None)  # type: ignore[arg-type]
    monkeypatch.delitem(sys.modules, "google.cloud.secretmanager", raising=False)
    with pytest.raises(ImportError):
        SecretProvider(CardWatchSettings()).get_secret("my-hook")


def test_model_router_instantiates_all_three_backends_without_mutating_env(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. google_ai backend (FAST, PRO, VISION)
    monkeypatch.setenv("CARDWATCH_MODEL_BACKEND", "google_ai")
    monkeypatch.setenv("GEMINI_API_KEY", "unit-key-123")
    monkeypatch.setenv("CARDWATCH_FAST_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("CARDWATCH_PRO_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("CARDWATCH_VISION_MODEL", "gemini-2.5-flash")

    router = ModelRouter(CardWatchSettings())
    fast_m = router.get_model(ModelTier.FAST)
    pro_m = router.get_model(ModelTier.PRO)
    vis_m = router.get_model(ModelTier.VISION)
    assert isinstance(fast_m, Gemini) and fast_m.model == "gemini-2.5-flash"
    assert isinstance(pro_m, Gemini) and pro_m.model == "gemini-2.5-pro"
    assert isinstance(vis_m, Gemini) and vis_m.model == "gemini-2.5-flash"
    assert fast_m.client_kwargs == {"api_key": "unit-key-123"}
    assert "GOOGLE_GENAI_USE_VERTEXAI" not in os.environ
    assert "GOOGLE_API_KEY" not in os.environ

    # 2. vertexai backend passes client_kwargs without mutating os.environ
    monkeypatch.setenv("CARDWATCH_MODEL_BACKEND", "vertexai")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-proj")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    v_router = ModelRouter(CardWatchSettings())
    v_model = v_router.get_model(ModelTier.PRO)
    assert isinstance(v_model, Gemini)
    assert v_model.client_kwargs == {
        "vertexai": True,
        "project": "demo-proj",
        "location": "global",
    }
    assert "GOOGLE_GENAI_USE_VERTEXAI" not in os.environ

    # 3. litellm backend constructs LiteLlm instance (mocked module so [litellm] extra stays optional)
    monkeypatch.setenv("CARDWATCH_MODEL_BACKEND", "litellm")
    monkeypatch.setenv("CARDWATCH_FAST_MODEL", "ollama/qwen2.5:14b")

    class _FakeLiteLlm:
        def __init__(self, *, model: str) -> None:
            self.model = model

    fake_ll_mod = ModuleType("google.adk.models.lite_llm")
    fake_ll_mod.LiteLlm = _FakeLiteLlm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google.adk.models.lite_llm", fake_ll_mod)

    ll_router = ModelRouter(CardWatchSettings())
    ll_model = ll_router.get_model(ModelTier.FAST)
    assert isinstance(ll_model, _FakeLiteLlm)
    assert ll_model.model == "ollama/qwen2.5:14b"


def test_zero_bare_print_calls_in_src_tree() -> None:
    for py_file in PACKAGE_ROOT.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                pytest.fail(f"Disallowed print() call found in {py_file}:{node.lineno}")
