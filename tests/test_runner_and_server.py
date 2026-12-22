"""TDD tests for runner.py lifecycle (close/chained HITL/reject) and FastAPI server.py endpoints."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator

import pytest
from fastapi.testclient import TestClient
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import PrivateAttr

from cardwatch import server as server_mod
from cardwatch.agents import runner as runner_mod
from cardwatch.agents.runner import build_runtime, resume_poll_cycle, run_poll_cycle
from cardwatch.config.settings import CardWatchSettings
from cardwatch.schemas.models import AlertPlan, NotificationDecision, WatchRule
from cardwatch.storage.dedup_store import DedupStore
from cardwatch.tools.card_tools import override_vision_analyzer


class _SingleHitlStubLlm(BaseLlm):
    model: str = "single-hitl-stub"
    _dispatched: bool = PrivateAttr(default=False)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        sys_inst = str(getattr(getattr(llm_request, "config", None), "system_instruction", "") or "")
        has_resp = any(
            getattr(p, "function_response", None) is not None
            for c in (llm_request.contents or [])
            for p in (c.parts or [])
        )
        if "Chief Arbitrator" in sys_inst:
            plan = AlertPlan(
                rule_id="nba-wemby-prizm-auto-highvalue",
                decisions=[
                    NotificationDecision(
                        listing_id="L-202",
                        rule_id="nba-wemby-prizm-auto-highvalue",
                        should_notify=True,
                        requires_hitl_approval=True,
                        priority="high",
                        rationale="High-value verified match.",
                    )
                ],
                suppressed_count=0,
            )
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=plan.model_dump_json())]))
            return
        if "Multimodal Visual Verifier" in sys_inst and not has_resp:
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id="cv-202",
                                name="verify_card_image_matches_rule",
                                args={
                                    "listing_id": "L-202",
                                    "image_uri": "tests/fixtures/card_L202_psa10_wemby_auto.png",
                                    "target_subject": "Victor Wembanyama",
                                    "expected_grading_company": "PSA",
                                    "expected_min_grade": 9.5,
                                },
                            )
                        )
                    ],
                )
            )
            return
        if "Notification Dispatcher" in sys_inst and not self._dispatched and not has_resp:
            self._dispatched = True
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id="cd-202",
                                name="dispatch_card_alert_notification",
                                args={
                                    "listing_id": "L-202",
                                    "rule_id": "nba-wemby-prizm-auto-highvalue",
                                    "title": "Wemby Auto",
                                    "price_usd": 750.0,
                                    "max_price_usd": 1000.0,
                                    "listing_url": "https://marketplace.example.test/listings/L-202",
                                    "notify_channel": "console",
                                    "visual_status": "verified_match",
                                },
                            )
                        )
                    ],
                )
            )
            return
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=json.dumps({"ok": True}))]))


def _wire_stub(app: Any, stub: BaseLlm) -> None:
    for sub in app.root_agent.sub_agents:
        if hasattr(sub, "model") and sub.model is not None:
            sub.model = stub
        for nested in getattr(sub, "sub_agents", []) or []:
            if hasattr(nested, "model") and nested.model is not None:
                nested.model = stub


@pytest.mark.asyncio
async def test_runner_hitl_reject_e2e_and_runtime_aclose(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = CardWatchSettings()
    rule = WatchRule(
        rule_id="nba-wemby-prizm-auto-highvalue",
        category="basketball",
        target_subject="Victor Wembanyama",
        target_set_and_parallel="2023 Panini Prizm Silver Auto",
        grading_companies=["PSA"],
        min_grade=9.5,
        max_price_usd=1000.0,
        require_visual_verification=True,
    )
    with DedupStore(settings.resolved_dedup_url) as store:
        for lid in ("L-101", "L-303", "L-304", "L-404", "L-505"):
            store.mark_status(lid, rule.rule_id, status="notified", title=lid, price_usd=100.0)

    closed_count = 0
    orig_build = runner_mod.build_runtime

    def _patched_build(cfg: CardWatchSettings):
        rt = orig_build(cfg)
        _wire_stub(rt.app, _SingleHitlStubLlm())
        orig_close = rt.session_service.close

        async def _tracked_close():
            nonlocal closed_count
            closed_count += 1
            await orig_close()

        rt.session_service.close = _tracked_close  # type: ignore[method-assign]
        return rt

    monkeypatch.setattr(runner_mod, "build_runtime", _patched_build)

    with override_vision_analyzer(
        lambda p, s, g: {
            "detected_subject": "Victor Wembanyama",
            "detected_grade": "PSA 10",
            "is_readable": True,
            "confidence": 0.99,
        }
    ):
        poll_res = await run_poll_cycle(rule=rule, settings=settings)
        assert poll_res["status"] == "paused_for_hitl"
        assert len(poll_res["paused_confirmations"]) == 1
        assert closed_count == 1  # standalone call closed session service in finally!

        conf = poll_res["paused_confirmations"][0]
        resume_res = await resume_poll_cycle(
            session_id=poll_res["session_id"],
            invocation_id=conf["invocation_id"],
            confirmation_call_id=conf["confirmation_call_id"],
            approved=False,
            note="Too pricey",
            settings=settings,
        )
        assert resume_res["status"] == "resumed"
        assert resume_res["paused_confirmations"] == []
        assert closed_count == 2

    with DedupStore(settings.resolved_dedup_url) as store:
        assert store.get_status("L-202", rule.rule_id) == "dismissed"


@pytest.mark.asyncio
async def test_resume_poll_cycle_returns_chained_confirmations(isolated_env: Path) -> None:
    rt = build_runtime(CardWatchSettings())
    await rt.session_service.create_session(
        app_name=rt.app.name, user_id=rt.settings.default_user_id, session_id="monitor-r1"
    )
    chained_fc = types.FunctionCall(
        id="confirm-2",
        name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
        args={"hint": "Second high-value card"},
    )
    fake_event = SimpleNamespace(
        invocation_id="inv-chain",
        get_function_calls=lambda: [chained_fc],
        content=None,
    )

    async def _fake_run_async(**kwargs: Any):
        yield fake_event

    rt.runner.run_async = _fake_run_async  # type: ignore[method-assign]
    try:
        res = await resume_poll_cycle(
            session_id="monitor-r1",
            invocation_id="inv-chain",
            confirmation_call_id="confirm-1",
            approved=True,
            runtime=rt,
        )
        assert res["status"] == "paused_for_hitl"
        assert len(res["paused_confirmations"]) == 1
        assert res["paused_confirmations"][0]["confirmation_call_id"] == "confirm-2"
    finally:
        await rt.aclose()


def test_server_endpoints_validation_lifespan_and_resume_auth(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CARDWATCH_DEFAULT_USER_ID", "pinned-collector")
    monkeypatch.setenv("CARDWATCH_RESUME_TOKEN", "top-secret-resume-tok")

    captured_resume: list[dict[str, Any]] = []

    async def _fake_resume(**kwargs: Any) -> dict[str, Any]:
        captured_resume.append(kwargs)
        return {"status": "resumed", "paused_confirmations": [], "outputs": []}

    monkeypatch.setattr(server_mod, "resume_poll_cycle", _fake_resume)
    closed_lifespan = 0
    orig_build_rt = server_mod.build_runtime

    def _tracked_build_rt(cfg: CardWatchSettings):
        rt = orig_build_rt(cfg)
        orig_aclose = rt.aclose

        async def _aclose() -> None:
            nonlocal closed_lifespan
            closed_lifespan += 1
            await orig_aclose()

        rt.aclose = _aclose  # type: ignore[method-assign]
        return rt

    monkeypatch.setattr(server_mod, "build_runtime", _tracked_build_rt)

    with TestClient(server_mod.api) as client:
        assert client.get("/healthz").json() == {"status": "ok"}

        # Direct dry-run poll for a valid rule
        r_ok = client.post("/poll", json={"rule_id": "nba-wemby-prizm-silver-psa10", "dry_run": True})
        assert r_ok.status_code == 200 and r_ok.json()["status"] == "success"

        # String dry_run="false" is rejected with HTTP 400 (StrictBool prevents bool("false") == True)
        assert (
            client.post("/poll", json={"rule_id": "nba-wemby-prizm-silver-psa10", "dry_run": "false"}).status_code
            == 400
        )

        # Unknown rule -> 404
        assert client.post("/poll", json={"rule_id": "does-not-exist", "dry_run": True}).status_code == 404

        # Valid Pub/Sub push envelope
        encoded = base64.b64encode(json.dumps({"rule_id": "nba-wemby-prizm-silver-psa10", "dry_run": True}).encode())
        assert client.post("/poll", json={"message": {"data": encoded.decode()}}).status_code == 200

        # Non-dict Pub/Sub 'message' -> 400 (never silently runs all rules)
        assert client.post("/poll", json={"message": "not-a-dict"}).status_code == 400

        # Malformed Pub/Sub base64 / JSON / non-dict -> 400 (never 500)
        assert client.post("/poll", json={"message": {"data": "!!!not-base64!!!"}}).status_code == 400
        bad_json = base64.b64encode(b"{not-json").decode()
        assert client.post("/poll", json={"message": {"data": bad_json}}).status_code == 400
        non_dict = base64.b64encode(b"[1, 2, 3]").decode()
        assert client.post("/poll", json={"message": {"data": non_dict}}).status_code == 400

        # /resume rejects user_id spoof field (extra="forbid" -> 422)
        base_body = {
            "session_id": "monitor-r1",
            "invocation_id": "inv-1",
            "confirmation_call_id": "c-1",
            "approved": True,
        }
        assert client.post("/resume", json={**base_body, "user_id": "victim"}).status_code == 422

        # /resume enforces X-Resume-Token (401 missing, 403 wrong, 200 valid) and pins user_id
        assert client.post("/resume", json=base_body).status_code == 401
        assert client.post("/resume", json=base_body, headers={"X-Resume-Token": "wrong"}).status_code == 403
        ok_res = client.post("/resume", json=base_body, headers={"X-Resume-Token": "top-secret-resume-tok"})
        assert ok_res.status_code == 200
        assert captured_resume[-1]["user_id"] == "pinned-collector"

    assert closed_lifespan == 1  # lifespan shutdown cleanly closed shared runtime


def test_server_resume_prod_fail_closed_and_missing_session_404(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Production with NO resume token configured fails closed (401) even with arbitrary Authorization header
    monkeypatch.setenv("CARDWATCH_ENV", "production")
    monkeypatch.delenv("CARDWATCH_RESUME_TOKEN", raising=False)
    monkeypatch.delenv("CARDWATCH_RESUME_TOKEN_SECRET_NAME", raising=False)
    body = {"session_id": "missing-sess", "invocation_id": "inv-1", "confirmation_call_id": "c-1", "approved": True}
    with TestClient(server_mod.api) as client:
        assert client.post("/resume", json=body, headers={"Authorization": "not-even-bearer"}).status_code == 401

    # 2. Valid X-Resume-Token (including trailing newline from Secret Manager) but missing session -> 404
    import sys
    from types import ModuleType

    class _FakeSm:
        def access_secret_version(self, *, request):
            return SimpleNamespace(payload=SimpleNamespace(data=b"prod-sm-tok\n"))

    fake_sm_mod = ModuleType("google.cloud.secretmanager")
    fake_sm_mod.SecretManagerServiceClient = _FakeSm  # type: ignore[attr-defined]
    fake_cloud_mod = ModuleType("google.cloud")
    fake_cloud_mod.secretmanager = fake_sm_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google.cloud", fake_cloud_mod)
    monkeypatch.setitem(sys.modules, "google.cloud.secretmanager", fake_sm_mod)
    monkeypatch.setenv("CARDWATCH_SECRET_BACKEND", "gcp_secret_manager")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-proj")
    monkeypatch.setenv("CARDWATCH_RESUME_TOKEN_SECRET_NAME", "cardwatch-resume-token")
    with TestClient(server_mod.api) as client:
        assert client.post("/resume", json=body, headers={"X-Resume-Token": "prod-sm-tok"}).status_code == 404


@pytest.mark.asyncio
async def test_eval_suite_offline_passes_and_restores_environment(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import sys

    eval_dir = str(Path(__file__).resolve().parent.parent / "eval")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    from run_eval import evaluate_suite

    monkeypatch.setenv("CARDWATCH_ENV", "local")
    summary = await evaluate_suite(mode="offline")
    assert summary["gate_passed"] is True and summary["pii_leaks"] == 0
    assert os.environ["CARDWATCH_ENV"] == "local"
