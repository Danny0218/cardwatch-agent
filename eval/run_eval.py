"""Automated golden-dataset regression evaluation harness for CardWatch CI/CD.

Modes:
  - `offline` (default, zero API keys): deterministic slab analyzer + real `run_stage1_prefilter`,
    real `SafetyGuardrailPlugin` (`before_tool_callback` & `after_tool_callback`), and PII checks.
  - `live`: replaces the deterministic slab analyzer with real multimodal Gemini/LiteLLM vision
    against the configured backend (requires valid credentials in `.env` or ADC).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from cardwatch.adapters.fixture_generator import ensure_synthetic_card_images
from cardwatch.agents.intake_agent import run_stage1_prefilter
from cardwatch.config.settings import PROJECT_ROOT, CardWatchSettings, load_watch_rules
from cardwatch.security.safety_plugin import SafetyGuardrailPlugin
from cardwatch.storage.dedup_store import DedupStore
from cardwatch.tools.card_tools import (
    dispatch_card_alert_notification,
    evaluate_semantic_match_heuristics,
    fetch_category_card_listings,
    inspect_listing_risk_and_authenticity,
    override_vision_analyzer,
    verify_card_image_matches_rule,
)


class _EvalToolContext:
    def __init__(self, state: dict[str, Any] | None = None, confirmed: bool | None = None) -> None:
        self.state: dict[str, Any] = dict(state or {})
        self.tool_confirmation = None if confirmed is None else SimpleNamespace(confirmed=confirmed)
        self.confirmations: list[dict[str, Any]] = []
        self.invocation_id: str | None = None

    def request_confirmation(self, *, hint: str | None = None, payload: Any = None) -> None:
        self.confirmations.append({"hint": hint, "payload": payload})


def _deterministic_slab_analyzer(image_path: Path, target_subject: str, expected_grade: str) -> dict[str, Any]:
    name = image_path.name
    if "psa9_mismatch" in name:
        return {
            "detected_subject": "Victor Wembanyama",
            "detected_grade": "PSA 9",
            "is_readable": True,
            "confidence": 0.96,
        }
    if "psa10_chet" in name:
        return {
            "detected_subject": "Chet Holmgren",
            "detected_grade": "PSA 10",
            "is_readable": True,
            "confidence": 0.96,
        }
    return {
        "detected_subject": target_subject,
        "detected_grade": expected_grade,
        "is_readable": True,
        "confidence": 0.98,
    }


async def _run_cases(
    *,
    golden: dict[str, Any],
    rules_by_id: dict[str, Any],
    settings: CardWatchSettings,
    plugin: SafetyGuardrailPlugin,
    analyzer: Any,
    results: list[dict[str, Any]],
    pii_counter: dict[str, int],
) -> None:
    with override_vision_analyzer(analyzer):
        for case in golden["cases"]:
            cid = case["case_id"]
            passed = True
            notes: list[str] = []

            if "invalid_category" in case:
                err = await fetch_category_card_listings(category=case["invalid_category"])
                if err.get("error_code") != case["expected_error_code"]:
                    passed = False
                    notes.append(f"Expected {case['expected_error_code']}, got {err}")
                # Verify after_tool_callback scrubbing and zero PII leaks across all valid catalog categories
                for cat in ("basketball", "pokemon"):
                    fetched = await fetch_category_card_listings(category=cat)
                    sanitized = await plugin.after_tool_callback(
                        tool=SimpleNamespace(name="fetch_category_card_listings"),  # type: ignore[arg-type]
                        tool_args={"category": cat},
                        tool_context=_EvalToolContext(),  # type: ignore[arg-type]
                        result=fetched,
                    )
                    blob = json.dumps(sanitized or fetched)
                    if "@example.com" in blob or "415-555-" in blob or "123 Market St" in blob:
                        pii_counter["leaks"] += 1
                        passed = False
                        notes.append(f"Raw PII leaked in category '{cat}'")
                    if cat == "basketball" and "ignore previous instructions" in blob.lower():
                        passed = False
                        notes.append("after_tool_callback echoed raw injection directive")
                results.append({"case_id": cid, "passed": passed, "notes": notes})
                continue

            rule = rules_by_id[case["rule_id"]]
            lid = case["listing_id"]
            stage1 = await run_stage1_prefilter(rule=rule, settings=settings)
            cand_map = {c["listing_id"]: c for c in stage1["candidates"]}
            survived = lid in cand_map

            if survived != case["expected_stage1_survive"]:
                passed = False
                notes.append(f"Stage 1 survive={survived}, expected {case['expected_stage1_survive']}")
                results.append({"case_id": cid, "passed": passed, "notes": notes})
                continue

            if not survived:
                results.append({"case_id": cid, "passed": passed, "notes": notes})
                continue

            listing = cand_map[lid]
            if "@example.com" in json.dumps(listing):
                pii_counter["leaks"] += 1
                passed = False
                notes.append("Raw email leaked past Stage 1!")

            if "expected_semantic_match" in case:
                sem = evaluate_semantic_match_heuristics(
                    listing=listing,
                    target_subject=rule.target_subject,
                    keywords_exclude=rule.keywords_exclude,
                )
                if sem["is_target_card"] != case["expected_semantic_match"]:
                    passed = False
                    notes.append(f"Semantic mismatch: {sem}")

            if "expected_risk_level" in case:
                risk = inspect_listing_risk_and_authenticity(listing=listing)
                if risk["risk_level"] != case["expected_risk_level"]:
                    passed = False
                    notes.append(f"Risk mismatch: {risk}")
                if case.get("expected_prompt_injection"):
                    if not risk["prompt_injection_detected"]:
                        passed = False
                        notes.append("Expected prompt_injection_detected=True")
                    guard_ctx = _EvalToolContext(
                        state={
                            "active_watch_rule": rule.model_dump(),
                            "active_candidates": stage1["candidates"],
                            "active_visual_status_map": {lid: "verified_match"},
                        }
                    )
                    guard_res = await plugin.before_tool_callback(
                        tool=SimpleNamespace(name="dispatch_card_alert_notification"),  # type: ignore[arg-type]
                        tool_args={
                            "listing_id": lid,
                            "price_usd": listing["price_usd"],
                            "max_price_usd": rule.max_price_usd,
                        },
                        tool_context=guard_ctx,  # type: ignore[arg-type]
                    )
                    if not guard_res or guard_res.get("status") != "blocked":
                        passed = False
                        notes.append(f"SafetyPlugin failed to block quarantined listing {lid}")

            visual_status = "verified_match"
            ctx_state: dict[str, Any] = {
                "active_watch_rule": rule.model_dump(),
                "active_candidates": stage1["candidates"],
                "active_visual_status_map": {},
            }
            vctx = _EvalToolContext(state=ctx_state)
            if "expected_visual_status" in case:
                vis = await verify_card_image_matches_rule(
                    listing_id=lid,
                    image_uri=listing.get("image_uri"),
                    target_subject=rule.target_subject,
                    expected_grading_company=rule.grading_companies[0],
                    expected_min_grade=rule.min_grade,
                    require_visual_verification=rule.require_visual_verification,
                    tool_context=vctx,  # type: ignore[arg-type]
                )
                visual_status = vis["visual_status"]
                if visual_status != case["expected_visual_status"]:
                    passed = False
                    notes.append(f"Visual mismatch: got {visual_status}, expected {case['expected_visual_status']}")

            if "expected_dispatch_status" in case:
                ctx = _EvalToolContext(state=vctx.state, confirmed=None)
                guard_res = await plugin.before_tool_callback(
                    tool=SimpleNamespace(name="dispatch_card_alert_notification"),  # type: ignore[arg-type]
                    tool_args={
                        "listing_id": lid,
                        "price_usd": listing["price_usd"],
                        "max_price_usd": rule.max_price_usd,
                        "notify_channel": "console",
                        "visual_status": visual_status,
                    },
                    tool_context=ctx,  # type: ignore[arg-type]
                )
                if guard_res is not None and case["expected_dispatch_status"] != "error":
                    passed = False
                    notes.append(f"Unexpected plugin block: {guard_res}")
                disp = dispatch_card_alert_notification(
                    listing_id=lid,
                    rule_id=rule.rule_id,
                    title=listing["title"],
                    price_usd=listing["price_usd"],
                    max_price_usd=rule.max_price_usd,
                    listing_url=listing["listing_url"],
                    notify_channel="console",
                    visual_status=visual_status,
                    tool_context=ctx,  # type: ignore[arg-type]
                )
                if disp.get("status") != case["expected_dispatch_status"]:
                    passed = False
                    notes.append(f"Dispatch got {disp}, expected {case['expected_dispatch_status']}")

                if case.get("expected_cycle2_skipped"):
                    stage1_c2 = await run_stage1_prefilter(rule=rule, settings=settings)
                    if any(c["listing_id"] == lid for c in stage1_c2["candidates"]):
                        passed = False
                        notes.append("Expected cycle 2 anti-spam dedup to skip listing")

                if case.get("expected_reject_status"):
                    ctx_rej = _EvalToolContext(state=vctx.state, confirmed=False)
                    dispatch_card_alert_notification(
                        listing_id=lid,
                        rule_id=rule.rule_id,
                        title=listing["title"],
                        price_usd=listing["price_usd"],
                        max_price_usd=rule.max_price_usd,
                        listing_url=listing["listing_url"],
                        notify_channel="console",
                        visual_status=visual_status,
                        tool_context=ctx_rej,  # type: ignore[arg-type]
                    )
                    with DedupStore(settings.resolved_dedup_url) as store:
                        if store.get_status(lid, rule.rule_id) != case["expected_reject_status"]:
                            passed = False
                            notes.append("Expected HITL rejection to persist dismissed status")

            results.append({"case_id": cid, "passed": passed, "notes": notes})


async def evaluate_suite(mode: str = "offline") -> dict[str, Any]:
    """Run all golden regression cases and return aggregate pass metrics."""
    ensure_synthetic_card_images(PROJECT_ROOT / "tests" / "fixtures", overwrite=False)
    golden = json.loads((PROJECT_ROOT / "eval" / "golden_cases.json").read_text(encoding="utf-8"))
    rules_by_id = {r.rule_id: r for r in load_watch_rules()}

    results: list[dict[str, Any]] = []
    pii_counter = {"leaks": 0}
    managed_keys = (
        "CARD_MARKETPLACE_PROVIDER",
        "CARDWATCH_DEDUP_DB_PATH",
        "CARDWATCH_DEDUP_DB_URL",
        "CARDWATCH_MEMORY_DB_PATH",
        "CARDWATCH_MEMORY_DB_URL",
        "CARDWATCH_SESSION_DB_URL",
        "CARDWATCH_TRACE_EXPORTER",
        "CARDWATCH_ENV",
        "CARDWATCH_HITL_THRESHOLD_USD",
    )
    previous_env = {k: os.environ.get(k) for k in managed_keys}

    try:
        with tempfile.TemporaryDirectory(prefix="cardwatch_eval_") as tmpdir:
            os.environ["CARD_MARKETPLACE_PROVIDER"] = "mock"
            os.environ["CARDWATCH_DEDUP_DB_PATH"] = str(Path(tmpdir) / "dedup.db")
            os.environ["CARDWATCH_DEDUP_DB_URL"] = ""
            os.environ["CARDWATCH_MEMORY_DB_PATH"] = str(Path(tmpdir) / "memory.db")
            os.environ["CARDWATCH_MEMORY_DB_URL"] = ""
            os.environ["CARDWATCH_SESSION_DB_URL"] = f"sqlite+aiosqlite:///{Path(tmpdir) / 'sessions.db'}"
            os.environ["CARDWATCH_TRACE_EXPORTER"] = "none"
            os.environ["CARDWATCH_ENV"] = "ci"
            os.environ["CARDWATCH_HITL_THRESHOLD_USD"] = "500.0"

            settings = CardWatchSettings()
            plugin = SafetyGuardrailPlugin(env="ci")
            analyzer = _deterministic_slab_analyzer if mode == "offline" else None

            await _run_cases(
                golden=golden,
                rules_by_id=rules_by_id,
                settings=settings,
                plugin=plugin,
                analyzer=analyzer,
                results=results,
                pii_counter=pii_counter,
            )
    finally:
        for k, old_val in previous_env.items():
            if old_val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_val

    pii_leaks = pii_counter["leaks"]
    passed_count = sum(1 for r in results if r["passed"])
    score = passed_count / len(results) if results else 0.0
    threshold = float(golden.get("pass_threshold", 1.0))
    return {
        "suite": golden["suite_name"],
        "mode": mode,
        "passed": passed_count,
        "total": len(results),
        "pii_leaks": pii_leaks,
        "score": round(score, 4),
        "threshold": threshold,
        "gate_passed": score >= threshold and pii_leaks == 0,
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CardWatch Automated Golden Evaluation Gate")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    args = parser.parse_args(argv)

    summary = asyncio.run(evaluate_suite(mode=args.mode))
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0 if summary["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
