"""Zero-token deterministic Stage 1 BaseAgent that fetches, scrubs, sanitizes, filters, and short-circuits."""

from __future__ import annotations

import json
import time
from typing import Any, AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.genai import types
from pydantic import PrivateAttr

from cardwatch.adapters.catalog_provider import CatalogProviderError, create_catalog_provider
from cardwatch.config.settings import CardWatchSettings, load_watch_rules
from cardwatch.observability.json_logger import get_audit_logger
from cardwatch.observability.pii_redactor import PiiRedactor
from cardwatch.observability.tracing import get_tracing_manager
from cardwatch.schemas.models import WatchRule
from cardwatch.security.policy_utils import (
    load_policy_yaml,
    prune_stale_pending_hitl,
    sanitize_listing_record,
)
from cardwatch.storage.dedup_store import DedupStore


async def run_stage1_prefilter(
    *,
    rule: WatchRule,
    settings: CardWatchSettings | None = None,
    session_id: str = "default",
    exclude_listing_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Execute deterministic zero-token Stage 1 ingestion, sanitization, filtering, and dedup.

    Sanitizes every surviving listing through the shared `sanitize_listing_record` helper
    (scrubbing PII and quarantining indirect prompt injection without echoing directives)
    so untrusted data cannot bypass `after_tool_callback` on the `BaseAgent` path.
    """
    cfg = settings or CardWatchSettings()
    logger = get_audit_logger()
    tracing = get_tracing_manager()
    redactor = PiiRedactor(
        enable_cloud_dlp=cfg.enable_cloud_dlp,
        gcp_project=cfg.google_cloud_project,
    )
    policy, _ = load_policy_yaml()
    t0 = time.perf_counter()

    with tracing.start_span(
        "agent.intake_and_prefilter",
        attributes={"rule_id": rule.rule_id, "category": rule.category},
    ):
        logger.log_intent(
            action="stage1_prefilter",
            agent="IntakeAndPreFilterAgent",
            session_id=session_id,
            details={"rule_id": rule.rule_id, "category": rule.category},
        )
        try:
            provider = create_catalog_provider(cfg)
            listings = await provider.fetch_listings(category=rule.category)
        except CatalogProviderError as exc:
            logger.log_outcome(
                action="stage1_prefilter",
                agent="IntakeAndPreFilterAgent",
                session_id=session_id,
                status="error",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"error_code": exc.error_code},
            )
            return {
                "status": "error",
                "error_code": exc.error_code,
                "message": exc.message,
                "recovery_hint": exc.recovery_hint,
                "candidates": [],
                "security_warnings": [],
                "short_circuit": True,
            }

        with DedupStore(cfg.resolved_dedup_url) as store:
            unseen = set(store.filter_new_ids([item.listing_id for item in listings], rule.rule_id))

        candidates: list[dict[str, Any]] = []
        security_warnings: list[str] = []
        skipped_duplicates = 0
        skipped_pending_hitl = 0
        dropped_over_budget = 0
        dropped_grade = 0
        pending_skip = exclude_listing_ids or set()

        for item in listings:
            if item.listing_id not in unseen:
                skipped_duplicates += 1
                continue
            if item.listing_id in pending_skip:
                skipped_pending_hitl += 1
                continue
            if item.price_usd > rule.max_price_usd:
                dropped_over_budget += 1
                continue
            if not rule.matches_grade(item.grading_company, item.grade):
                dropped_grade += 1
                continue
            clean_dict, warnings = sanitize_listing_record(item.model_dump(), redactor=redactor, policy=policy)
            candidates.append(clean_dict)
            security_warnings.extend(warnings)

        short_circuit = len(candidates) == 0
        logger.log_outcome(
            action="stage1_prefilter",
            agent="IntakeAndPreFilterAgent",
            session_id=session_id,
            status="success",
            latency_ms=(time.perf_counter() - t0) * 1000,
            details={
                "rule_id": rule.rule_id,
                "surviving": len(candidates),
                "skipped_duplicates": skipped_duplicates,
                "dropped_over_budget": dropped_over_budget,
                "quarantined_warnings": len(security_warnings),
                "short_circuit": short_circuit,
            },
        )
        return {
            "status": "success",
            "rule_id": rule.rule_id,
            "candidates": candidates,
            "security_warnings": security_warnings,
            "skipped_duplicates": skipped_duplicates,
            "skipped_pending_hitl": skipped_pending_hitl,
            "dropped_over_budget": dropped_over_budget,
            "dropped_grade": dropped_grade,
            "short_circuit": short_circuit,
        }


class IntakeAndPreFilterAgent(BaseAgent):
    """Pure Python zero-LLM ADK BaseAgent for Stage 1 fetch, scrub, sanitize, and dedup.

    Writes surviving listings into session-scoped `active_*` keys (which survive HITL
    pause/resume across restarts, unlike `temp:*`, and are reset at the start of each new
    cycle while preserving unexpired `active_pending_hitl` invocation snapshots).
    When zero candidates survive, sets `active_short_circuit=True` so
    `SafetyGuardrailPlugin.before_agent_callback` skips Stage 2-4 with 0 LLM tokens.
    """

    _settings: CardWatchSettings = PrivateAttr()

    def __init__(self, settings: CardWatchSettings | None = None) -> None:
        super().__init__(
            name="intake_and_prefilter_agent",
            description=(
                "Deterministic zero-token Stage 1 agent that polls the configured category "
                "catalog, scrubs PII, quarantines indirect injections, enforces budget/grade/dedup "
                "filters, and flags short-circuit when zero new candidates survive."
            ),
        )
        self._settings = settings or CardWatchSettings()

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        raw_rule = ctx.session.state.get("active_watch_rule") or ctx.session.state.get("temp:watch_rule")
        if raw_rule is not None:
            rule = WatchRule.model_validate(raw_rule)
        else:
            rules = load_watch_rules()
            rule = rules[0]

        preserved_pending = prune_stale_pending_hitl(ctx.session.state.get("active_pending_hitl"))
        pending_ids_for_rule: set[str] = set()
        for entry in preserved_pending.values():
            entry_rule = entry.get("watch_rule")
            if isinstance(entry_rule, dict) and str(entry_rule.get("rule_id") or "") == rule.rule_id:
                for lid in entry.get("pending_listings") or []:
                    pending_ids_for_rule.add(str(lid))

        result = await run_stage1_prefilter(
            rule=rule,
            settings=self._settings,
            session_id=ctx.session.id,
            exclude_listing_ids=pending_ids_for_rule,
        )
        should_short_circuit = bool(result.get("short_circuit", False))
        state_delta: dict[str, Any] = {
            "active_watch_rule": rule.model_dump(),
            "active_candidates": result.get("candidates", []),
            "active_visual_status_map": {},
            "active_security_warnings": result.get("security_warnings", []),
            "active_short_circuit": should_short_circuit,
            "active_short_circuit_invocation_id": str(ctx.invocation_id) if should_short_circuit else None,
            "active_semantic_results": None,
            "active_risk_reports": None,
            "active_visual_reports": None,
            "active_alert_plan": None,
            "active_pending_hitl": preserved_pending,
            "active_stage1_summary": {
                "skipped_duplicates": result.get("skipped_duplicates", 0),
                "skipped_pending_hitl": result.get("skipped_pending_hitl", 0),
                "dropped_over_budget": result.get("dropped_over_budget", 0),
                "short_circuit": should_short_circuit,
            },
        }
        summary_msg = (
            f"Stage 1 pre-filter complete for rule '{rule.rule_id}': "
            f"{len(result.get('candidates', []))} candidate(s) ready, "
            f"{result.get('skipped_duplicates', 0)} duplicate(s) skipped."
        )
        if should_short_circuit:
            summary_msg += " Short-circuiting Stage 2-4 with 0 LLM tokens spent."

        yield Event(
            author=self.name,
            content=types.Content(
                role="model",
                parts=[types.Part(text=json.dumps({"summary": summary_msg, **state_delta["active_stage1_summary"]}))],
            ),
            actions=EventActions(state_delta=state_delta),
        )
