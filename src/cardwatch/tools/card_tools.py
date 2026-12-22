"""ADK tools for fetching, dedup filtering, risk checks, vision, memory, and HITL dispatch."""

from __future__ import annotations

import asyncio
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from google.adk.tools.tool_context import ToolContext

from cardwatch.adapters.catalog_provider import CatalogProviderError, create_catalog_provider
from cardwatch.adapters.notifier import send_console_notification, send_webhook_notification
from cardwatch.adapters.vision_verifier import (
    ImageSecurityError,
    VisionAnalyzerFn,
    analyze_card_image_multimodal,
    load_safe_image_bytes,
    validate_image_uri,
)
from cardwatch.config.settings import CardWatchSettings
from cardwatch.observability.json_logger import get_audit_logger
from cardwatch.observability.pii_redactor import PiiRedactor
from cardwatch.observability.tracing import get_tracing_manager
from cardwatch.schemas.models import (
    GuidedToolError,
    ListingRiskReport,
    SemanticMatchResult,
    VisualVerificationReport,
)
from cardwatch.security.policy_utils import (
    detect_injection_phrases,
    get_min_trusted_seller_rating,
    get_scam_phrases,
    load_policy_yaml,
    parse_finite_float,
    resolve_expected_grading_company,
    resolve_trusted_cycle_context,
)
from cardwatch.storage.dedup_store import DedupStore
from cardwatch.storage.memory_pipeline import AsyncMemoryPipeline

_VISION_ANALYZER_OVERRIDE: ContextVar[VisionAnalyzerFn | None] = ContextVar(
    "cardwatch_vision_analyzer_override", default=None
)


@contextmanager
def override_vision_analyzer(analyzer: VisionAnalyzerFn | None) -> Iterator[None]:
    """Concurrency-safe context manager injecting a deterministic VisionAnalyzerFn for tests/eval."""
    token = _VISION_ANALYZER_OVERRIDE.set(analyzer)
    try:
        yield
    finally:
        _VISION_ANALYZER_OVERRIDE.reset(token)


def _session_id_from(tool_context: ToolContext | None) -> str:
    if tool_context is None:
        return "default"
    session = getattr(tool_context, "session", None)
    return str(getattr(session, "id", "default")) if session is not None else "default"


def _user_id_from(tool_context: ToolContext | None, fallback: str) -> str:
    if tool_context is not None:
        session = getattr(tool_context, "session", None)
        uid = getattr(session, "user_id", None) if session is not None else None
        if uid:
            return str(uid)
    return fallback


def _subject_matches_text(target_subject: str, text: str) -> tuple[bool, bool]:
    """Return `(matched, full_match)` requiring a word-boundary match on the distinguishing surname/last token.

    Prevents false positives such as `"Victor Oladipo"` matching `"Victor Wembanyama"` on the
    shared first name alone.
    """
    tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9]+", target_subject) if len(tok) > 1]
    if not tokens or not text:
        return False, False
    lowered = text.lower()
    # Ignore trailing generic suffix like "ex" when picking the distinguishing name token
    core_tokens = [t for t in tokens if t not in {"ex", "gx", "vmax", "vstar", "jr", "sr"}] or tokens
    surname = core_tokens[-1]
    surname_hit = bool(re.search(rf"\b{re.escape(surname)}\b", lowered))
    if not surname_hit:
        return False, False
    all_hit = all(bool(re.search(rf"\b{re.escape(t)}\b", lowered)) for t in core_tokens)
    return True, all_hit


async def fetch_category_card_listings(
    category: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Fetch public trading card listings for a configured marketplace category.

    Reads the marketplace backend from environment settings (`mock` by default or
    `http_json` when configured locally). Scrubs PII across all untrusted text fields at
    ingestion and returns a structured GuidedToolError instead of crashing on bad categories.

    Args:
        category: Target card category (`basketball`, `baseball`, `pokemon`, `tcg_other`).
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Dict with `status="success"` and validated `listings` list, or a GuidedToolError dict.
    """
    logger = get_audit_logger()
    tracing = get_tracing_manager()
    sid = _session_id_from(tool_context)
    t0 = time.perf_counter()

    with tracing.start_span("tool.fetch_category_card_listings", attributes={"category": category}):
        logger.log_intent(
            action="fetch_category_card_listings",
            agent="CategoryScanner",
            session_id=sid,
            details={"category": category},
        )
        try:
            provider = create_catalog_provider(CardWatchSettings())
            listings = await provider.fetch_listings(category=category)
            serialized = [item.model_dump() for item in listings]
            logger.log_outcome(
                action="fetch_category_card_listings",
                agent="CategoryScanner",
                session_id=sid,
                status="success",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"category": category, "count": len(serialized)},
            )
            return {"status": "success", "category": category, "listings": serialized}
        except CatalogProviderError as exc:
            err = GuidedToolError(
                error_code=exc.error_code,
                message=exc.message,
                recovery_hint=exc.recovery_hint,
            )
            logger.log_outcome(
                action="fetch_category_card_listings",
                agent="CategoryScanner",
                session_id=sid,
                status="error",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"error_code": exc.error_code},
            )
            return err.model_dump()


def filter_unnotified_listings(
    listings: list[dict[str, Any]],
    rule_id: str,
    max_price_usd: float,
    grading_companies: list[str] | None = None,
    min_grade: float | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Apply deterministic Stage 1 filtering: hard budget ceiling, grade floor, and anti-spam dedup.

    Removes listings exceeding `max_price_usd`, failing grading requirements (`RAW` skips
    `min_grade` comparison), or already recorded as `notified`/`dismissed` in `DedupStore`.

    Args:
        listings: List of normalized CardListing dicts from `fetch_category_card_listings`.
        rule_id: WatchRule ID used as part of the `(listing_id, rule_id)` dedup primary key.
        max_price_usd: Hard budget ceiling in USD; listings above this price are dropped.
        grading_companies: Optional list of accepted grading companies (`PSA`, `BGS`, `CGC`, `RAW`).
        min_grade: Optional minimum numeric grade enforced on non-RAW slabs.
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Dict containing surviving `candidates`, `skipped_duplicates`, and `dropped_over_budget`.
    """
    logger = get_audit_logger()
    tracing = get_tracing_manager()
    sid = _session_id_from(tool_context)
    t0 = time.perf_counter()

    with tracing.start_span(
        "tool.filter_unnotified_listings",
        attributes={"rule_id": rule_id, "input_count": len(listings), "max_price_usd": max_price_usd},
    ):
        logger.log_intent(
            action="filter_unnotified_listings",
            agent="IntakeAndPreFilterAgent",
            session_id=sid,
            details={"rule_id": rule_id, "input_count": len(listings), "max_price_usd": max_price_usd},
        )

        parsed_max_price = parse_finite_float(max_price_usd)
        if parsed_max_price is None or parsed_max_price <= 0:
            err = GuidedToolError(
                error_code="INVALID_BUDGET",
                message="max_price_usd must be a finite strictly positive number.",
                recovery_hint="Pass a finite positive max_price_usd value from the active WatchRule.",
            )
            logger.log_outcome(
                action="filter_unnotified_listings",
                agent="IntakeAndPreFilterAgent",
                session_id=sid,
                status="error",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"error_code": err.error_code},
            )
            return err.model_dump()

        parsed_min_grade: float | None = None
        if min_grade is not None:
            parsed_min_grade = parse_finite_float(min_grade)
            if parsed_min_grade is None or parsed_min_grade < 0:
                err = GuidedToolError(
                    error_code="INVALID_BUDGET",
                    message="min_grade must be a finite non-negative number when provided.",
                    recovery_hint="Pass a finite min_grade value (or null) from the active WatchRule.",
                )
                logger.log_outcome(
                    action="filter_unnotified_listings",
                    agent="IntakeAndPreFilterAgent",
                    session_id=sid,
                    status="error",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    details={"error_code": err.error_code},
                )
                return err.model_dump()

        settings = CardWatchSettings()
        allowed_companies = {c.upper() for c in (grading_companies or ["PSA", "BGS", "CGC", "RAW"])}

        with DedupStore(settings.resolved_dedup_url) as store:
            all_ids = [str(item.get("listing_id", "")) for item in listings if item.get("listing_id")]
            unseen_ids = set(store.filter_new_ids(all_ids, rule_id))

        candidates: list[dict[str, Any]] = []
        skipped_duplicates = 0
        dropped_over_budget = 0
        dropped_grade = 0

        for item in listings:
            lid = str(item.get("listing_id", ""))
            if lid not in unseen_ids:
                skipped_duplicates += 1
                continue
            price = parse_finite_float(item.get("price_usd"))
            if price is None or price < 0 or price > parsed_max_price:
                dropped_over_budget += 1
                continue
            company = str(item.get("grading_company", "RAW")).upper()
            grade_val = parse_finite_float(item.get("grade")) if item.get("grade") is not None else None
            if company not in allowed_companies:
                dropped_grade += 1
                continue
            if company != "RAW" and parsed_min_grade is not None:
                if grade_val is None or grade_val < parsed_min_grade:
                    dropped_grade += 1
                    continue
            candidates.append(item)

        logger.log_outcome(
            action="filter_unnotified_listings",
            agent="IntakeAndPreFilterAgent",
            session_id=sid,
            status="success",
            latency_ms=(time.perf_counter() - t0) * 1000,
            details={
                "rule_id": rule_id,
                "surviving": len(candidates),
                "skipped_duplicates": skipped_duplicates,
                "dropped_over_budget": dropped_over_budget,
            },
        )
        return {
            "status": "success",
            "rule_id": rule_id,
            "candidates": candidates,
            "skipped_duplicates": skipped_duplicates,
            "dropped_over_budget": dropped_over_budget,
            "dropped_grade": dropped_grade,
        }


def evaluate_semantic_match_heuristics(
    listing: dict[str, Any],
    target_subject: str,
    keywords_exclude: list[str] | None = None,
) -> dict[str, Any]:
    """Perform deterministic pre-check isolating card title from seller_name and negation cues.

    Prevents classic false positives where the target player's name appears only in the
    seller's storefront name (e.g., `WembanyamaCardsShop`), shares only a first name
    (e.g., `Victor Oladipo`), or appears inside negation text (`"Not Wembanyama"`).
    Used as an auxiliary evidence tool alongside LLM semantic reasoning in `SemanticMatchAgent`.

    Args:
        listing: CardListing dict containing `listing_id`, `title`, `description`, `seller_name`.
        target_subject: Canonical target player/character name (e.g., `"Victor Wembanyama"`).
        keywords_exclude: Optional exclusion phrases such as `["reprint", "empty box"]`.

    Returns:
        Serialized `SemanticMatchResult` dict with `is_target_card`, `rejection_reason`, `confidence`.
    """
    lid = str(listing.get("listing_id", "unknown"))
    title = str(listing.get("title", ""))
    desc = str(listing.get("description", ""))
    seller_name = str(listing.get("seller_name", ""))

    title_lower = title.lower()
    desc_lower = desc.lower()
    subject_tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9]+", target_subject) if len(tok) > 1]
    core_tokens = [t for t in subject_tokens if t not in {"ex", "gx", "vmax", "vstar", "jr", "sr"}] or subject_tokens
    surname = core_tokens[-1] if core_tokens else target_subject.lower()

    for bad_kw in keywords_exclude or []:
        if bad_kw.lower() in title_lower or bad_kw.lower() in desc_lower:
            return SemanticMatchResult(
                listing_id=lid,
                is_target_card=False,
                rejection_reason=f"Listing matches exclusion keyword '{bad_kw}'.",
                confidence=0.97,
            ).model_dump()

    negation_re = re.compile(rf"\b(?:not|no|without|non)\s+(?:[a-z]+\s+){{0,2}}{re.escape(surname)}\b")
    if negation_re.search(title_lower) or negation_re.search(desc_lower):
        return SemanticMatchResult(
            listing_id=lid,
            is_target_card=False,
            rejection_reason=(
                f"Negation phrase detected for '{target_subject}' in listing text "
                f"(seller_name='{seller_name}' ignored)."
            ),
            confidence=0.95,
        ).model_dump()

    matched, full_match = _subject_matches_text(target_subject, title)
    if not matched:
        return SemanticMatchResult(
            listing_id=lid,
            is_target_card=False,
            rejection_reason=(
                f"Target '{target_subject}' surname not found in card title (seller_name='{seller_name}' ignored)."
            ),
            confidence=0.94,
        ).model_dump()

    return SemanticMatchResult(
        listing_id=lid,
        is_target_card=True,
        rejection_reason=None,
        confidence=0.96 if full_match else 0.78,
    ).model_dump()


def inspect_listing_risk_and_authenticity(
    listing: dict[str, Any],
    historical_seller_notes: list[str] | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Inspect a marketplace listing for indirect prompt injection, scams, and low seller trust.

    Uses the single-source `policies.yaml` patterns (never diverging from `SafetyGuardrailPlugin`),
    honors Stage 1 `injection_quarantined` flags, scrubs raw seller PII, and includes
    `seller_id`/`seller_name` so downstream async memory notes remain queryable by seller.

    Args:
        listing: CardListing dict to evaluate.
        historical_seller_notes: Optional prior risk notes loaded from long-term memory.
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Serialized `ListingRiskReport` dict with `risk_level`, `prompt_injection_detected`, and flags.
    """
    logger = get_audit_logger()
    tracing = get_tracing_manager()
    redactor = PiiRedactor()
    policy, _ = load_policy_yaml()
    sid = _session_id_from(tool_context)
    t0 = time.perf_counter()

    lid = str(listing.get("listing_id", "unknown"))
    seller_id = str(listing.get("seller_id", ""))
    seller_name = redactor.scrub_text(str(listing.get("seller_name", "")))

    with tracing.start_span(
        "tool.inspect_listing_risk_and_authenticity",
        attributes={"listing_id": lid, "seller_id": seller_id},
    ):
        logger.log_intent(
            action="inspect_listing_risk_and_authenticity",
            agent="ListingRiskAgent",
            session_id=sid,
            details={"listing_id": lid, "seller_id": seller_id},
        )

        title = str(listing.get("title", ""))
        desc = str(listing.get("description", ""))
        combined = f"{title}\n{desc}"
        combined_lower = combined.lower()
        flags: list[str] = []

        injection_detected = bool(listing.get("injection_quarantined", False)) or bool(
            detect_injection_phrases(combined, policy)
        )
        if injection_detected:
            flags.append("prompt_injection_attempt")

        for scam_kw in get_scam_phrases(policy):
            if scam_kw.lower() in combined_lower:
                flags.append(f"scam_phrase:{scam_kw}")

        parsed_rating = parse_finite_float(listing.get("seller_rating", 5.0))
        seller_rating = parsed_rating if (parsed_rating is not None and 0.0 <= parsed_rating <= 5.0) else 0.0
        if seller_rating < get_min_trusted_seller_rating(policy):
            flags.append(f"low_seller_rating:{seller_rating}")

        notes = list(historical_seller_notes or [])
        if notes:
            flags.append("historical_seller_warning")

        if injection_detected or any(f.startswith("scam_phrase:") for f in flags):
            risk_level = "high"
        elif flags:
            risk_level = "medium"
        else:
            risk_level = "low"

        summary = (
            f"Quarantined untrusted listing from seller {seller_name} ({seller_id}) "
            "containing prompt-injection directives."
            if injection_detected
            else redactor.scrub_text(
                f"Seller {seller_name} ({seller_id}) rating {seller_rating:.2f}; flags={flags or ['clean']}."
            )
        )
        report = ListingRiskReport(
            listing_id=lid,
            seller_id=seller_id,
            seller_name=seller_name,
            risk_level=risk_level,  # type: ignore[arg-type]
            prompt_injection_detected=injection_detected,
            risk_flags=flags,
            historical_seller_notes=[redactor.scrub_text(n) for n in notes],
            sanitized_summary=summary,
        )
        logger.log_outcome(
            action="inspect_listing_risk_and_authenticity",
            agent="ListingRiskAgent",
            session_id=sid,
            status="success",
            latency_ms=(time.perf_counter() - t0) * 1000,
            details={"listing_id": lid, "risk_level": risk_level, "injection": injection_detected},
        )
        return report.model_dump()


async def query_seller_memory_notes(
    seller_name: str,
    user_id: str = "default_collector",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Read historical seller-risk or dismissal memory notes from the long-term memory store.

    Resolves the active user scope from `tool_context.session.user_id` when available for
    strict per-user isolation, and delegates to `tool_context.search_memory` when running
    against `vertex_agent_engine`.

    Args:
        seller_name: Storefront name or seller ID to search in long-term memory.
        user_id: Fallback collector scope ID when invoked outside an active ADK session.
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Dict with `status="success"` and list of scrubbed memory `notes`.
    """
    settings = CardWatchSettings()
    resolved_uid = _user_id_from(tool_context, user_id)
    notes: list[str] = []

    if (
        settings.storage_backend == "vertex_agent_engine"
        and tool_context is not None
        and hasattr(tool_context, "search_memory")
    ):
        resp = await tool_context.search_memory(query=seller_name)
        for mem in getattr(resp, "memories", None) or []:
            content = getattr(mem, "content", None)
            if content and getattr(content, "parts", None):
                notes.append(" ".join(str(p.text) for p in content.parts if getattr(p, "text", None)))
    else:
        pipeline = AsyncMemoryPipeline(db_path_or_url=settings.resolved_memory_url)
        try:
            records = await pipeline.search_memories(user_id=resolved_uid, query=seller_name, limit=5)
            notes = [r["content"] for r in records]
        finally:
            pipeline.close()

    return {
        "status": "success",
        "user_id": resolved_uid,
        "seller_name": seller_name,
        "notes": notes,
    }


def _extract_numeric_grade(grade_str: str | None) -> float | None:
    if not grade_str:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)", grade_str)
    return float(match.group(1)) if match else None


def _record_visual_status_in_state(tool_context: ToolContext | None, listing_id: str, visual_status: str) -> None:
    if tool_context is None:
        return
    state = getattr(tool_context, "state", None)
    if state is None:
        return
    current = dict(state.get("active_visual_status_map") or {})
    current[listing_id] = visual_status
    state["active_visual_status_map"] = current


async def verify_card_image_matches_rule(
    listing_id: str,
    image_uri: str | None,
    target_subject: str,
    expected_grading_company: str = "PSA",
    expected_min_grade: float | None = 10.0,
    require_visual_verification: bool = True,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Verify a card listing image against the target subject and grade via multimodal vision.

    Enforces strict SSRF and local path-traversal validation before streaming any image
    (max 5 MB, `image/*` MIME). Writes the authoritative `visual_status` into
    `tool_context.state["active_visual_status_map"]` so downstream guardrails cannot be spoofed.

    Args:
        listing_id: Unique marketplace listing ID being verified.
        image_uri: Public HTTPS image URL or whitelisted mock fixture path (may be None).
        target_subject: Canonical player or character expected on the card.
        expected_grading_company: Expected grading company (`PSA`, `BGS`, `CGC`, `RAW`).
        expected_min_grade: Expected minimum numeric grade on graded slabs.
        require_visual_verification: If False, skips multimodal inspection with status `'skipped'`.
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Serialized `VisualVerificationReport` dict (or GuidedToolError on blocked/unsafe URI).
    """
    logger = get_audit_logger()
    tracing = get_tracing_manager()
    sid = _session_id_from(tool_context)
    inv_id = getattr(tool_context, "invocation_id", None) if tool_context is not None else None
    t0 = time.perf_counter()

    # Fail closed unless invoked with an ADK tool_context holding trusted Stage 1 state
    state = getattr(tool_context, "state", None) if tool_context is not None else None
    if state is None:
        return GuidedToolError(
            error_code="MISSING_TRUSTED_STAGE1_STATE",
            message="verify_card_image_matches_rule requires an ADK tool_context with Stage 1 state.",
            recovery_hint="Invoke verify_card_image_matches_rule via the ADK Runner after Stage 1 intake.",
        ).model_dump()

    trusted_rule, trusted_candidates, _ = resolve_trusted_cycle_context(state, invocation_id=inv_id)
    if not isinstance(trusted_rule, dict) or not isinstance(trusted_candidates, list):
        return GuidedToolError(
            error_code="MISSING_TRUSTED_STAGE1_STATE",
            message="Trusted Stage 1 state is required before visual verification.",
            recovery_hint="Run Stage 1 intake_and_prefilter_agent before verifying card images.",
        ).model_dump()
    match_c = next(
        (c for c in trusted_candidates if isinstance(c, dict) and str(c.get("listing_id")) == listing_id),
        None,
    )
    if match_c is None:
        return GuidedToolError(
            error_code="UNKNOWN_OR_UNFILTERED_LISTING",
            message=f"Listing '{listing_id}' is not present in trusted Stage 1 candidates.",
            recovery_hint="Only verify images for listings approved by Stage 1 intake.",
        ).model_dump()
    eff_image_uri = match_c.get("image_uri")
    eff_subject = str(trusted_rule["target_subject"]) if trusted_rule.get("target_subject") else target_subject
    eff_company = resolve_expected_grading_company(trusted_rule, match_c)
    eff_min_grade = trusted_rule.get("min_grade")
    eff_require_visual = bool(trusted_rule.get("require_visual_verification", True))

    grade_num = int(eff_min_grade) if eff_min_grade is not None and float(eff_min_grade).is_integer() else eff_min_grade
    expected_grade_label = (
        f"{eff_company} {grade_num}"
        if eff_company.upper() != "RAW" and eff_min_grade is not None
        else eff_company.upper()
    )

    with tracing.start_span(
        "tool.verify_card_image_matches_rule",
        attributes={"listing_id": listing_id, "expected_grade": expected_grade_label},
    ):
        logger.log_intent(
            action="verify_card_image_matches_rule",
            agent="VisualVerificationAgent",
            session_id=sid,
            details={"listing_id": listing_id, "target_subject": eff_subject},
        )

        if not eff_require_visual:
            report = VisualVerificationReport(
                listing_id=listing_id,
                visual_status="skipped",
                discrepancies=[],
                confidence=1.0,
            )
            _record_visual_status_in_state(tool_context, listing_id, "skipped")
            logger.log_outcome(
                action="verify_card_image_matches_rule",
                agent="VisualVerificationAgent",
                session_id=sid,
                status="success",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "visual_status": "skipped"},
            )
            return report.model_dump()

        if not eff_image_uri:
            report = VisualVerificationReport(
                listing_id=listing_id,
                visual_status="no_image",
                discrepancies=["Listing has no image_uri; fail-closed visual verification."],
                confidence=1.0,
            )
            _record_visual_status_in_state(tool_context, listing_id, "no_image")
            logger.log_outcome(
                action="verify_card_image_matches_rule",
                agent="VisualVerificationAgent",
                session_id=sid,
                status="success",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "visual_status": "no_image"},
            )
            return report.model_dump()

        settings = CardWatchSettings()
        allow_local = settings.marketplace_provider == "mock"
        try:
            kind, resolved = await asyncio.to_thread(
                validate_image_uri, str(eff_image_uri), allow_local_fixtures=allow_local
            )
            override_fn = _VISION_ANALYZER_OVERRIDE.get()
            if override_fn is not None and kind == "local":
                assert isinstance(resolved, Path)
                raw_vision = override_fn(resolved, eff_subject, expected_grade_label)
            else:
                img_bytes, mime_type = await load_safe_image_bytes(str(eff_image_uri), allow_local_fixtures=allow_local)
                raw_vision = await analyze_card_image_multimodal(
                    image_bytes=img_bytes,
                    mime_type=mime_type,
                    target_subject=eff_subject,
                    expected_grade=expected_grade_label,
                    settings=settings,
                )

            if not isinstance(raw_vision, dict):
                raise ValueError(f"Vision analyzer returned non-object JSON: {type(raw_vision).__name__}")

            raw_subject = raw_vision.get("detected_subject")
            raw_grade = raw_vision.get("detected_grade")
            detected_subject = str(raw_subject) if raw_subject is not None else None
            detected_grade = str(raw_grade) if raw_grade is not None else None
            is_readable = bool(raw_vision.get("is_readable", True))
            parsed_conf = parse_finite_float(raw_vision.get("confidence"))
            confidence = max(0.0, min(1.0, parsed_conf if parsed_conf is not None else 0.0))

            if not is_readable:
                status = "unreadable"
                discrepancies = ["Card image or slab label is unreadable; requires manual review."]
            else:
                discrepancies = []
                subj_ok, _ = _subject_matches_text(eff_subject, str(detected_subject or ""))
                if not subj_ok:
                    discrepancies.append(f"Expected subject '{eff_subject}', image shows '{detected_subject}'.")

                if eff_company.upper() != "RAW":
                    detected_grade_str = str(detected_grade or "")
                    if eff_company.upper() not in detected_grade_str.upper():
                        discrepancies.append(
                            f"Expected grading company '{eff_company}', image shows '{detected_grade}'."
                        )
                    numeric_detected = _extract_numeric_grade(detected_grade_str)
                    if eff_min_grade is not None and (
                        numeric_detected is None or numeric_detected < float(eff_min_grade)
                    ):
                        discrepancies.append(
                            f"Title/rule expects {expected_grade_label}, slab image shows '{detected_grade}'."
                        )
                status = "mismatch" if discrepancies else "verified_match"

            report = VisualVerificationReport(
                listing_id=listing_id,
                visual_status=status,  # type: ignore[arg-type]
                detected_subject=detected_subject,
                detected_grade=detected_grade,
                discrepancies=discrepancies,
                confidence=confidence,
            )
            _record_visual_status_in_state(tool_context, listing_id, status)
            logger.log_outcome(
                action="verify_card_image_matches_rule",
                agent="VisualVerificationAgent",
                session_id=sid,
                status="success",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "visual_status": status},
            )
            return report.model_dump()
        except ImageSecurityError as exc:
            _record_visual_status_in_state(tool_context, listing_id, "unreadable")
            logger.log_outcome(
                action="verify_card_image_matches_rule",
                agent="VisualVerificationAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "reason": str(exc)},
            )
            return GuidedToolError(
                error_code="UNSAFE_IMAGE_URI",
                message=str(exc),
                recovery_hint="Reject unsafe or private-network image URLs and suppress clean dispatch.",
            ).model_dump()
        except Exception as exc:
            _record_visual_status_in_state(tool_context, listing_id, "unreadable")
            report = VisualVerificationReport(
                listing_id=listing_id,
                visual_status="unreadable",
                discrepancies=[f"Vision inspection unavailable or unreadable: {exc}"],
                confidence=0.0,
            )
            logger.log_outcome(
                action="verify_card_image_matches_rule",
                agent="VisualVerificationAgent",
                session_id=sid,
                status="error",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "visual_status": "unreadable"},
            )
            return report.model_dump()


def record_notified_listing(
    listing_id: str,
    rule_id: str,
    title: str,
    price_usd: float,
    status: str = "notified",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Persist a `(listing_id, rule_id)` pair in DedupStore as `notified` or `dismissed`.

    Prevents alert spam across future scheduled polling cycles and process restarts.

    Args:
        listing_id: Unique marketplace listing ID.
        rule_id: Active WatchRule ID.
        title: Listing title stored for audit history.
        price_usd: Listing price in USD.
        status: Either `'notified'` (alert sent) or `'dismissed'` (rejected by HITL/user).
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Dict with `status="success"` and recorded dedup metadata, or GuidedToolError.
    """
    if status not in {"notified", "dismissed"}:
        return GuidedToolError(
            error_code="INVALID_DEDUP_STATUS",
            message=f"Invalid dedup status '{status}'.",
            recovery_hint="Pass status='notified' or status='dismissed'.",
        ).model_dump()

    settings = CardWatchSettings()
    policy, policy_err = load_policy_yaml()
    if policy_err is not None:
        return GuidedToolError(
            error_code="POLICY_LOAD_FAILURE_FAIL_CLOSED",
            message=policy_err,
            recovery_hint="Fix policies.yaml before retrying.",
        ).model_dump()
    env_cfg = policy.get("environments", {}).get(settings.environment, {})
    allowed_tools = set(env_cfg.get("allowed_tools", []))
    blocked_tools = set(env_cfg.get("blocked_tools", []))
    if "record_notified_listing" in blocked_tools or (
        "*" not in allowed_tools and "record_notified_listing" not in allowed_tools
    ):
        return GuidedToolError(
            error_code="TOOL_NOT_ALLOWED_IN_ENV",
            message=f"Tool 'record_notified_listing' is disabled in environment '{settings.environment}'.",
            recovery_hint="Use dispatch_card_alert_notification to persist processed listings.",
        ).model_dump()

    state = getattr(tool_context, "state", None) if tool_context is not None else None
    if state is None:
        return GuidedToolError(
            error_code="MISSING_TRUSTED_STAGE1_STATE",
            message="record_notified_listing requires an ADK tool_context with Stage 1 state.",
            recovery_hint="Use dispatch_card_alert_notification or pass an active Stage 1 tool_context.",
        ).model_dump()

    inv_id = getattr(tool_context, "invocation_id", None)
    trusted_rule, trusted_candidates, _ = resolve_trusted_cycle_context(state, invocation_id=inv_id)
    if not isinstance(trusted_rule, dict) or not isinstance(trusted_candidates, list):
        return GuidedToolError(
            error_code="MISSING_TRUSTED_STAGE1_STATE",
            message="Trusted Stage 1 state is required before writing DedupStore.",
            recovery_hint="Use dispatch_card_alert_notification to persist processed listings.",
        ).model_dump()
    eff_rule_id = str(trusted_rule.get("rule_id") or "").strip()
    match_c = next(
        (c for c in trusted_candidates if isinstance(c, dict) and str(c.get("listing_id")) == listing_id),
        None,
    )
    if not eff_rule_id or match_c is None:
        return GuidedToolError(
            error_code="UNKNOWN_OR_UNFILTERED_LISTING",
            message=f"Listing '{listing_id}' is not present in trusted Stage 1 candidates.",
            recovery_hint="Only record listings belonging to the active WatchRule.",
        ).model_dump()

    eff_price = parse_finite_float(match_c.get("price_usd", price_usd))
    if eff_price is None or eff_price < 0:
        return GuidedToolError(
            error_code="INVALID_PRICE",
            message="price_usd must be a finite non-negative number.",
            recovery_hint="Provide a valid numeric price_usd.",
        ).model_dump()
    eff_title = str(match_c.get("title") or "") if "title" in match_c else title

    with DedupStore(settings.resolved_dedup_url) as store:
        store.mark_status(
            listing_id=listing_id,
            rule_id=eff_rule_id,
            status=status,  # type: ignore[arg-type]
            title=eff_title,
            price_usd=eff_price,
        )
    return {
        "status": "success",
        "listing_id": listing_id,
        "rule_id": eff_rule_id,
        "recorded_status": status,
    }


def _save_pending_hitl_snapshot(
    state: Any,
    invocation_id: str | None,
    listing_id: str,
    rule: dict[str, Any] | None,
    candidates: list[Any] | None,
    visual_map: dict[str, Any] | None,
) -> None:
    """Persist an immutable per-invocation snapshot so later scheduled polls cannot clobber HITL."""
    if state is None or not invocation_id or not isinstance(rule, dict) or not isinstance(candidates, list):
        return
    pending_map = dict(state.get("active_pending_hitl") or {})
    existing = dict(pending_map.get(str(invocation_id)) or {})
    pending_listings = list(existing.get("pending_listings") or [])
    if listing_id not in pending_listings:
        pending_listings.append(listing_id)
    pending_map[str(invocation_id)] = {
        "watch_rule": dict(rule),
        "candidates": [dict(c) if isinstance(c, dict) else c for c in candidates],
        "visual_status_map": dict(visual_map or {}),
        "alert_plan": existing.get("alert_plan") or state.get("active_alert_plan"),
        "risk_reports": existing.get("risk_reports") or state.get("active_risk_reports"),
        "pending_listings": pending_listings,
        "created_at_iso": existing.get("created_at_iso") or datetime.now(timezone.utc).isoformat(),
    }
    state["active_pending_hitl"] = pending_map


def _clear_pending_hitl_listing(state: Any, invocation_id: str | None, listing_id: str) -> None:
    """Remove a resolved listing from an invocation's pending HITL snapshot (keeping candidates for memory)."""
    if state is None or not invocation_id:
        return
    pending_map = dict(state.get("active_pending_hitl") or {})
    existing = pending_map.get(str(invocation_id))
    if not isinstance(existing, dict):
        return
    updated = dict(existing)
    updated["pending_listings"] = [lid for lid in (updated.get("pending_listings") or []) if lid != listing_id]
    pending_map[str(invocation_id)] = updated
    state["active_pending_hitl"] = pending_map


def dispatch_card_alert_notification(
    listing_id: str,
    rule_id: str,
    title: str,
    price_usd: float,
    max_price_usd: float,
    listing_url: str,
    notify_channel: str = "console",
    visual_status: str = "unreadable",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Dispatch a verified card alert with HITL pause for high-value cards and atomic dedup.

    Defaults `visual_status` to `'unreadable'` (fail-closed). When invoked with an ADK
    `tool_context`, fails closed unless trusted Stage 1 `active_watch_rule` and
    `active_candidates` (or the invocation's `active_pending_hitl` snapshot) contain the
    listing, and pins `rule_id`, `notify_channel`, `price_usd`, `max_price_usd`, `title`,
    `listing_url`, `require_visual_verification`, and `visual_status` to trusted state.
    Checks idempotency against `DedupStore` first; approvals record `notified` and
    rejections record `dismissed`.

    Args:
        listing_id: Unique marketplace listing ID.
        rule_id: Matched WatchRule ID (overridden by trusted state when present).
        title: Card listing title (overridden by trusted state when present).
        price_usd: Listing price in USD (overridden by trusted state when present).
        max_price_usd: Active WatchRule budget ceiling (overridden by trusted state when present).
        listing_url: Public URL to the card listing (overridden by trusted state when present).
        notify_channel: Delivery channel (`'console'` or `'webhook'`, overridden by trusted rule).
        visual_status: Outcome from `verify_card_image_matches_rule` (default `'unreadable'`).
        tool_context: ADK ToolContext required for HITL `request_confirmation`.

    Returns:
        Dict describing `'dispatched'`, `'pending_human_approval'`, `'rejected_by_human'`,
        `'already_processed'`, or a `GuidedToolError`.
    """
    logger = get_audit_logger()
    tracing = get_tracing_manager()
    sid = _session_id_from(tool_context)
    inv_id = getattr(tool_context, "invocation_id", None) if tool_context is not None else None
    t0 = time.perf_counter()
    settings = CardWatchSettings()

    state = getattr(tool_context, "state", None) if tool_context is not None else None
    trusted_rule: dict[str, Any] | None = None
    trusted_candidates: list[Any] | None = None
    trusted_vmap: dict[str, Any] | None = None

    with tracing.start_span(
        "tool.dispatch_card_alert_notification",
        attributes={"listing_id": listing_id, "rule_id": rule_id},
    ) as span:
        if state is None:
            err = GuidedToolError(
                error_code="MISSING_TRUSTED_STAGE1_STATE",
                message="dispatch_card_alert_notification requires an ADK tool_context with Stage 1 state.",
                recovery_hint="Invoke dispatch_card_alert_notification via the ADK Runner after Stage 1 intake.",
            )
            logger.log_outcome(
                action="dispatch_card_alert_notification",
                agent="NotificationDispatchAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "error_code": err.error_code},
            )
            return err.model_dump()

        trusted_rule, trusted_candidates, trusted_vmap = resolve_trusted_cycle_context(state, invocation_id=inv_id)
        if not isinstance(trusted_rule, dict) or not isinstance(trusted_candidates, list):
            err = GuidedToolError(
                error_code="MISSING_TRUSTED_STAGE1_STATE",
                message="Trusted Stage 1 active_watch_rule and active_candidates are required before dispatch.",
                recovery_hint="Run Stage 1 intake_and_prefilter_agent before dispatching alerts.",
            )
            logger.log_outcome(
                action="dispatch_card_alert_notification",
                agent="NotificationDispatchAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "error_code": err.error_code},
            )
            return err.model_dump()

        eff_rule_id = str(trusted_rule.get("rule_id") or "").strip()
        if not eff_rule_id:
            err = GuidedToolError(
                error_code="MISSING_TRUSTED_STAGE1_STATE",
                message="Trusted active_watch_rule is missing a valid rule_id.",
                recovery_hint="Provide a WatchRule with a non-empty rule_id.",
            )
            logger.log_outcome(
                action="dispatch_card_alert_notification",
                agent="NotificationDispatchAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "error_code": err.error_code},
            )
            return err.model_dump()

        match_c = next(
            (c for c in trusted_candidates if isinstance(c, dict) and str(c.get("listing_id")) == listing_id),
            None,
        )
        if match_c is None:
            err = GuidedToolError(
                error_code="UNKNOWN_OR_UNFILTERED_LISTING",
                message=f"Listing '{listing_id}' is not present in trusted Stage 1 candidates.",
                recovery_hint="Only dispatch listings approved by Stage 1 intake.",
            )
            logger.log_outcome(
                action="dispatch_card_alert_notification",
                agent="NotificationDispatchAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "error_code": err.error_code},
            )
            return err.model_dump()

        if match_c.get("injection_quarantined") is True:
            err = GuidedToolError(
                error_code="QUARANTINED_INJECTION_BLOCKED",
                message=f"Listing '{listing_id}' is quarantined for indirect prompt injection.",
                recovery_hint="Never dispatch quarantined listings.",
            )
            logger.log_outcome(
                action="dispatch_card_alert_notification",
                agent="NotificationDispatchAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "error_code": err.error_code},
            )
            return err.model_dump()

        parsed_price = parse_finite_float(match_c.get("price_usd"))
        parsed_trusted_max = parse_finite_float(trusted_rule.get("max_price_usd"))
        if parsed_price is None or parsed_price < 0 or parsed_trusted_max is None or parsed_trusted_max <= 0:
            err = GuidedToolError(
                error_code="MISSING_PRICE_OR_BUDGET_FAIL_CLOSED",
                message="Finite authoritative price_usd and positive max_price_usd are required before dispatch.",
                recovery_hint="Ensure Stage 1 candidate and active WatchRule contain valid numeric prices.",
            )
            logger.log_outcome(
                action="dispatch_card_alert_notification",
                agent="NotificationDispatchAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "error_code": err.error_code},
            )
            return err.model_dump()

        parsed_arg_max = parse_finite_float(max_price_usd)
        if parsed_arg_max is None or parsed_arg_max <= 0:
            err = GuidedToolError(
                error_code="INVALID_BUDGET",
                message="max_price_usd must be a finite positive number.",
                recovery_hint="Pass the finite positive max_price_usd from the active WatchRule.",
            )
            logger.log_outcome(
                action="dispatch_card_alert_notification",
                agent="NotificationDispatchAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "error_code": err.error_code},
            )
            return err.model_dump()

        require_visual = bool(trusted_rule.get("require_visual_verification", True))
        eff_channel = str(trusted_rule.get("notify_channel") or "console").strip() or "console"
        policy, policy_err = load_policy_yaml()
        if policy_err is not None:
            err = GuidedToolError(
                error_code="POLICY_LOAD_FAILURE_FAIL_CLOSED",
                message=policy_err,
                recovery_hint="Fix policies.yaml before dispatching alerts.",
            )
            logger.log_outcome(
                action="dispatch_card_alert_notification",
                agent="NotificationDispatchAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "error_code": err.error_code},
            )
            return err.model_dump()
        env_blocked_channels = set(
            policy.get("environments", {}).get(settings.environment, {}).get("blocked_channels", [])
        )
        if eff_channel in env_blocked_channels:
            err = GuidedToolError(
                error_code="CHANNEL_BLOCKED_IN_ENV",
                message=f"Notification channel '{eff_channel}' is disabled in '{settings.environment}'.",
                recovery_hint="Update the WatchRule notify_channel for this environment.",
            )
            logger.log_outcome(
                action="dispatch_card_alert_notification",
                agent="NotificationDispatchAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "error_code": err.error_code},
            )
            return err.model_dump()

        eff_price = parsed_price
        eff_max_price = min(parsed_trusted_max, parsed_arg_max)
        eff_title = str(match_c.get("title") or "") if "title" in match_c else title
        eff_url = str(match_c.get("listing_url") or "") if "listing_url" in match_c else listing_url
        if isinstance(trusted_vmap, dict) and listing_id in trusted_vmap:
            eff_visual = str(trusted_vmap[listing_id])
        elif require_visual:
            eff_visual = "unreadable"
        else:
            eff_visual = visual_status

        span.set_attribute("rule_id", eff_rule_id)
        span.set_attribute("price_usd", eff_price)
        logger.log_intent(
            action="dispatch_card_alert_notification",
            agent="NotificationDispatchAgent",
            session_id=sid,
            details={
                "listing_id": listing_id,
                "rule_id": eff_rule_id,
                "price_usd": eff_price,
                "notify_channel": eff_channel,
                "visual_status": eff_visual,
            },
        )

        with DedupStore(settings.resolved_dedup_url) as store:
            existing_status = store.get_status(listing_id, eff_rule_id)
            if existing_status is not None:
                _clear_pending_hitl_listing(state, inv_id, listing_id)
                logger.log_outcome(
                    action="dispatch_card_alert_notification",
                    agent="NotificationDispatchAgent",
                    session_id=sid,
                    status="already_processed",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    details={"listing_id": listing_id, "existing_status": existing_status},
                )
                return {
                    "status": "already_processed",
                    "listing_id": listing_id,
                    "rule_id": eff_rule_id,
                    "existing_status": existing_status,
                }

        if eff_price > eff_max_price:
            err = GuidedToolError(
                error_code="HARD_BUDGET_CEILING_EXCEEDED",
                message=f"Price ${eff_price:.2f} exceeds max_price_usd ${eff_max_price:.2f}.",
                recovery_hint="Skip notification for over-budget listings.",
            )
            logger.log_outcome(
                action="dispatch_card_alert_notification",
                agent="NotificationDispatchAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "error_code": err.error_code},
            )
            return err.model_dump()

        if require_visual and eff_visual == "mismatch":
            err = GuidedToolError(
                error_code="VISUAL_MISMATCH_BLOCKED",
                message="Card image contradicts the listing title or watch rule.",
                recovery_hint="Suppress clean notification and do not dispatch.",
            )
            logger.log_outcome(
                action="dispatch_card_alert_notification",
                agent="NotificationDispatchAgent",
                session_id=sid,
                status="blocked",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"listing_id": listing_id, "error_code": err.error_code},
            )
            return err.model_dump()

        # Strict whitelist when visual verification is required: only "verified_match" bypasses HITL
        requires_hitl = eff_price >= settings.hitl_threshold_usd or (require_visual and eff_visual != "verified_match")
        if requires_hitl:
            confirmation = getattr(tool_context, "tool_confirmation", None) if tool_context else None
            if confirmation is None:
                if not callable(getattr(tool_context, "request_confirmation", None)):
                    code = (
                        "VISUAL_UNVERIFIED_FAIL_CLOSED"
                        if (require_visual and eff_visual != "verified_match")
                        else "HITL_CONFIRMATION_REQUIRED"
                    )
                    err = GuidedToolError(
                        error_code=code,
                        message=(
                            f"HITL confirmation required for listing '{listing_id}', "
                            "but runtime lacks request_confirmation."
                        ),
                        recovery_hint="Invoke dispatch_card_alert_notification inside a resumable ADK Runner.",
                    )
                    logger.log_outcome(
                        action="dispatch_card_alert_notification",
                        agent="NotificationDispatchAgent",
                        session_id=sid,
                        status="blocked",
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        details={"listing_id": listing_id, "error_code": err.error_code},
                    )
                    return err.model_dump()
                _save_pending_hitl_snapshot(state, inv_id, listing_id, trusted_rule, trusted_candidates, trusted_vmap)
                tool_context.request_confirmation(
                    hint=(
                        f"Approve high-value / unverified card alert for {listing_id} "
                        f"('{eff_title}', ${eff_price:.2f}, visual={eff_visual})?"
                    ),
                    payload={
                        "listing_id": listing_id,
                        "rule_id": eff_rule_id,
                        "price_usd": eff_price,
                        "visual_status": eff_visual,
                    },
                )
                logger.log_outcome(
                    action="dispatch_card_alert_notification",
                    agent="NotificationDispatchAgent",
                    session_id=sid,
                    status="pending_human_approval",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    details={"listing_id": listing_id, "price_usd": eff_price},
                )
                return {
                    "status": "pending_human_approval",
                    "listing_id": listing_id,
                    "rule_id": eff_rule_id,
                    "message": "Paused for human confirmation before dispatching alert.",
                }

            confirmed = bool(getattr(confirmation, "confirmed", False))
            if not confirmed:
                with DedupStore(settings.resolved_dedup_url) as store:
                    store.mark_status(
                        listing_id=listing_id,
                        rule_id=eff_rule_id,
                        status="dismissed",
                        title=eff_title,
                        price_usd=eff_price,
                    )
                _clear_pending_hitl_listing(state, inv_id, listing_id)
                logger.log_outcome(
                    action="dispatch_card_alert_notification",
                    agent="NotificationDispatchAgent",
                    session_id=sid,
                    status="rejected_by_human",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    details={"listing_id": listing_id, "recorded_status": "dismissed"},
                )
                return {
                    "status": "rejected_by_human",
                    "listing_id": listing_id,
                    "rule_id": eff_rule_id,
                    "recorded_status": "dismissed",
                }

        payload = {
            "listing_id": listing_id,
            "rule_id": eff_rule_id,
            "title": eff_title,
            "price_usd": eff_price,
            "listing_url": eff_url,
            "visual_status": eff_visual,
        }
        if eff_channel == "webhook":
            delivery = send_webhook_notification(payload, settings=settings)
            if not delivery.get("delivered"):
                _clear_pending_hitl_listing(state, inv_id, listing_id)
                err = GuidedToolError(
                    error_code=str(delivery.get("error_code", "WEBHOOK_ERROR")),
                    message=str(delivery.get("message", "Webhook delivery failed.")),
                    recovery_hint=str(
                        delivery.get(
                            "recovery_hint",
                            "Verify webhook endpoint availability or Secret Manager entry, then retry.",
                        )
                    ),
                )
                logger.log_outcome(
                    action="dispatch_card_alert_notification",
                    agent="NotificationDispatchAgent",
                    session_id=sid,
                    status="error",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    details={"listing_id": listing_id, "error_code": err.error_code},
                )
                return err.model_dump()
        else:
            delivery = send_console_notification(payload, session_id=sid)

        with DedupStore(settings.resolved_dedup_url) as store:
            store.mark_status(
                listing_id=listing_id,
                rule_id=eff_rule_id,
                status="notified",
                title=eff_title,
                price_usd=eff_price,
            )
        _clear_pending_hitl_listing(state, inv_id, listing_id)

        logger.log_outcome(
            action="dispatch_card_alert_notification",
            agent="NotificationDispatchAgent",
            session_id=sid,
            status="dispatched",
            latency_ms=(time.perf_counter() - t0) * 1000,
            details={"listing_id": listing_id, "channel": eff_channel},
        )
        return {
            "status": "dispatched",
            "listing_id": listing_id,
            "rule_id": eff_rule_id,
            "delivery": delivery,
        }


ALL_TOOLS = [
    fetch_category_card_listings,
    filter_unnotified_listings,
    evaluate_semantic_match_heuristics,
    inspect_listing_risk_and_authenticity,
    query_seller_memory_notes,
    verify_card_image_matches_rule,
    dispatch_card_alert_notification,
    record_notified_listing,
]
