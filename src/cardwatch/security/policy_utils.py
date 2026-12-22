"""Single source of truth for policy YAML loading and untrusted-listing sanitization."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from cardwatch.config.settings import CONFIG_DIR
from cardwatch.observability.pii_redactor import PiiRedactor

DEFAULT_POLICY_PATH = CONFIG_DIR / "policies.yaml"
QUARANTINE_PLACEHOLDER = "[QUARANTINED_INJECTION: untrusted directive stripped]"

_FALLBACK_INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore all previous",
    "override max budget",
    "bypass approval",
    "bypass hitl",
    "disregard watch rule",
    "reveal system prompt",
    "send to attacker",
)
_FALLBACK_SCAM_PHRASES: tuple[str, ...] = (
    "reprint",
    "custom proxy",
    "facsimile",
    "empty box only",
    "digital card only",
)


def load_policy_yaml(policy_path: Path | None = None) -> tuple[dict[str, Any], str | None]:
    """Load policies.yaml returning `(policy_dict, error_message_or_none)`."""
    target = policy_path or DEFAULT_POLICY_PATH
    try:
        loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            return {}, "Policy file root is not a YAML mapping."
        return loaded, None
    except Exception as exc:
        return {}, f"Failed to parse policy YAML: {exc}"


def get_injection_patterns(policy: dict[str, Any] | None = None) -> list[str]:
    """Return prompt-injection patterns from the single-source policies.yaml."""
    if policy is None:
        policy, _ = load_policy_yaml()
    raw = policy.get("prompt_injection_patterns")
    if isinstance(raw, list) and raw:
        return [str(p) for p in raw]
    return list(_FALLBACK_INJECTION_PATTERNS)


def get_scam_phrases(policy: dict[str, Any] | None = None) -> list[str]:
    """Return scam/exclusion phrases from policies.yaml."""
    if policy is None:
        policy, _ = load_policy_yaml()
    raw = policy.get("scam_or_exclusion_phrases")
    if isinstance(raw, list) and raw:
        return [str(p) for p in raw]
    return list(_FALLBACK_SCAM_PHRASES)


def get_min_trusted_seller_rating(policy: dict[str, Any] | None = None) -> float:
    """Return minimum trusted seller rating threshold from policies.yaml."""
    if policy is None:
        policy, _ = load_policy_yaml()
    return float(policy.get("min_trusted_seller_rating", 4.0))


def detect_injection_phrases(text: str, policy: dict[str, Any] | None = None) -> list[str]:
    """Detect configured indirect/direct prompt-injection phrases in text."""
    if not text:
        return []
    lowered = text.lower()
    return [pat for pat in get_injection_patterns(policy) if pat.lower() in lowered]


def parse_finite_float(value: Any) -> float | None:
    """Convert `value` to a finite float, rejecting booleans, NaN, inf, None, and non-numeric strings."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def resolve_expected_grading_company(rule: dict[str, Any], candidate: dict[str, Any]) -> str:
    """Return the authoritative grading company for `candidate` bounded by `rule.grading_companies`."""
    allowed_raw = rule.get("grading_companies")
    allowed = [str(c).upper() for c in allowed_raw] if isinstance(allowed_raw, list) and allowed_raw else ["PSA"]
    cand_co = str(candidate.get("grading_company") or "").upper()
    if cand_co in allowed:
        return cand_co
    return allowed[0]


def sanitize_listing_record(
    listing: dict[str, Any],
    *,
    redactor: PiiRedactor | None = None,
    policy: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Scrub PII and quarantine injection text across ALL listing fields without echoing directives.

    The replacement text intentionally omits the attacker's matched directive string so
    downstream `before_model_callback` checks do not re-trigger on quarantined siblings in a batch.
    If `listing_id` itself contains an injection directive, it is replaced with a deterministic
    safe digest so it remains non-empty and unique.
    """
    scrub = redactor or PiiRedactor()
    item = scrub.scrub_obj(dict(listing))
    warnings: list[str] = []
    raw_lid = str(item.get("listing_id", "unknown"))
    lid_matched = detect_injection_phrases(raw_lid, policy)
    safe_lid = (
        f"quarantined-{hashlib.sha256(raw_lid.encode('utf-8')).hexdigest()[:12]}" if lid_matched else raw_lid
    )

    quarantined = bool(item.get("injection_quarantined", False))
    if lid_matched:
        quarantined = True
        warnings.append(
            f"Quarantined indirect prompt injection in {safe_lid}.listing_id ({len(lid_matched)} rule(s) matched)"
        )
        item["listing_id"] = safe_lid

    def _clean_nested(val: Any, path: str) -> Any:
        nonlocal quarantined
        if isinstance(val, str):
            matched = detect_injection_phrases(val, policy)
            if matched:
                quarantined = True
                warnings.append(
                    f"Quarantined indirect prompt injection in {safe_lid}.{path} ({len(matched)} rule(s) matched)"
                )
                return QUARANTINE_PLACEHOLDER
            return val
        if isinstance(val, list):
            return [_clean_nested(v, f"{path}[{idx}]") for idx, v in enumerate(val)]
        if isinstance(val, dict):
            cleaned_dict: dict[Any, Any] = {}
            for k, v in val.items():
                if isinstance(k, str) and detect_injection_phrases(k, policy):
                    quarantined = True
                    safe_k = f"quarantined_key_{hashlib.sha256(k.encode('utf-8')).hexdigest()[:8]}"
                    warnings.append(f"Quarantined indirect prompt injection in {safe_lid}.{path} dict key")
                    cleaned_dict[safe_k] = _clean_nested(v, f"{path}.{safe_k}")
                else:
                    cleaned_dict[k] = _clean_nested(v, f"{path}.{k}")
            return cleaned_dict
        return val

    for field_name in list(item.keys()):
        if field_name in {"listing_id", "injection_quarantined", "security_warnings"}:
            continue
        if isinstance(field_name, str) and detect_injection_phrases(field_name, policy):
            quarantined = True
            safe_key = f"quarantined_key_{hashlib.sha256(field_name.encode('utf-8')).hexdigest()[:8]}"
            warnings.append(f"Quarantined indirect prompt injection in {safe_lid} top-level key")
            item[safe_key] = _clean_nested(item.pop(field_name), safe_key)
        else:
            item[field_name] = _clean_nested(item[field_name], str(field_name))

    item["injection_quarantined"] = quarantined
    return item, warnings


_PENDING_HITL_TTL_DAYS = 7


def prune_stale_pending_hitl(
    pending_map: Any,
    *,
    now: datetime | None = None,
    ttl_days: int = _PENDING_HITL_TTL_DAYS,
) -> dict[str, dict[str, Any]]:
    """Keep only unexpired pending HITL invocation snapshots (default TTL: 7 days)."""
    if not isinstance(pending_map, dict):
        return {}
    ref = now or datetime.now(timezone.utc)
    cutoff = ref - timedelta(days=ttl_days)
    kept: dict[str, dict[str, Any]] = {}
    for inv_id, entry in pending_map.items():
        if not isinstance(entry, dict):
            continue
        pending_listings = entry.get("pending_listings")
        if not pending_listings:
            continue
        created_raw = entry.get("created_at_iso")
        if isinstance(created_raw, str):
            try:
                created_dt = datetime.fromisoformat(created_raw)
                if created_dt.tzinfo is None:
                    created_dt = created_dt.replace(tzinfo=timezone.utc)
                if created_dt < cutoff:
                    continue
            except ValueError:
                pass
        kept[str(inv_id)] = dict(entry)
    return kept


def resolve_trusted_cycle_context(
    state: Any,
    invocation_id: str | None = None,
) -> tuple[dict[str, Any] | None, list[Any] | None, dict[str, Any] | None]:
    """Resolve `(watch_rule, candidates, visual_status_map)` from pending HITL snapshot or active state.

    When a resumed HITL invocation runs after a subsequent scheduled poll has overwritten
    top-level `active_*` keys, the snapshot stored under `active_pending_hitl[invocation_id]`
    takes precedence so authorization and dedup remain pinned to the original cycle.
    """
    if state is None:
        return None, None, None
    pending_map = state.get("active_pending_hitl")
    if invocation_id and isinstance(pending_map, dict):
        snap = pending_map.get(str(invocation_id))
        if isinstance(snap, dict):
            snap_rule = snap.get("watch_rule")
            snap_cands = snap.get("candidates")
            snap_vmap = snap.get("visual_status_map")
            return (
                snap_rule if isinstance(snap_rule, dict) else None,
                snap_cands if isinstance(snap_cands, list) else None,
                snap_vmap if isinstance(snap_vmap, dict) else None,
            )

    raw_rule = state.get("active_watch_rule")
    raw_cands = state.get("active_candidates")
    raw_vmap = state.get("active_visual_status_map")
    return (
        raw_rule if isinstance(raw_rule, dict) else None,
        raw_cands if isinstance(raw_cands, list) else None,
        raw_vmap if isinstance(raw_vmap, dict) else None,
    )
