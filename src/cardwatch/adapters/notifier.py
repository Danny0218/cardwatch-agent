"""Notification delivery adapters (Console audit stream and SSRF-guarded Webhook)."""

from __future__ import annotations

from typing import Any

import httpx

from cardwatch.adapters.vision_verifier import ImageSecurityError, validate_public_https_url
from cardwatch.config.settings import CardWatchSettings, SecretProvider
from cardwatch.observability.json_logger import get_audit_logger


def send_console_notification(payload: dict[str, Any], *, session_id: str = "default") -> dict[str, Any]:
    """Emit a structured notification event to the JSON audit stream without using stdout prints."""
    logger = get_audit_logger()
    logger.log_outcome(
        action="console_notification_emit",
        agent="NotificationDispatchAgent",
        session_id=session_id,
        status="dispatched",
        latency_ms=0.1,
        details=payload,
    )
    return {"channel": "console", "delivered": True}


def send_webhook_notification(
    payload: dict[str, Any],
    *,
    settings: CardWatchSettings | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Deliver alert JSON to an SSRF-validated, secret-managed HTTPS webhook endpoint."""
    cfg = settings or CardWatchSettings()
    provider = SecretProvider(cfg)
    secret_key = cfg.webhook_secret_name or "CARDWATCH_WEBHOOK_URL"
    try:
        webhook_url = provider.get_secret(secret_key)
    except Exception as exc:
        return {
            "channel": "webhook",
            "delivered": False,
            "error_code": "SECRET_LOOKUP_FAILED",
            "message": f"Failed to retrieve webhook secret '{secret_key}': {exc}",
            "recovery_hint": (
                "Verify Secret Manager permissions and GOOGLE_CLOUD_PROJECT, or update the WatchRule channel."
            ),
        }
    if not webhook_url:
        return {
            "channel": "webhook",
            "delivered": False,
            "error_code": "MISSING_WEBHOOK_URL",
            "recovery_hint": (
                "Configure CARDWATCH_WEBHOOK_URL in local .env or Secret Manager, or update the WatchRule channel."
            ),
        }
    try:
        safe_url = validate_public_https_url(webhook_url)
    except ImageSecurityError as exc:
        return {
            "channel": "webhook",
            "delivered": False,
            "error_code": "UNSAFE_WEBHOOK_URL",
            "message": str(exc),
            "recovery_hint": "Use a public HTTPS webhook endpoint (no private/loopback IPs).",
        }
    try:
        with httpx.Client(timeout=10.0, follow_redirects=False, transport=transport) as client:
            resp = client.post(safe_url, json=payload)
            if resp.is_redirect:
                return {
                    "channel": "webhook",
                    "delivered": False,
                    "error_code": "UNSAFE_WEBHOOK_URL",
                    "message": f"Webhook endpoint returned disallowed redirect ({resp.status_code}).",
                    "recovery_hint": "Configure the final HTTPS webhook URL directly without redirects.",
                }
            resp.raise_for_status()
        return {"channel": "webhook", "delivered": True, "http_status": resp.status_code}
    except httpx.HTTPError as exc:
        return {
            "channel": "webhook",
            "delivered": False,
            "error_code": "WEBHOOK_HTTP_ERROR",
            "message": f"Webhook delivery failed: {exc}",
            "recovery_hint": "Verify webhook endpoint availability and retry later.",
        }
