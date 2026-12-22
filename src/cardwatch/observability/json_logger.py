"""Structured JSON audit logger recording paired Intent vs. Outcome events."""

from __future__ import annotations

import json
import logging
import math
import sys
from datetime import datetime, timezone
from typing import Any, TextIO

from opentelemetry import trace

from cardwatch.observability.pii_redactor import PiiRedactor


def _make_rfc8259_safe(value: Any) -> Any:
    """Convert non-finite floats (NaN/Infinity) to strings so output is strictly valid RFC 8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {k: _make_rfc8259_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_make_rfc8259_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_make_rfc8259_safe(v) for v in value]
    return value


class _JsonFormatter(logging.Formatter):
    """Formats structured log records as strict single-line RFC 8259 JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload = getattr(record, "structured_payload", None)
        if isinstance(payload, dict):
            return json.dumps(_make_rfc8259_safe(payload), default=str, ensure_ascii=False, allow_nan=False)
        return json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "severity": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            },
            ensure_ascii=False,
            allow_nan=False,
        )


class JsonAuditLogger:
    """Machine-parseable JSON audit logger with mandatory PII redaction and Intent/Outcome pairs."""

    def __init__(
        self,
        name: str = "cardwatch.audit",
        stream: TextIO | None = None,
        redactor: PiiRedactor | None = None,
    ) -> None:
        self._redactor = redactor or PiiRedactor()
        self._logger = logging.getLogger(name)
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._logger.handlers.clear()

        handler = logging.StreamHandler(stream or sys.stderr)
        handler.setFormatter(_JsonFormatter())
        self._logger.addHandler(handler)

    def _emit(
        self,
        *,
        severity: str,
        phase: str,
        action: str,
        agent: str,
        session_id: str,
        status: str | None = None,
        latency_ms: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span else None
        trace_id = format(span_ctx.trace_id, "032x") if span_ctx and span_ctx.is_valid else None

        record_dict: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": severity,
            "phase": phase,
            "action": action,
            "agent": agent,
            "session_id": session_id,
            "trace_id": trace_id,
            "details": self._redactor.scrub_obj(details or {}),
        }
        if status is not None:
            record_dict["status"] = status
        if latency_ms is not None:
            record_dict["latency_ms"] = round(latency_ms, 2)

        level = getattr(logging, severity.upper(), logging.INFO)
        self._logger.log(level, action, extra={"structured_payload": record_dict})
        return record_dict

    def log_intent(
        self,
        *,
        action: str,
        agent: str,
        session_id: str = "default",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record an agent's intended action BEFORE tool or workflow execution."""
        return self._emit(
            severity="INFO",
            phase="intent",
            action=action,
            agent=agent,
            session_id=session_id,
            details=details,
        )

    def log_outcome(
        self,
        *,
        action: str,
        agent: str,
        status: str,
        latency_ms: float,
        session_id: str = "default",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record the actual execution outcome AFTER tool or workflow completion."""
        severity = "ERROR" if status in {"error", "blocked"} else "INFO"
        return self._emit(
            severity=severity,
            phase="outcome",
            action=action,
            agent=agent,
            session_id=session_id,
            status=status,
            latency_ms=latency_ms,
            details=details,
        )


_DEFAULT_LOGGER = JsonAuditLogger()


def get_audit_logger() -> JsonAuditLogger:
    """Return the process-wide structured JSON audit logger."""
    return _DEFAULT_LOGGER
