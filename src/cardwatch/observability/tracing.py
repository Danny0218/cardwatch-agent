"""OpenTelemetry distributed tracing with global RedactingSpanProcessor and GenAI semconv."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor

from cardwatch.observability.pii_redactor import PiiRedactor


class RedactingSpanProcessor(SpanProcessor):
    """Scrubs PII from every span (including ADK auto-instrumented GenAI spans).

    Prepended ahead of all exporting SpanProcessors on the active `TracerProvider` so even
    previously registered, immediate-read exporters never receive raw PII.
    """

    def __init__(self, redactor: PiiRedactor | None = None) -> None:
        self._redactor = redactor or PiiRedactor()

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        self._scrub_span_attributes(span)

    def _on_ending(self, span: Span) -> None:
        self._scrub_span_attributes(span)

    def on_end(self, span: ReadableSpan) -> None:
        self._scrub_span_attributes(span)

    def _scrub_attrs_container(self, attrs: Any) -> None:
        if attrs is None:
            return
        internal_dict = getattr(attrs, "_dict", None)
        target = internal_dict if isinstance(internal_dict, dict) else (attrs if isinstance(attrs, dict) else None)
        if target is None:
            return
        rebuilt: dict[Any, Any] = {}
        changed = False
        for key, value in list(target.items()):
            new_key = self._redactor.scrub_text(key) if isinstance(key, str) else key
            if isinstance(value, str):
                new_val: Any = self._redactor.scrub_text(value)
            elif isinstance(value, (list, tuple)):
                new_val = type(value)(self._redactor.scrub_text(v) if isinstance(v, str) else v for v in value)
            else:
                new_val = value
            if new_key != key or new_val != value:
                changed = True
            rebuilt[new_key] = new_val
        if changed:
            target.clear()
            target.update(rebuilt)

    def _scrub_span_attributes(self, span: Any) -> None:
        self._scrub_attrs_container(getattr(span, "_attributes", None))

        raw_name = getattr(span, "_name", None)
        if isinstance(raw_name, str):
            clean_name = self._redactor.scrub_text(raw_name)
            if clean_name != raw_name:
                try:
                    object.__setattr__(span, "_name", clean_name)
                except Exception:
                    pass

        status = getattr(span, "_status", None)
        if status is not None:
            raw_desc = getattr(status, "_description", None)
            if isinstance(raw_desc, str):
                clean_desc = self._redactor.scrub_text(raw_desc)
                if clean_desc != raw_desc:
                    try:
                        object.__setattr__(status, "_description", clean_desc)
                    except Exception:
                        pass

        events = getattr(span, "_events", None) or ()
        for event in events:
            ev_name = getattr(event, "_name", None)
            if isinstance(ev_name, str):
                clean_ev_name = self._redactor.scrub_text(ev_name)
                if clean_ev_name != ev_name:
                    try:
                        object.__setattr__(event, "_name", clean_ev_name)
                    except Exception:
                        pass
            self._scrub_attrs_container(getattr(event, "_attributes", None))

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def prepend_redacting_processor(provider: TracerProvider, redactor: PiiRedactor) -> None:
    """Ensure a fresh `RedactingSpanProcessor(redactor)` sits at index 0 of `provider`."""
    multi = getattr(provider, "_active_span_processor", None)
    lock = getattr(multi, "_lock", None)
    if multi is not None and lock is not None and hasattr(multi, "_span_processors"):
        with lock:
            current = tuple(multi._span_processors)
            others = tuple(p for p in current if not isinstance(p, RedactingSpanProcessor))
            multi._span_processors = (RedactingSpanProcessor(redactor),) + others
        return
    provider.add_span_processor(RedactingSpanProcessor(redactor))


def _build_exporter_processor(exporter_mode: str, otlp_endpoint: str = "") -> SpanProcessor | None:
    if exporter_mode == "none":
        return None
    if exporter_mode == "console":
        return SimpleSpanProcessor(ConsoleSpanExporter())
    if exporter_mode == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore[import-not-found]
            OTLPSpanExporter,
        )

        kwargs: dict[str, Any] = {}
        if otlp_endpoint:
            kwargs["endpoint"] = otlp_endpoint
        return BatchSpanProcessor(OTLPSpanExporter(**kwargs))
    if exporter_mode == "gcp_cloud_trace":
        from opentelemetry.exporter.cloud_trace import (  # type: ignore[import-not-found]
            CloudTraceSpanExporter,
        )

        return BatchSpanProcessor(CloudTraceSpanExporter())
    raise ValueError(f"Unsupported trace exporter mode: '{exporter_mode}'")


def _attach_exporter_if_needed(provider: TracerProvider, exporter_mode: str, otlp_endpoint: str) -> None:
    if exporter_mode == "none":
        return
    attached: set[tuple[str, str]] = getattr(provider, "_cardwatch_exporter_keys", None) or set()
    key = (exporter_mode, otlp_endpoint)
    if key in attached:
        return
    exporter_proc = _build_exporter_processor(exporter_mode, otlp_endpoint=otlp_endpoint)
    if exporter_proc is not None:
        provider.add_span_processor(exporter_proc)
        attached.add(key)
        provider._cardwatch_exporter_keys = attached  # type: ignore[attr-defined]


class TracingManager:
    """Configures OpenTelemetry with GenAI semantic conventions and global PII redaction."""

    def __init__(
        self,
        *,
        service_name: str = "cardwatch-agent",
        exporter_mode: str = "none",
        otlp_endpoint: str = "",
        tracer_provider: TracerProvider | None = None,
        redactor: PiiRedactor | None = None,
        register_global: bool = False,
    ) -> None:
        os.environ.setdefault("OTEL_SEMCONV_STABILITY_OPT_IN", "gen_ai_latest_experimental")
        self._redactor = redactor or PiiRedactor()
        self.exporter_mode = exporter_mode

        if register_global:
            existing = trace.get_tracer_provider()
            if isinstance(existing, TracerProvider):
                # Check existing global provider BEFORE allocating a throwaway TracerProvider so
                # we never leak BatchSpanProcessor worker threads on repeated configure_tracing calls.
                prepend_redacting_processor(existing, self._redactor)
                if tracer_provider is None:
                    _attach_exporter_if_needed(existing, exporter_mode, otlp_endpoint)
                self._provider = existing
                self._tracer = self._provider.get_tracer(service_name)
                return

        if tracer_provider is not None:
            self._provider = tracer_provider
        else:
            resource = Resource.create({"service.name": service_name})
            self._provider = TracerProvider(resource=resource)
            prepend_redacting_processor(self._provider, self._redactor)
            _attach_exporter_if_needed(self._provider, exporter_mode, otlp_endpoint)

        if register_global:
            trace.set_tracer_provider(self._provider)

        self._tracer = self._provider.get_tracer(service_name)

    @property
    def provider(self) -> TracerProvider:
        return self._provider

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[trace.Span]:
        """Start a child OpenTelemetry span with PII-scrubbed attributes."""
        scrubbed_attrs = self._redactor.scrub_obj(attributes or {})
        with self._tracer.start_as_current_span(name) as span:
            for key, value in scrubbed_attrs.items():
                if value is not None:
                    span.set_attribute(key, value)
            yield span


_DEFAULT_TRACING = TracingManager(exporter_mode="none", register_global=False)


def configure_tracing(
    *,
    exporter_mode: str = "none",
    otlp_endpoint: str = "",
    redactor: PiiRedactor | None = None,
    register_global: bool = True,
) -> TracingManager:
    """Configure and bind the process-wide TracingManager and global OTel TracerProvider."""
    global _DEFAULT_TRACING
    _DEFAULT_TRACING = TracingManager(
        exporter_mode=exporter_mode,
        otlp_endpoint=otlp_endpoint,
        redactor=redactor,
        register_global=register_global,
    )
    return _DEFAULT_TRACING


def get_tracing_manager() -> TracingManager:
    """Return the active process-wide OpenTelemetry TracingManager."""
    return _DEFAULT_TRACING
