"""OpenTelemetry observability instrumentation for multi-agent spans and tools.

Instruments agent turns, tool invocations, and A2A transitions with standardized
semantic attributes:
- tool.name
- tool.duration_ms
- agent.reasoning_step
- a2a.status

Uses a clean structured JSON console exporter by default (opt-in stdout printing via
OTEL_CONSOLE_EXPORT=true so test logs remain uncluttered) and optionally attaches
Google Cloud Trace when ENABLE_CLOUD_TRACE=true.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Iterator

from agent.guardrails import redact_pii

logger = logging.getLogger("aero_fracas.observability")

try:
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        SimpleSpanProcessor,
        SpanExporter,
        SpanExportResult,
    )

    OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback when opentelemetry is absent
    OTEL_AVAILABLE = False
    trace = None  # type: ignore[assignment]


_RECENT_SPANS: deque[dict[str, Any]] = deque(maxlen=200)
_TRACER_INITIALIZED = False


if OTEL_AVAILABLE:

    class StructuredJSONSpanExporter(SpanExporter):
        """Lightweight OpenTelemetry exporter recording structured JSON spans."""

        def __init__(self, emit_to_stdout: bool = False) -> None:
            self.emit_to_stdout = emit_to_stdout

        def export(self, spans: tuple[ReadableSpan, ...] | list[ReadableSpan]) -> SpanExportResult:
            for span in spans:
                duration_ms = round((span.end_time - span.start_time) / 1_000_000.0, 2)
                attrs = dict(span.attributes or {})
                record = {
                    "span_name": span.name,
                    "trace_id": format(span.context.trace_id, "032x"),
                    "span_id": format(span.context.span_id, "016x"),
                    "duration_ms": duration_ms,
                    "attributes": attrs,
                }
                _RECENT_SPANS.append(record)
                if self.emit_to_stdout:
                    logger.info("otel_span=%s", json.dumps(record))
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            return None


def configure_tracing(service_name: str = "aero-fracas-agent") -> Any:
    """Initialize the OpenTelemetry TracerProvider once per process."""
    global _TRACER_INITIALIZED
    if not OTEL_AVAILABLE:
        return None

    if not _TRACER_INITIALIZED:
        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)
        emit_stdout = os.getenv("OTEL_CONSOLE_EXPORT", "false").lower() == "true"
        provider.add_span_processor(
            SimpleSpanProcessor(StructuredJSONSpanExporter(emit_to_stdout=emit_stdout))
        )

        if os.getenv("ENABLE_CLOUD_TRACE", "false").lower() == "true":
            try:
                from opentelemetry.exporter.cloud_trace import (  # type: ignore[import-not-found]
                    CloudTraceSpanExporter,
                )

                provider.add_span_processor(BatchSpanProcessor(CloudTraceSpanExporter()))
                logger.info("Google Cloud Trace exporter enabled.")
            except Exception as exc:  # pragma: no cover
                logger.warning("Cloud Trace requested but unavailable: %s", exc)

        trace.set_tracer_provider(provider)
        _TRACER_INITIALIZED = True

    return trace.get_tracer(service_name)


def _sanitize_attribute(value: Any) -> Any:
    if isinstance(value, str):
        sanitized, _ = redact_pii(value)
        return sanitized
    if isinstance(value, (int, float, bool)):
        return value
    return str(value)


@contextmanager
def trace_span(
    span_name: str,
    *,
    tool_name: str | None = None,
    reasoning_step: str | None = None,
    a2a_status: str | None = None,
    extra_attributes: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Context manager creating an instrumented OpenTelemetry span.

    Yields a mutable dict allowing callers to attach final attributes (such as
    `a2a.status`) before the span closes and `tool.duration_ms` is recorded.
    """
    tracer = configure_tracing()
    start = time.perf_counter()
    dynamic_attrs: dict[str, Any] = {}

    if tracer is None:
        try:
            yield dynamic_attrs
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            record = {
                "span_name": span_name,
                "duration_ms": elapsed_ms,
                "attributes": {
                    **({"tool.name": tool_name} if tool_name else {}),
                    **({"agent.reasoning_step": reasoning_step} if reasoning_step else {}),
                    **({"a2a.status": a2a_status} if a2a_status else {}),
                    "tool.duration_ms": elapsed_ms,
                    **{k: _sanitize_attribute(v) for k, v in dynamic_attrs.items()},
                },
            }
            _RECENT_SPANS.append(record)
        return

    with tracer.start_as_current_span(span_name) as span:
        if tool_name:
            span.set_attribute("tool.name", tool_name)
        if reasoning_step:
            span.set_attribute("agent.reasoning_step", _sanitize_attribute(reasoning_step))
        if a2a_status:
            span.set_attribute("a2a.status", a2a_status)
        if extra_attributes:
            for k, v in extra_attributes.items():
                span.set_attribute(k, _sanitize_attribute(v))

        try:
            yield dynamic_attrs
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            span.set_attribute("tool.duration_ms", elapsed_ms)
            for k, v in dynamic_attrs.items():
                span.set_attribute(k, _sanitize_attribute(v))


def get_recent_spans(limit: int = 25) -> list[dict[str, Any]]:
    """Return the most recent exported OpenTelemetry span records."""
    return list(_RECENT_SPANS)[-limit:]
