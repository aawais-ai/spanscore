"""Load traces from exported files.

Two formats are accepted:

* **OTLP-JSON** — the standard OpenTelemetry file export
  (``resourceSpans → scopeSpans → spans``, attributes as typed
  ``{"key": …, "value": {"stringValue": …}}`` pairs). This is what OTel
  collectors, Logfire, and most framework exporters write.
* **Flat JSON** — a plain list of span objects matching
  :class:`~spanscore.trace.model.Span`, convenient for hand-written fixtures.

A file may contain spans from many traces; ingestion groups them by trace id.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from spanscore.trace.model import AttrValue, Span, SpanStatus, Trace

_STATUS_CODES = {0: SpanStatus.UNSET, 1: SpanStatus.OK, 2: SpanStatus.ERROR}


class TraceIngestError(ValueError):
    """Raised when a trace file cannot be parsed."""


def load_traces(*paths: str | Path) -> list[Trace]:
    """Load and group traces from one or more JSON files."""
    spans: list[Span] = []
    for path in paths:
        spans.extend(_load_spans(Path(path)))
    return group_spans(spans)


def group_spans(spans: list[Span]) -> list[Trace]:
    """Group spans into traces by trace id, preserving first-seen order."""
    by_trace: dict[str, list[Span]] = defaultdict(list)
    for span in spans:
        by_trace[span.trace_id].append(span)
    return [Trace(trace_id=tid, spans=group) for tid, group in by_trace.items()]


def _load_spans(path: Path) -> list[Span]:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise TraceIngestError(f"{path}: not readable as JSON: {exc}") from exc

    if isinstance(payload, dict) and "resourceSpans" in payload:
        return _parse_otlp(payload)
    if isinstance(payload, list):
        return [Span.model_validate(item) for item in payload]
    raise TraceIngestError(
        f"{path}: expected OTLP-JSON (object with 'resourceSpans') or a flat list of spans"
    )


def _parse_otlp(payload: dict[str, Any]) -> list[Span]:
    spans: list[Span] = []
    for resource_spans in payload.get("resourceSpans", []):
        for scope_spans in resource_spans.get("scopeSpans", []):
            spans.extend(_parse_otlp_span(raw) for raw in scope_spans.get("spans", []))
    return spans


def _parse_otlp_span(raw: dict[str, Any]) -> Span:
    status = raw.get("status", {})
    code = status.get("code", 0)
    if isinstance(code, str):  # some exporters write "STATUS_CODE_OK"
        code = {"STATUS_CODE_UNSET": 0, "STATUS_CODE_OK": 1, "STATUS_CODE_ERROR": 2}.get(code, 0)
    return Span(
        trace_id=raw["traceId"],
        span_id=raw["spanId"],
        parent_span_id=raw.get("parentSpanId") or None,
        name=raw.get("name", ""),
        start_time_unix_nano=int(raw.get("startTimeUnixNano", 0)),
        end_time_unix_nano=int(raw.get("endTimeUnixNano", 0)),
        status=_STATUS_CODES.get(code, SpanStatus.UNSET),
        status_message=status.get("message"),
        attributes=_parse_otlp_attributes(raw.get("attributes", [])),
    )


def _parse_otlp_attributes(raw: list[dict[str, Any]]) -> dict[str, AttrValue]:
    return {
        item["key"]: value
        for item in raw
        if (value := _parse_otlp_value(item.get("value", {}))) is not None
    }


def _parse_otlp_value(value: dict[str, Any]) -> AttrValue | None:
    if "stringValue" in value:
        return str(value["stringValue"])
    if "intValue" in value:
        return int(value["intValue"])
    if "doubleValue" in value:
        return float(value["doubleValue"])
    if "boolValue" in value:
        return bool(value["boolValue"])
    if "arrayValue" in value:
        items = [_parse_otlp_value(v) for v in value["arrayValue"].get("values", [])]
        return [i for i in items if isinstance(i, str | int | float)]  # type: ignore[return-value]
    return None
