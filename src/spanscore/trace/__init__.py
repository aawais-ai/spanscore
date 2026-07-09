"""Trace model, ingestion, and task-mode recording."""

from spanscore.trace.ingest import group_spans, load_traces
from spanscore.trace.model import RetrievedDocument, Span, SpanStatus, Trace
from spanscore.trace.record import TraceBuilder, TraceRecorder

__all__ = [
    "RetrievedDocument",
    "Span",
    "SpanStatus",
    "Trace",
    "TraceBuilder",
    "TraceRecorder",
    "group_spans",
    "load_traces",
]
