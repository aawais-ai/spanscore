"""Shared fixtures: compact builders for spans and traces."""

from __future__ import annotations

import json
from itertools import count
from typing import Any

import pytest

from spanscore.trace.model import (
    COMPLETION,
    OPERATION_NAME,
    REQUEST_MODEL,
    RETRIEVAL_DOCUMENTS,
    RETRIEVAL_QUERY,
    TOOL_ARGS,
    TOOL_NAME,
    Span,
    SpanStatus,
    Trace,
)

_ids = count(1)


def make_span(
    name: str = "span",
    *,
    trace_id: str = "trace-1",
    parent: str | None = None,
    start: int = 0,
    end: int = 1_000_000,  # 1 ms
    status: SpanStatus = SpanStatus.OK,
    **attributes: Any,
) -> Span:
    return Span(
        trace_id=trace_id,
        span_id=f"span-{next(_ids)}",
        parent_span_id=parent,
        name=name,
        start_time_unix_nano=start,
        end_time_unix_nano=end,
        status=status,
        attributes=attributes,
    )


def llm_span(completion: str | None = None, *, model: str = "gpt-4o-mini", **kw: Any) -> Span:
    attrs: dict[str, Any] = {OPERATION_NAME: "chat", REQUEST_MODEL: model}
    if completion is not None:
        attrs[COMPLETION] = completion
    return make_span(f"chat {model}", **attrs, **kw)


def tool_span(tool: str, arguments: dict[str, Any] | None = None, **kw: Any) -> Span:
    attrs: dict[str, Any] = {OPERATION_NAME: "execute_tool", TOOL_NAME: tool}
    if arguments is not None:
        attrs[TOOL_ARGS] = json.dumps(arguments)
    return make_span(f"execute_tool {tool}", **attrs, **kw)


def retrieval_span(docs: list[dict[str, Any]], *, query: str = "q", **kw: Any) -> Span:
    return make_span(
        "retrieval",
        **{
            OPERATION_NAME: "retrieval",
            RETRIEVAL_QUERY: query,
            RETRIEVAL_DOCUMENTS: json.dumps(docs),
        },
        **kw,
    )


def make_trace(*spans: Span, trace_id: str = "trace-1") -> Trace:
    return Trace(trace_id=trace_id, spans=list(spans))


@pytest.fixture
def ranked_docs() -> list[dict[str, Any]]:
    return [
        {"id": "doc-b", "content": "irrelevant text"},
        {"id": "doc-a", "content": "the answer is 42"},
        {"id": "doc-c", "content": "more context here"},
        {"id": "doc-d", "content": "padding"},
    ]
