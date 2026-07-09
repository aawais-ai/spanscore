"""Task-mode trace recording.

When spanscore runs your task function directly, it needs the spans your code
produces. :class:`TraceRecorder` is a minimal, dependency-free tracer with
OTel-shaped output: context-manager spans, ``contextvars``-based parenting,
and attribute names straight from the GenAI semantic conventions.

    recorder = TraceRecorder()
    with recorder.trace() as t:
        with t.retrieval_span(query=q, documents=docs):
            ...
        with t.llm_span(model="gpt-4o-mini") as span:
            ...
            span.set(COMPLETION, answer)

If your system is already instrumented with real OpenTelemetry, skip this and
feed the exported OTLP-JSON to trace mode instead — the trace is the interface.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from types import TracebackType
from typing import Any, Self

from spanscore.trace.model import (
    COMPLETION,
    INPUT_TOKENS,
    OPERATION_NAME,
    OUTPUT_TOKENS,
    PROMPT,
    REQUEST_MODEL,
    RETRIEVAL_DOCUMENTS,
    RETRIEVAL_QUERY,
    TOOL_ARGS,
    TOOL_NAME,
    TOOL_RESULT,
    AttrValue,
    Span,
    SpanStatus,
    Trace,
)

_current_span_id: ContextVar[str | None] = ContextVar("spanscore_current_span", default=None)


def _new_id(nbytes: int) -> str:
    return uuid.uuid4().hex[: nbytes * 2]


class ActiveSpan:
    """A span being recorded; finalized on context-manager exit."""

    def __init__(self, builder: TraceBuilder, name: str, attributes: dict[str, AttrValue]):
        self._builder = builder
        self.span_id = _new_id(8)
        self.name = name
        self.attributes = attributes
        self.status = SpanStatus.OK
        self.status_message: str | None = None
        self._parent_id: str | None = None
        self._token: Any = None
        self._start_ns = 0

    def set(self, key: str, value: AttrValue) -> None:
        self.attributes[key] = value

    def __enter__(self) -> Self:
        self._parent_id = _current_span_id.get()
        self._token = _current_span_id.set(self.span_id)
        self._start_ns = time.time_ns()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _current_span_id.reset(self._token)
        if exc is not None:
            self.status = SpanStatus.ERROR
            self.status_message = f"{exc_type.__name__ if exc_type else 'Error'}: {exc}"
        self._builder._add(
            Span(
                trace_id=self._builder.trace_id,
                span_id=self.span_id,
                parent_span_id=self._parent_id,
                name=self.name,
                start_time_unix_nano=self._start_ns,
                end_time_unix_nano=time.time_ns(),
                status=self.status,
                status_message=self.status_message,
                attributes=self.attributes,
            )
        )


class TraceBuilder:
    """Builds one trace; hands out spans."""

    def __init__(self) -> None:
        self.trace_id = _new_id(16)
        self._spans: list[Span] = []

    def _add(self, span: Span) -> None:
        self._spans.append(span)

    def span(self, name: str, **attributes: AttrValue) -> ActiveSpan:
        return ActiveSpan(self, name, dict(attributes))

    def llm_span(self, model: str, prompt: str | None = None) -> ActiveSpan:
        attrs: dict[str, AttrValue] = {OPERATION_NAME: "chat", REQUEST_MODEL: model}
        if prompt is not None:
            attrs[PROMPT] = prompt
        return ActiveSpan(self, f"chat {model}", attrs)

    def tool_span(self, name: str, arguments: dict[str, Any] | None = None) -> ActiveSpan:
        attrs: dict[str, AttrValue] = {OPERATION_NAME: "execute_tool", TOOL_NAME: name}
        if arguments is not None:
            attrs[TOOL_ARGS] = json.dumps(arguments)
        return ActiveSpan(self, f"execute_tool {name}", attrs)

    def retrieval_span(
        self, query: str, documents: list[dict[str, Any]] | None = None
    ) -> ActiveSpan:
        attrs: dict[str, AttrValue] = {OPERATION_NAME: "retrieval", RETRIEVAL_QUERY: query}
        if documents is not None:
            attrs[RETRIEVAL_DOCUMENTS] = json.dumps(documents)
        return ActiveSpan(self, "retrieval", attrs)

    def build(self) -> Trace:
        return Trace(trace_id=self.trace_id, spans=list(self._spans))


class TraceRecorder:
    """Records one trace per task invocation."""

    @contextmanager
    def trace(self) -> Iterator[TraceBuilder]:
        yield TraceBuilder()


def set_llm_io(
    span: ActiveSpan,
    *,
    completion: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> None:
    """Convenience setter for the usual LLM span outputs."""
    if completion is not None:
        span.set(COMPLETION, completion)
    if input_tokens is not None:
        span.set(INPUT_TOKENS, input_tokens)
    if output_tokens is not None:
        span.set(OUTPUT_TOKENS, output_tokens)


def set_tool_result(span: ActiveSpan, result: str) -> None:
    span.set(TOOL_RESULT, result)
