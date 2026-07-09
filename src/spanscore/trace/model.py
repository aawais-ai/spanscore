"""Typed span and trace model.

spanscore evaluates systems through their traces. This module defines the
in-memory representation: a :class:`Span` (one operation — an LLM call, a tool
execution, a retrieval, …) and a :class:`Trace` (one evaluated run, i.e. all
spans sharing a trace id).

Attribute names follow the OpenTelemetry GenAI semantic conventions
(``gen_ai.*``) where they exist. Retrieval has no finalized GenAI convention
yet, so spanscore reads ``retrieval.query`` and ``retrieval.documents`` —
documented in the README's attribute contract and aligned with OpenInference
naming.
"""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

AttrValue = str | int | float | bool | list[str] | list[int] | list[float]

# Well-known attribute keys (OTel GenAI semantic conventions).
OPERATION_NAME = "gen_ai.operation.name"
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
TOOL_NAME = "gen_ai.tool.name"
TOOL_CALL_ID = "gen_ai.tool.call.id"
TOOL_ARGS = "gen_ai.tool.call.arguments"
TOOL_RESULT = "gen_ai.tool.call.result"
PROMPT = "gen_ai.prompt"
COMPLETION = "gen_ai.completion"
# spanscore's retrieval contract (no finalized OTel GenAI convention yet).
RETRIEVAL_QUERY = "retrieval.query"
RETRIEVAL_DOCUMENTS = "retrieval.documents"


class SpanStatus(StrEnum):
    """OTel span status code."""

    UNSET = "UNSET"
    OK = "OK"
    ERROR = "ERROR"


class RetrievedDocument(BaseModel):
    """One document returned by a retrieval span."""

    id: str
    score: float | None = None
    content: str | None = None


class Span(BaseModel):
    """One operation in a trace."""

    model_config = ConfigDict(frozen=True)

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    start_time_unix_nano: int = 0
    end_time_unix_nano: int = 0
    status: SpanStatus = SpanStatus.UNSET
    status_message: str | None = None
    attributes: dict[str, AttrValue] = Field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return (self.end_time_unix_nano - self.start_time_unix_nano) / 1e6

    @property
    def operation(self) -> str | None:
        op = self.attributes.get(OPERATION_NAME)
        return str(op) if op is not None else None

    @property
    def is_llm(self) -> bool:
        return self.operation in {"chat", "text_completion", "generate_content"}

    @property
    def is_tool(self) -> bool:
        return self.operation == "execute_tool"

    @property
    def is_retrieval(self) -> bool:
        return self.operation == "retrieval" or RETRIEVAL_DOCUMENTS in self.attributes

    @property
    def tool_name(self) -> str | None:
        name = self.attributes.get(TOOL_NAME)
        return str(name) if name is not None else None

    @property
    def tool_arguments(self) -> dict[str, Any] | None:
        """Parsed tool-call arguments, or ``None`` if absent or malformed."""
        raw = self.attributes.get(TOOL_ARGS)
        if raw is None:
            return None
        try:
            parsed = json.loads(str(raw))
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    @property
    def input_tokens(self) -> int:
        return _as_int(self.attributes.get(INPUT_TOKENS))

    @property
    def output_tokens(self) -> int:
        return _as_int(self.attributes.get(OUTPUT_TOKENS))

    @property
    def retrieved_documents(self) -> list[RetrievedDocument]:
        """Documents from a retrieval span (``retrieval.documents`` JSON)."""
        raw = self.attributes.get(RETRIEVAL_DOCUMENTS)
        if raw is None:
            return []
        try:
            items = json.loads(str(raw))
        except json.JSONDecodeError:
            return []
        if not isinstance(items, list):
            return []
        return [RetrievedDocument.model_validate(item) for item in items]


def _as_int(value: AttrValue | None) -> int:
    """Coerce a numeric attribute value to int; anything else is 0."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return 0
    try:
        return int(float(value))
    except ValueError:
        return 0


class Trace(BaseModel):
    """All spans of one evaluated run, ordered by start time."""

    trace_id: str
    spans: list[Span] = Field(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        self.spans.sort(key=lambda s: s.start_time_unix_nano)

    @property
    def root(self) -> Span | None:
        return next((s for s in self.spans if s.parent_span_id is None), None)

    @property
    def llm_spans(self) -> list[Span]:
        return [s for s in self.spans if s.is_llm]

    @property
    def tool_spans(self) -> list[Span]:
        return [s for s in self.spans if s.is_tool]

    @property
    def retrieval_spans(self) -> list[Span]:
        return [s for s in self.spans if s.is_retrieval]

    @property
    def tool_sequence(self) -> list[str]:
        """Tool names in call order — the agent's trajectory."""
        return [s.tool_name for s in self.tool_spans if s.tool_name is not None]

    @property
    def input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.spans)

    @property
    def output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.spans)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def duration_ms(self) -> float:
        if not self.spans:
            return 0.0
        start = min(s.start_time_unix_nano for s in self.spans)
        end = max(s.end_time_unix_nano for s in self.spans)
        return (end - start) / 1e6

    @property
    def final_output(self) -> str | None:
        """Completion of the last LLM span, if any."""
        for span in reversed(self.llm_spans):
            completion = span.attributes.get(COMPLETION)
            if completion is not None:
                return str(completion)
        return None

    def first_retrieval(self) -> Span | None:
        spans = self.retrieval_spans
        return spans[0] if spans else None
