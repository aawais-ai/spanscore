"""Trace model, OTLP-JSON ingestion, budgets, and the task-mode recorder."""

import json

import pytest

from spanscore.cases import Budgets, Case
from spanscore.evaluators.budgets import BudgetCompliance
from spanscore.trace.ingest import TraceIngestError, load_traces
from spanscore.trace.model import COMPLETION, INPUT_TOKENS, OUTPUT_TOKENS, SpanStatus
from spanscore.trace.record import TraceRecorder
from tests.conftest import llm_span, make_span, make_trace, tool_span


def test_trace_orders_spans_and_aggregates():
    trace = make_trace(
        llm_span("late", start=5_000_000, end=6_000_000, **{INPUT_TOKENS: 100, OUTPUT_TOKENS: 50}),
        llm_span("early", start=0, end=1_000_000, **{INPUT_TOKENS: 10, OUTPUT_TOKENS: 5}),
    )
    assert [s.attributes[COMPLETION] for s in trace.llm_spans] == ["early", "late"]
    assert trace.input_tokens == 110
    assert trace.output_tokens == 55
    assert trace.total_tokens == 165
    assert trace.duration_ms == 6.0
    assert trace.final_output == "late"


def test_tool_sequence_order():
    trace = make_trace(
        tool_span("b", start=2, end=3),
        tool_span("a", start=0, end=1),
        tool_span("c", start=4, end=5),
    )
    assert trace.tool_sequence == ["a", "b", "c"]


def test_malformed_tool_args_are_none():
    span = make_span(
        "t", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.call.arguments": "{not json"}
    )
    assert span.tool_arguments is None


def test_otlp_json_roundtrip(tmp_path):
    otlp = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "t1",
                                "spanId": "s1",
                                "name": "chat gpt-4o-mini",
                                "startTimeUnixNano": "1000000",
                                "endTimeUnixNano": "2000000",
                                "status": {"code": "STATUS_CODE_OK"},
                                "attributes": [
                                    {
                                        "key": "gen_ai.operation.name",
                                        "value": {"stringValue": "chat"},
                                    },
                                    {
                                        "key": "gen_ai.usage.input_tokens",
                                        "value": {"intValue": "42"},
                                    },
                                    {"key": "temperature", "value": {"doubleValue": 0.5}},
                                    {"key": "cached", "value": {"boolValue": True}},
                                ],
                            },
                            {
                                "traceId": "t2",
                                "spanId": "s2",
                                "name": "boom",
                                "status": {"code": 2, "message": "timeout"},
                            },
                        ]
                    }
                ]
            }
        ]
    }
    path = tmp_path / "export.json"
    path.write_text(json.dumps(otlp))
    traces = {t.trace_id: t for t in load_traces(path)}
    assert set(traces) == {"t1", "t2"}
    span = traces["t1"].spans[0]
    assert span.is_llm
    assert span.input_tokens == 42
    assert span.attributes["temperature"] == 0.5
    assert span.attributes["cached"] is True
    assert traces["t2"].spans[0].status is SpanStatus.ERROR
    assert traces["t2"].spans[0].status_message == "timeout"


def test_flat_json_ingest(tmp_path):
    path = tmp_path / "flat.json"
    spans = [make_span("a", trace_id="x"), make_span("b", trace_id="x")]
    path.write_text(json.dumps([s.model_dump(mode="json") for s in spans]))
    [trace] = load_traces(path)
    assert trace.trace_id == "x"
    assert len(trace.spans) == 2


def test_ingest_rejects_garbage(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"neither": "format"}')
    with pytest.raises(TraceIngestError, match="expected OTLP-JSON"):
        load_traces(path)


def test_recorder_builds_nested_trace():
    recorder = TraceRecorder()
    with recorder.trace() as t, t.span("root"):
        with t.retrieval_span(query="q", documents=[{"id": "d1", "content": "x"}]):
            pass
        with t.llm_span(model="m") as llm:
            llm.set(COMPLETION, "answer")
    trace = t.build()
    assert len(trace.spans) == 3
    root = trace.root
    assert root is not None
    assert root.name == "root"
    children = [s for s in trace.spans if s.parent_span_id == root.span_id]
    assert len(children) == 2
    assert trace.final_output == "answer"


def test_recorder_marks_exceptions_as_error():
    recorder = TraceRecorder()
    with recorder.trace() as t, pytest.raises(RuntimeError):  # noqa: SIM117
        with t.tool_span("boom"):
            raise RuntimeError("kaput")
    [span] = t.build().spans
    assert span.status is SpanStatus.ERROR
    assert "kaput" in (span.status_message or "")


# --- budgets ---


async def test_budget_violation_scores_zero():
    trace = make_trace(llm_span("x", **{INPUT_TOKENS: 900, OUTPUT_TOKENS: 200}))
    case = Case(id="c", budgets=Budgets(max_total_tokens=1000))
    [score] = await BudgetCompliance().evaluate(case, trace)
    assert score.value == 0.0
    assert "total_tokens 1100 > budget 1000" in (score.reason or "")


async def test_budget_within_limits():
    trace = make_trace(llm_span("x", **{INPUT_TOKENS: 10, OUTPUT_TOKENS: 10}))
    case = Case(id="c", budgets=Budgets(max_total_tokens=1000, max_llm_calls=2))
    [score] = await BudgetCompliance().evaluate(case, trace)
    assert score.value == 1.0


async def test_budget_cost_from_pricing_table():
    trace = make_trace(
        llm_span("x", model="gpt-4o-mini", **{INPUT_TOKENS: 1_000_000, OUTPUT_TOKENS: 0})
    )
    case = Case(id="c", budgets=Budgets(max_cost_usd=0.10))
    [score] = await BudgetCompliance().evaluate(case, trace)
    # 1M input tokens on gpt-4o-mini = $0.15 > $0.10
    assert score.value == 0.0
    assert score.details["cost_usd"] == pytest.approx(0.15)


async def test_budget_skips_without_budgets():
    [score] = await BudgetCompliance().evaluate(Case(id="c"), make_trace(llm_span("x")))
    assert score.skipped


async def test_suite_default_budget_applies():
    trace = make_trace(llm_span("x", **{INPUT_TOKENS: 50, OUTPUT_TOKENS: 50}))
    evaluator = BudgetCompliance(default=Budgets(max_total_tokens=10))
    [score] = await evaluator.evaluate(Case(id="c"), trace)
    assert score.value == 0.0
