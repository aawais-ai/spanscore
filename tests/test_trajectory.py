"""Trajectory evaluators against hand-built traces."""

import json

import pytest

from spanscore.cases import Case
from spanscore.evaluators.trajectory import (
    ErrorRecovery,
    GoalDrift,
    ToolArgsCorrectness,
    ToolSelection,
    TrajectoryEfficiency,
    _levenshtein,
)
from spanscore.trace.model import SpanStatus
from tests.conftest import llm_span, make_trace, tool_span


async def test_tool_selection_set_f1():
    trace = make_trace(tool_span("search"), tool_span("fetch"), tool_span("irrelevant"))
    c = Case(id="c", expected_tools=["search", "fetch", "summarize"])
    [score] = await ToolSelection().evaluate(c, trace)
    # precision 2/3, recall 2/3 -> F1 = 2/3
    assert score.value == pytest.approx(2 / 3)


async def test_tool_selection_sequence_similarity():
    trace = make_trace(
        tool_span("a", start=0, end=1),
        tool_span("c", start=2, end=3),
        tool_span("b", start=4, end=5),
    )
    c = Case(id="c", expected_tools=["a", "b", "c"])
    [score] = await ToolSelection(mode="sequence").evaluate(c, trace)
    # levenshtein([a,b,c], [a,c,b]) = 2 (substitute twice); 1 - 2/3 = 1/3
    assert score.value == pytest.approx(1 / 3)


async def test_tool_selection_no_calls_scores_zero():
    [score] = await ToolSelection().evaluate(
        Case(id="c", expected_tools=["a"]), make_trace(llm_span("x"))
    )
    assert score.value == 0.0


def test_levenshtein_golden():
    assert _levenshtein(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert _levenshtein(["a", "b"], ["b", "a"]) == 2
    assert _levenshtein([], ["a"]) == 1
    assert _levenshtein(["a", "b", "c"], ["a", "c"]) == 1


async def test_tool_args_subset_match():
    trace = make_trace(
        tool_span("search", {"query": "claims deadline", "limit": 5}),
        tool_span("fetch", {"url": "wrong"}),
    )
    c = Case(
        id="c",
        expected_tool_args={
            "search": {"query": "claims deadline"},  # subset of actual -> pass
            "fetch": {"url": "right"},  # mismatch -> fail
        },
    )
    [score] = await ToolArgsCorrectness().evaluate(c, trace)
    assert score.value == 0.5
    assert "fetch" in (score.reason or "")


async def test_efficiency_penalizes_extra_steps():
    trace = make_trace(*(tool_span("t", {"i": i}, start=i, end=i + 1) for i in range(4)))
    c = Case(id="c", reference_trajectory_length=2)
    [score] = await TrajectoryEfficiency().evaluate(c, trace)
    assert score.value == 0.5
    assert score.details["loop_detected"] is False


async def test_efficiency_detects_loops():
    # same tool, same args, 3 times -> loop cap even though steps == reference
    spans = [tool_span("retry", {"q": "x"}, start=i, end=i + 1) for i in range(3)]
    c = Case(id="c", reference_trajectory_length=3)
    [score] = await TrajectoryEfficiency(loop_cap=0.5).evaluate(c, make_trace(*spans))
    assert score.value == 0.5
    assert score.details["loop_detected"] is True


async def test_goal_drift_normalizes_rubric():
    class Judge:
        name = "fake"

        async def complete(self, system: str, user: str) -> str:
            assert "search" in user
            return json.dumps({"score": 5, "reasoning": "on task"})

    trace = make_trace(tool_span("search", {"q": "x"}))
    [score] = await GoalDrift(Judge()).evaluate(Case(id="c", query="find x"), trace)
    assert score.value == 1.0


async def test_error_recovery_recovered():
    trace = make_trace(
        tool_span("fetch", start=0, end=1_000_000, status=SpanStatus.ERROR),
        tool_span("fetch", start=2_000_000, end=3_000_000),
        llm_span("final answer", start=4_000_000, end=5_000_000),
    )
    [score] = await ErrorRecovery().evaluate(Case(id="c"), trace)
    assert score.value == 1.0


async def test_error_recovery_not_recovered():
    trace = make_trace(tool_span("fetch", start=0, end=1_000_000, status=SpanStatus.ERROR))
    [score] = await ErrorRecovery().evaluate(Case(id="c"), trace)
    assert score.value == 0.0


async def test_error_recovery_skips_when_nothing_failed():
    [score] = await ErrorRecovery().evaluate(Case(id="c"), make_trace(tool_span("ok")))
    assert score.skipped
