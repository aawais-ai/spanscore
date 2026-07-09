"""Suite execution: task mode and trace mode.

Task mode runs your async task function over a dataset, recording spans as it
goes. Trace mode scores traces that already exist — exported from production,
CI, or any framework that speaks OTel. Both end in the same place: every
evaluator sees ``(case, trace)`` and contributes scores to a
:class:`~spanscore.results.ResultSet`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from spanscore.cases import Case, Dataset
from spanscore.evaluators.base import Evaluator
from spanscore.results import CaseResult, ResultSet
from spanscore.trace.model import Trace
from spanscore.trace.record import TraceBuilder, TraceRecorder

#: A task takes the case and a trace builder, does its work inside spans,
#: and returns nothing — everything an evaluator needs must be in the trace.
Task = Callable[[Case, TraceBuilder], Awaitable[None]]

TRACE_CASE_ID_ATTR = "spanscore.case.id"


@dataclass
class Suite:
    """A runnable evaluation: dataset + evaluators (+ task for task mode)."""

    dataset: Dataset
    evaluators: list[Evaluator]
    task: Task | None = None
    name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name is None:
            self.name = self.dataset.name


async def run_suite(suite: Suite, *, concurrency: int = 8) -> ResultSet:
    """Task mode: execute ``suite.task`` for every case, then evaluate."""
    if suite.task is None:
        raise ValueError("suite has no task; use score_traces() for trace mode")
    recorder = TraceRecorder()
    semaphore = asyncio.Semaphore(concurrency)

    async def one(case: Case) -> CaseResult:
        async with semaphore:
            with recorder.trace() as builder:
                try:
                    assert suite.task is not None
                    await suite.task(case, builder)
                except Exception as exc:
                    trace = builder.build()
                    result = await _evaluate_case(suite.evaluators, case, trace)
                    result.error = f"{type(exc).__name__}: {exc}"
                    return result
            trace = builder.build()
            return await _evaluate_case(suite.evaluators, case, trace)

    results = await asyncio.gather(*(one(case) for case in suite.dataset.cases))
    return ResultSet(
        dataset=suite.dataset.name,
        system=suite.name or suite.dataset.name,
        metadata=suite.metadata,
        results=list(results),
    )


async def score_traces(suite: Suite, traces: list[Trace], *, concurrency: int = 8) -> ResultSet:
    """Trace mode: score already-recorded traces against the dataset.

    Traces are matched to cases by the ``spanscore.case.id`` attribute on any
    span; unmatched traces are paired with cases in order as a fallback and
    the pairing method is recorded in the result metadata.
    """
    by_case: dict[str, Trace] = {}
    unmatched: list[Trace] = []
    for trace in traces:
        case_id = _case_id_of(trace)
        if case_id is not None:
            by_case[case_id] = trace
        else:
            unmatched.append(trace)

    pairing = "case-id attribute" if by_case else "dataset order"
    if not by_case:
        by_case = {
            case.id: trace for case, trace in zip(suite.dataset.cases, unmatched, strict=False)
        }

    semaphore = asyncio.Semaphore(concurrency)

    async def one(case: Case) -> CaseResult:
        async with semaphore:
            trace = by_case.get(case.id)
            if trace is None:
                return CaseResult(case_id=case.id, error="no trace for case")
            return await _evaluate_case(suite.evaluators, case, trace)

    results = await asyncio.gather(*(one(case) for case in suite.dataset.cases))
    return ResultSet(
        dataset=suite.dataset.name,
        system=suite.name or suite.dataset.name,
        metadata={**suite.metadata, "pairing": pairing, "traces": len(traces)},
        results=list(results),
    )


async def _evaluate_case(evaluators: list[Evaluator], case: Case, trace: Trace) -> CaseResult:
    result = CaseResult(case_id=case.id, trace_id=trace.trace_id)
    for evaluator in evaluators:
        try:
            result.scores.extend(await evaluator.evaluate(case, trace))
        except Exception as exc:
            result.scores.append(evaluator.skip(f"evaluator raised {type(exc).__name__}: {exc}")[0])
    return result


def _case_id_of(trace: Trace) -> str | None:
    for span in trace.spans:
        case_id = span.attributes.get(TRACE_CASE_ID_ATTR)
        if case_id is not None:
            return str(case_id)
    return None
