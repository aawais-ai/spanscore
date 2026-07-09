"""Trajectory evaluators — scoring *how* the agent got there.

These read the trace's tool spans (``gen_ai.operation.name = execute_tool``),
so they work on any framework that emits GenAI-convention spans, offline in
CI and on ingested production traces alike.
"""

from __future__ import annotations

import json

from spanscore.cases import Case
from spanscore.evaluators.base import Evaluator, Score
from spanscore.judge import rubrics
from spanscore.judge.client import Judge, JudgeParseError, parse_verdict
from spanscore.trace.model import SpanStatus, Trace


class ToolSelection(Evaluator):
    """Did the agent call the expected tools?

    ``mode="set"`` (default): F1 between the sets of expected and called tool
    names — order-insensitive, extra calls cost precision, missing calls cost
    recall. ``mode="sequence"``: normalized Levenshtein similarity between the
    expected and actual call sequences, for workflows where order is the point.
    """

    metric = "tool_selection"

    def __init__(self, mode: str = "set"):
        if mode not in {"set", "sequence"}:
            raise ValueError(f"mode must be 'set' or 'sequence', got {mode!r}")
        self.mode = mode

    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        if not case.expected_tools:
            return self.skip("case has no expected_tools")
        actual = trace.tool_sequence
        if self.mode == "set":
            expected, called = set(case.expected_tools), set(actual)
            if not called:
                return [self.score(0.0, reason="no tool calls in trace")]
            hits = len(expected & called)
            precision, recall = hits / len(called), hits / len(expected)
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            return [self.score(f1, expected=sorted(expected), called=actual)]
        distance = _levenshtein(case.expected_tools, actual)
        longest = max(len(case.expected_tools), len(actual))
        value = 1.0 - distance / longest if longest else 1.0
        return [self.score(value, expected=case.expected_tools, called=actual)]


class ToolArgsCorrectness(Evaluator):
    """Were the expected tools called with the expected arguments?

    ``case.expected_tool_args`` maps tool name → expected argument subset;
    a tool passes when at least one of its calls contains every expected
    key/value pair. Deterministic; score = fraction of expected tools passing.
    """

    metric = "tool_args_correctness"

    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        if not case.expected_tool_args:
            return self.skip("case has no expected_tool_args")
        calls: dict[str, list[dict[str, object]]] = {}
        for span in trace.tool_spans:
            if span.tool_name and (args := span.tool_arguments) is not None:
                calls.setdefault(span.tool_name, []).append(args)
        failures: dict[str, str] = {}
        for tool, expected in case.expected_tool_args.items():
            tool_calls = calls.get(tool)
            if not tool_calls:
                failures[tool] = "never called with parseable arguments"
            elif not any(expected.items() <= call.items() for call in tool_calls):
                failures[tool] = f"no call matched {json.dumps(expected)}"
        total = len(case.expected_tool_args)
        value = (total - len(failures)) / total
        reason = "; ".join(f"{t}: {why}" for t, why in failures.items()) or None
        return [self.score(value, reason=reason)]


class TrajectoryEfficiency(Evaluator):
    """Steps taken versus the reference trajectory, with loop detection.

    Score = min(1, reference_length / actual_steps): meeting or beating the
    reference scores 1.0, a trajectory twice as long scores 0.5. Three or more
    identical calls (same tool, same arguments) flag a loop and cap the score
    at ``loop_cap``, because a looping agent that stumbles onto the answer is
    still a defect.
    """

    metric = "trajectory_efficiency"

    def __init__(self, loop_cap: float = 0.5):
        self.loop_cap = loop_cap

    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        reference = case.reference_trajectory_length or (
            len(case.expected_tools) if case.expected_tools else None
        )
        if reference is None:
            return self.skip("case has no reference_trajectory_length or expected_tools")
        steps = len(trace.tool_spans)
        if steps == 0:
            return [self.score(0.0, reason="no tool calls in trace")]
        value = min(1.0, reference / steps)
        signatures = [
            (span.tool_name, json.dumps(span.tool_arguments, sort_keys=True))
            for span in trace.tool_spans
        ]
        worst_repeat = max(signatures.count(sig) for sig in set(signatures))
        loop = worst_repeat >= 3
        if loop:
            value = min(value, self.loop_cap)
        return [
            self.score(
                value,
                reason=f"identical call repeated {worst_repeat}x" if loop else None,
                steps=steps,
                reference=reference,
                loop_detected=loop,
            )
        ]


class GoalDrift(Evaluator):
    """Judge-scored: do the agent's steps stay in service of the user's goal?

    Anchored 1-5 rubric, normalized to [0, 1]. Needs ``case.query`` as the
    goal and at least one tool span.
    """

    metric = "goal_drift"

    def __init__(self, judge: Judge):
        self.judge = judge

    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        if not case.query:
            return self.skip("case has no query to serve as the goal")
        steps = [
            f"{i}. {span.tool_name}({json.dumps(span.tool_arguments or {})})"
            for i, span in enumerate(trace.tool_spans, start=1)
        ]
        if not steps:
            return self.skip("trace has no tool calls")
        prompt = rubrics.GOAL_DRIFT.format(goal=case.query, steps="\n".join(steps))
        try:
            verdict = parse_verdict(await self.judge.complete(rubrics.SYSTEM, prompt))
        except JudgeParseError as exc:
            return self.skip(f"judge output unparseable: {exc}")
        level = min(max(verdict.score, 1.0), 5.0)
        return [self.score((level - 1) / 4, reason=verdict.reasoning or None, rubric_level=level)]


class ErrorRecovery(Evaluator):
    """When a tool call failed, did the agent recover?

    For every tool span with ERROR status, recovery means a later successful
    span (any tool or LLM call) — i.e. the agent kept going and the trace
    ends in a usable state (root span not ERROR, or a final completion
    exists). Score = recovered failures / failures. Skips when nothing failed:
    a suite where this metric never fires needs fault-injection cases.
    """

    metric = "error_recovery"

    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        failures = [s for s in trace.tool_spans if s.status is SpanStatus.ERROR]
        if not failures:
            return self.skip("no failed tool calls in trace")
        last = trace.spans[-1] if trace.spans else None
        ended_usable = trace.final_output is not None or (
            last is not None and last.status is not SpanStatus.ERROR
        )
        recovered = 0
        for failure in failures:
            later_ok = any(
                s.start_time_unix_nano > failure.end_time_unix_nano
                and s.status is not SpanStatus.ERROR
                and (s.is_tool or s.is_llm)
                for s in trace.spans
            )
            if later_ok and ended_usable:
                recovered += 1
        return [self.score(recovered / len(failures), failures=len(failures), recovered=recovered)]


def _levenshtein(a: list[str], b: list[str]) -> int:
    """Edit distance over token lists."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, tok_a in enumerate(a, start=1):
        current = [i]
        for j, tok_b in enumerate(b, start=1):
            cost = 0 if tok_a == tok_b else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]
