"""Evaluator interface.

An evaluator turns ``(case, trace)`` into one or more :class:`Score` values.
Everything is scored from the trace — that is what keeps spanscore framework-
agnostic. Deterministic evaluators simply never await; judge-backed ones call
their model inside :meth:`evaluate`.

Scores are floats in ``[0, 1]`` unless the metric's docstring says otherwise,
so the gate and report can treat metrics uniformly. An evaluator that cannot
run (missing gold data, no matching span) returns a skipped score with a
reason rather than raising — one broken case must not take down a suite.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from spanscore.cases import Case
from spanscore.trace.model import Trace


class Score(BaseModel):
    """One metric value for one case."""

    metric: str
    value: float | None
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def skipped(self) -> bool:
        return self.value is None


class Evaluator(ABC):
    """Base class for all evaluators."""

    #: Metric name used in results, gate config, and the report.
    metric: str

    @abstractmethod
    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        """Score one case against its trace."""

    def score(self, value: float | None, reason: str | None = None, **details: Any) -> Score:
        return Score(metric=self.metric, value=value, reason=reason, details=details)

    def skip(self, reason: str) -> list[Score]:
        return [Score(metric=self.metric, value=None, reason=reason)]
