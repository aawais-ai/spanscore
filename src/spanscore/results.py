"""Result storage and summaries.

A :class:`ResultSet` is what a run produces and what every downstream command
(``gate``, ``report``, ``calibrate``) consumes — a plain JSON file, so results
can be committed as CI baselines and diffed in review.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from spanscore.evaluators.base import Score
from spanscore.stats import MeanCI, bootstrap_ci


class CaseResult(BaseModel):
    """All scores for one case."""

    case_id: str
    trace_id: str | None = None
    scores: list[Score] = Field(default_factory=list)
    error: str | None = None

    def value(self, metric: str) -> float | None:
        for score in self.scores:
            if score.metric == metric:
                return score.value
        return None


class MetricSummary(BaseModel):
    """Suite-level view of one metric."""

    metric: str
    mean: float
    ci_low: float
    ci_high: float
    n: int
    skipped: int

    @classmethod
    def from_ci(cls, metric: str, ci: MeanCI, skipped: int) -> MetricSummary:
        return cls(
            metric=metric,
            mean=ci.mean,
            ci_low=ci.ci_low,
            ci_high=ci.ci_high,
            n=ci.n,
            skipped=skipped,
        )


class ResultSet(BaseModel):
    """One evaluation run over one dataset."""

    dataset: str
    system: str = "system"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)
    results: list[CaseResult] = Field(default_factory=list)

    @property
    def metrics(self) -> list[str]:
        seen: dict[str, None] = {}
        for result in self.results:
            for score in result.scores:
                seen.setdefault(score.metric, None)
        return list(seen)

    def values(self, metric: str) -> dict[str, float]:
        """Non-skipped values for a metric, keyed by case id."""
        return {r.case_id: v for r in self.results if (v := r.value(metric)) is not None}

    def summary(self, metric: str) -> MetricSummary | None:
        values = list(self.values(metric).values())
        if not values:
            return None
        counted = sum(1 for r in self.results for s in r.scores if s.metric == metric and s.skipped)
        return MetricSummary.from_ci(metric, bootstrap_ci(values), skipped=counted)

    def summaries(self) -> list[MetricSummary]:
        return [s for m in self.metrics if (s := self.summary(m)) is not None]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> ResultSet:
        return cls.model_validate_json(Path(path).read_text())
