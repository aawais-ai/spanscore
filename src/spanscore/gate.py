"""The statistical regression gate.

A naive gate ("block if faithfulness dropped") flaps on judge variance and
teaches the team to ignore it. This gate blocks only when a regression is
both **statistically significant** (the paired-bootstrap CI on the
candidate-minus-baseline delta excludes zero) and **practically large**
(|delta| beyond the metric's ``max_regression``). Small-but-real regressions
and large-but-noisy ones both pass with a warning instead.

Configuration lives in ``gate.toml``::

    [gate]
    alpha = 0.05
    resamples = 2000

    [metrics."recall@5"]
    max_regression = 0.03      # block beyond 3 points

    [metrics.faithfulness]
    max_regression = 0.05
    min_cases = 30             # refuse to judge on fewer paired cases
"""

from __future__ import annotations

import tomllib
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from spanscore.results import ResultSet
from spanscore.stats import paired_bootstrap_delta


class MetricGate(BaseModel):
    """Gate thresholds for one metric. Higher metric values are better."""

    max_regression: float = 0.03
    min_cases: int = 10


class GateConfig(BaseModel):
    alpha: float = 0.05
    resamples: int = 2000
    metrics: dict[str, MetricGate] = Field(default_factory=dict)

    @classmethod
    def from_toml(cls, path: str | Path) -> GateConfig:
        payload = tomllib.loads(Path(path).read_text())
        return cls(**payload.get("gate", {}), metrics=payload.get("metrics", {}))


class Verdict(StrEnum):
    PASS = "pass"  # noqa: S105 — a verdict, not a password
    WARN = "warn"
    BLOCK = "block"


class MetricVerdict(BaseModel):
    metric: str
    verdict: Verdict
    reason: str
    delta: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = 0


class GateReport(BaseModel):
    verdicts: list[MetricVerdict]

    @property
    def blocked(self) -> bool:
        return any(v.verdict is Verdict.BLOCK for v in self.verdicts)


def evaluate_gate(baseline: ResultSet, candidate: ResultSet, config: GateConfig) -> GateReport:
    """Compare candidate against baseline for every configured metric."""
    verdicts = [
        _gate_metric(metric, gate, baseline, candidate, config)
        for metric, gate in config.metrics.items()
    ]
    return GateReport(verdicts=verdicts)


def _gate_metric(
    metric: str,
    gate: MetricGate,
    baseline: ResultSet,
    candidate: ResultSet,
    config: GateConfig,
) -> MetricVerdict:
    base_values = baseline.values(metric)
    cand_values = candidate.values(metric)
    paired_ids = sorted(base_values.keys() & cand_values.keys())

    if len(paired_ids) < gate.min_cases:
        return MetricVerdict(
            metric=metric,
            verdict=Verdict.WARN,
            reason=(
                f"only {len(paired_ids)} paired cases (< {gate.min_cases}); not enough data to gate"
            ),
            n=len(paired_ids),
        )

    delta = paired_bootstrap_delta(
        [base_values[i] for i in paired_ids],
        [cand_values[i] for i in paired_ids],
        alpha=config.alpha,
        resamples=config.resamples,
    )

    significant_regression = delta.ci_high < 0
    practical = abs(delta.delta) > gate.max_regression

    if significant_regression and practical:
        verdict, reason = (
            Verdict.BLOCK,
            (
                f"regression of {delta.delta:+.4f} is significant "
                f"(95% CI [{delta.ci_low:+.4f}, {delta.ci_high:+.4f}]) "
                f"and beyond max_regression={gate.max_regression}"
            ),
        )
    elif significant_regression:
        verdict, reason = (
            Verdict.WARN,
            (
                f"significant but small regression ({delta.delta:+.4f}, "
                f"within max_regression={gate.max_regression})"
            ),
        )
    elif delta.delta < -gate.max_regression:
        verdict, reason = (
            Verdict.WARN,
            (
                f"large but not significant delta ({delta.delta:+.4f}, "
                f"95% CI [{delta.ci_low:+.4f}, {delta.ci_high:+.4f}] includes zero) — "
                "consider more cases"
            ),
        )
    else:
        verdict, reason = Verdict.PASS, f"delta {delta.delta:+.4f}"

    return MetricVerdict(
        metric=metric,
        verdict=verdict,
        reason=reason,
        delta=delta.delta,
        ci_low=delta.ci_low,
        ci_high=delta.ci_high,
        n=delta.n,
    )
