"""Judge calibration: does your LLM judge agree with humans?

Everyone ships an LLM judge; almost nobody measures it. This module compares
judge scores with human labels for the same cases and reports:

* **Weighted Cohen's κ** — chance-corrected agreement for the ordinal rubric
  (quadratic weights by default, so near-misses count less against the judge
  than gross disagreements).
* **Kendall's τ-b** — rank correlation with tie correction: does the judge at
  least *order* answers the way a human does?
* **Confusion matrix and per-level bias** — where on the scale the judge is
  systematically generous or harsh.
* **Length-bias diagnostic** — the classic failure: judges rewarding verbose
  answers. Reported as τ between answer length and judge score, next to the
  same correlation for humans.

κ on a handful of labels is noise, so the report refuses to state κ below
``MIN_LABELS`` (30) and carries an explicit warning instead. Better no number
than a false one.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from pydantic import BaseModel

MIN_LABELS = 30


class CalibrationReport(BaseModel):
    """Agreement between a judge and human labels on a shared rubric."""

    n: int
    levels: list[float]
    kappa: float | None
    kappa_weighting: str
    tau: float | None
    exact_agreement: float
    confusion: list[list[int]]  # rows = human level, cols = judge level
    mean_bias: float  # mean(judge - human); positive = judge is generous
    bias_by_level: dict[str, float]  # human level -> mean(judge - human) there
    length_tau_judge: float | None = None
    length_tau_human: float | None = None
    warnings: list[str] = []

    def summary(self) -> str:
        kappa = f"{self.kappa:.3f}" if self.kappa is not None else "not reported"
        tau = f"{self.tau:.3f}" if self.tau is not None else "n/a"
        lines = [
            f"n={self.n} labelled cases, levels={self.levels}",
            f"weighted kappa ({self.kappa_weighting}): {kappa}",
            f"kendall tau-b: {tau}",
            f"exact agreement: {self.exact_agreement:.1%}",
            f"mean bias (judge - human): {self.mean_bias:+.3f}",
        ]
        lines.extend(f"warning: {w}" for w in self.warnings)
        return "\n".join(lines)


def calibrate(
    judge_scores: list[float],
    human_scores: list[float],
    *,
    weighting: str = "quadratic",
    answer_lengths: list[int] | None = None,
) -> CalibrationReport:
    """Build a :class:`CalibrationReport` from aligned judge/human scores.

    Inputs must be aligned by case. Scores are treated as levels of one
    ordinal rubric (e.g. 1-5); both sides must use the same scale.
    """
    if len(judge_scores) != len(human_scores):
        raise ValueError(
            f"scores must align: {len(judge_scores)} judge vs {len(human_scores)} human"
        )
    if not judge_scores:
        raise ValueError("cannot calibrate on zero labels")

    n = len(judge_scores)
    judge = np.asarray(judge_scores, dtype=float)
    human = np.asarray(human_scores, dtype=float)
    levels = sorted(set(judge.tolist()) | set(human.tolist()))
    warnings: list[str] = []

    kappa: float | None = None
    if n < MIN_LABELS:
        warnings.append(
            f"kappa not reported: {n} labels < minimum {MIN_LABELS}; "
            "kappa on small samples is noise"
        )
    else:
        kappa = _weighted_kappa(human, judge, levels, weighting)

    index = {level: i for i, level in enumerate(levels)}
    confusion = [[0] * len(levels) for _ in levels]
    for h, j in zip(human, judge, strict=True):
        confusion[index[h]][index[j]] += 1

    per_level: dict[str, float] = {}
    for level in levels:
        mask = human == level
        if mask.any():
            per_level[f"{level:g}"] = float((judge[mask] - human[mask]).mean())

    length_tau_judge = length_tau_human = None
    if answer_lengths is not None:
        if len(answer_lengths) != n:
            raise ValueError("answer_lengths must align with scores")
        lengths = np.asarray(answer_lengths, dtype=float)
        length_tau_judge = _kendall_tau(lengths, judge)
        length_tau_human = _kendall_tau(lengths, human)
        # A constant human score has undefined tau; treat it as zero correlation.
        if length_tau_judge is not None and length_tau_judge - (length_tau_human or 0.0) > 0.2:
            human_tau_text = f"{length_tau_human:.2f}" if length_tau_human is not None else "n/a"
            warnings.append(
                "possible verbosity bias: judge scores correlate with answer length "
                f"(tau={length_tau_judge:.2f}) much more than human scores "
                f"(tau={human_tau_text})"
            )

    return CalibrationReport(
        n=n,
        levels=levels,
        kappa=kappa,
        kappa_weighting=weighting,
        tau=_kendall_tau(human, judge),
        exact_agreement=float((judge == human).mean()),
        confusion=confusion,
        mean_bias=float((judge - human).mean()),
        bias_by_level=per_level,
        length_tau_judge=length_tau_judge,
        length_tau_human=length_tau_human,
        warnings=warnings,
    )


def _weighted_kappa(
    human: np.ndarray, judge: np.ndarray, levels: list[float], weighting: str
) -> float:
    """Weighted Cohen's kappa over ordinal levels."""
    if weighting not in {"linear", "quadratic"}:
        raise ValueError(f"weighting must be 'linear' or 'quadratic', got {weighting!r}")
    k = len(levels)
    if k == 1:
        return 1.0  # total agreement on a degenerate scale
    index = {level: i for i, level in enumerate(levels)}
    n = len(human)

    observed = np.zeros((k, k))
    for h, j in zip(human, judge, strict=True):
        observed[index[h], index[j]] += 1
    observed /= n

    h_marginal = observed.sum(axis=1)
    j_marginal = observed.sum(axis=0)
    expected = np.outer(h_marginal, j_marginal)

    i_idx, j_idx = np.indices((k, k))
    distance = np.abs(i_idx - j_idx) / (k - 1)
    weights = distance if weighting == "linear" else distance**2

    disagreement_observed = float((weights * observed).sum())
    disagreement_expected = float((weights * expected).sum())
    if disagreement_expected == 0:
        return 1.0
    return 1.0 - disagreement_observed / disagreement_expected


def _kendall_tau(x: np.ndarray, y: np.ndarray) -> float | None:
    """Kendall's tau-b (tie-corrected). O(n^2); fine for calibration set sizes."""
    n = len(x)
    if n < 2:
        return None
    concordant = discordant = 0
    for i in range(n - 1):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        product = dx * dy
        concordant += int((product > 0).sum())
        discordant += int((product < 0).sum())

    total_pairs = n * (n - 1) // 2
    ties_x = sum(c * (c - 1) // 2 for c in Counter(x.tolist()).values())
    ties_y = sum(c * (c - 1) // 2 for c in Counter(y.tolist()).values())
    denominator = math.sqrt((total_pairs - ties_x) * (total_pairs - ties_y))
    if denominator == 0:
        return None
    return (concordant - discordant) / denominator
