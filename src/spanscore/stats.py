"""Bootstrap statistics for metric summaries and the regression gate.

Judge-backed metrics are noisy; a mean without an interval invites
over-reading, and a gate on raw deltas flaps. Everything here is a
percentile bootstrap: :func:`bootstrap_ci` for a single sample's mean,
:func:`paired_bootstrap_delta` for the candidate-minus-baseline difference
resampled *by case* so the pairing is preserved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_RESAMPLES = 2000
DEFAULT_SEED = 20260709  # fixed by default: identical inputs → identical gate verdicts


@dataclass(frozen=True)
class MeanCI:
    """Sample mean with a percentile-bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    n: int


@dataclass(frozen=True)
class PairedDelta:
    """Candidate-minus-baseline mean difference with a paired-bootstrap CI."""

    delta: float
    ci_low: float
    ci_high: float
    n: int

    @property
    def significant(self) -> bool:
        """True when the CI excludes zero."""
        return self.ci_low > 0 or self.ci_high < 0


def bootstrap_ci(
    values: list[float],
    *,
    alpha: float = 0.05,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> MeanCI:
    """Percentile-bootstrap CI for the mean of ``values``."""
    if not values:
        raise ValueError("cannot bootstrap an empty sample")
    arr = np.asarray(values, dtype=float)
    if len(arr) == 1:
        return MeanCI(mean=float(arr[0]), ci_low=float(arr[0]), ci_high=float(arr[0]), n=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return MeanCI(mean=float(arr.mean()), ci_low=float(low), ci_high=float(high), n=len(arr))


def paired_bootstrap_delta(
    baseline: list[float],
    candidate: list[float],
    *,
    alpha: float = 0.05,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> PairedDelta:
    """Paired-bootstrap CI for ``mean(candidate) - mean(baseline)``.

    Inputs must be aligned by case (same case at the same index); resampling
    draws whole cases so per-case correlation between the two systems is
    preserved. This is what stops the gate from flapping on judge variance.
    """
    if len(baseline) != len(candidate):
        raise ValueError(
            f"paired samples must align: {len(baseline)} baseline vs {len(candidate)} candidate"
        )
    if not baseline:
        raise ValueError("cannot bootstrap an empty sample")
    diffs = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    if len(diffs) == 1:
        d = float(diffs[0])
        return PairedDelta(delta=d, ci_low=d, ci_high=d, n=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(resamples, len(diffs)))
    means = diffs[idx].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return PairedDelta(
        delta=float(diffs.mean()), ci_low=float(low), ci_high=float(high), n=len(diffs)
    )
