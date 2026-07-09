"""Statistics and calibration: hand-computed golden values."""

import pytest

from spanscore.judge.calibrate import MIN_LABELS, calibrate
from spanscore.stats import bootstrap_ci, paired_bootstrap_delta


def test_bootstrap_ci_brackets_the_mean():
    values = [0.2, 0.4, 0.6, 0.8] * 10
    ci = bootstrap_ci(values)
    assert ci.mean == pytest.approx(0.5)
    assert ci.ci_low < 0.5 < ci.ci_high
    assert ci.n == 40


def test_bootstrap_ci_is_deterministic_by_default():
    values = [0.1, 0.5, 0.9, 0.3, 0.7]
    assert bootstrap_ci(values) == bootstrap_ci(values)


def test_bootstrap_ci_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        bootstrap_ci([])


def test_paired_delta_constant_shift_is_significant():
    baseline = [0.5, 0.6, 0.4, 0.7, 0.5] * 8
    candidate = [v + 0.1 for v in baseline]
    delta = paired_bootstrap_delta(baseline, candidate)
    assert delta.delta == pytest.approx(0.1)
    assert delta.significant
    assert delta.ci_low > 0


def test_paired_delta_identical_samples_not_significant():
    values = [0.5, 0.6, 0.4, 0.7] * 10
    delta = paired_bootstrap_delta(values, values)
    assert delta.delta == 0.0
    assert not delta.significant


def test_paired_delta_requires_alignment():
    with pytest.raises(ValueError, match="align"):
        paired_bootstrap_delta([0.1], [0.1, 0.2])


# --- calibration ---


def test_kappa_binary_golden():
    """Classic 2x2: 15/5//5/15 -> kappa = 0.5 (hand-computed).

    Observed agreement 30/40 = 0.75; expected 0.5 by symmetric marginals;
    kappa = (0.75 - 0.5) / (1 - 0.5) = 0.5. For a binary scale weighted and
    unweighted kappa coincide.
    """
    human = [1] * 20 + [2] * 20
    judge = [1] * 15 + [2] * 5 + [1] * 5 + [2] * 15
    report = calibrate([float(j) for j in judge], [float(h) for h in human])
    assert report.kappa == pytest.approx(0.5)
    assert report.exact_agreement == pytest.approx(0.75)
    assert report.confusion == [[15, 5], [5, 15]]


def test_kappa_perfect_agreement():
    scores = [float(1 + i % 5) for i in range(40)]
    report = calibrate(scores, scores)
    assert report.kappa == pytest.approx(1.0)
    assert report.tau == pytest.approx(1.0)
    assert report.mean_bias == 0.0


def test_kappa_refused_below_min_labels():
    scores = [1.0, 2.0] * 10  # n=20 < 30
    report = calibrate(scores, scores)
    assert report.n == 20 < MIN_LABELS
    assert report.kappa is None
    assert any("kappa not reported" in w for w in report.warnings)
    # tau and agreement are still informative on small n
    assert report.tau == pytest.approx(1.0)


def test_tau_golden_with_ties():
    """x=[1,1,2], y=[1,2,2]: C=1, D=0, ties_x=1, ties_y=1 -> tau = 1/2."""
    report = calibrate([1.0, 2.0, 2.0], [1.0, 1.0, 2.0])
    assert report.tau == pytest.approx(0.5)


def test_bias_direction():
    human = [3.0] * 30
    judge = [4.0] * 30  # judge one level generous everywhere
    report = calibrate(judge, human)
    assert report.mean_bias == pytest.approx(1.0)
    assert report.bias_by_level == {"3": 1.0}


def test_verbosity_bias_warning():
    # judge score tracks length; human score does not
    n = 30
    lengths = list(range(n))
    human = [3.0] * n
    judge = [float(1 + (length * 4) // n) for length in lengths]
    report = calibrate(judge, human, answer_lengths=lengths)
    assert report.length_tau_judge is not None
    assert any("verbosity" in w for w in report.warnings)


def test_calibrate_requires_alignment():
    with pytest.raises(ValueError, match="align"):
        calibrate([1.0], [1.0, 2.0])
