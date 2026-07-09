"""Gate semantics: significant+practical blocks; everything else warns or passes."""

import pytest

from spanscore.evaluators.base import Score
from spanscore.gate import GateConfig, MetricGate, Verdict, evaluate_gate
from spanscore.results import CaseResult, ResultSet


def result_set(metric: str, values: dict[str, float], system: str = "sys") -> ResultSet:
    return ResultSet(
        dataset="d",
        system=system,
        results=[
            CaseResult(case_id=cid, scores=[Score(metric=metric, value=v)])
            for cid, v in values.items()
        ],
    )


def ids(n: int) -> list[str]:
    return [f"case-{i}" for i in range(n)]


CONFIG = GateConfig(metrics={"recall@5": MetricGate(max_regression=0.03, min_cases=10)})


def test_blocks_significant_practical_regression():
    base = result_set("recall@5", dict.fromkeys(ids(40), 0.9))
    cand = result_set("recall@5", dict.fromkeys(ids(40), 0.8))  # -0.10 everywhere
    report = evaluate_gate(base, cand, CONFIG)
    [verdict] = report.verdicts
    assert verdict.verdict is Verdict.BLOCK
    assert report.blocked
    assert verdict.delta == pytest.approx(-0.1)


def test_warns_on_significant_but_small_regression():
    base = result_set("recall@5", dict.fromkeys(ids(40), 0.90))
    cand = result_set("recall@5", dict.fromkeys(ids(40), 0.88))  # -0.02 < max_regression
    [verdict] = evaluate_gate(base, cand, CONFIG).verdicts
    assert verdict.verdict is Verdict.WARN
    assert "small" in verdict.reason


def test_warns_on_large_but_noisy_delta():
    # 4 paired cases over min_cases=2: candidate loses 0.4 on half, gains on half
    config = GateConfig(metrics={"m": MetricGate(max_regression=0.03, min_cases=2)})
    base = {"a": 0.9, "b": 0.9, "c": 0.1, "d": 0.1}
    cand = {"a": 0.1, "b": 0.9, "c": 0.1, "d": 0.5}
    [verdict] = evaluate_gate(result_set("m", base), result_set("m", cand), config).verdicts
    assert verdict.verdict is Verdict.WARN
    assert "not significant" in verdict.reason


def test_passes_on_improvement():
    base = result_set("recall@5", dict.fromkeys(ids(40), 0.8))
    cand = result_set("recall@5", dict.fromkeys(ids(40), 0.9))
    [verdict] = evaluate_gate(base, cand, CONFIG).verdicts
    assert verdict.verdict is Verdict.PASS


def test_warns_below_min_cases():
    base = result_set("recall@5", dict.fromkeys(ids(5), 0.9))
    cand = result_set("recall@5", dict.fromkeys(ids(5), 0.1))
    [verdict] = evaluate_gate(base, cand, CONFIG).verdicts
    assert verdict.verdict is Verdict.WARN
    assert "not enough data" in verdict.reason


def test_pairs_by_case_id_not_order():
    config = GateConfig(metrics={"m": MetricGate(min_cases=2)})
    base = result_set("m", {"a": 0.0, "b": 1.0})
    cand = result_set("m", {"b": 1.0, "a": 0.0})  # same values, different order
    [verdict] = evaluate_gate(base, cand, config).verdicts
    assert verdict.delta == 0.0


def test_config_from_toml(tmp_path):
    path = tmp_path / "gate.toml"
    path.write_text(
        '[gate]\nalpha = 0.1\n\n[metrics."recall@5"]\nmax_regression = 0.05\nmin_cases = 20\n'
    )
    config = GateConfig.from_toml(path)
    assert config.alpha == 0.1
    assert config.metrics["recall@5"].max_regression == 0.05
    assert config.metrics["recall@5"].min_cases == 20
