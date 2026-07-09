"""End-to-end: task mode, trace mode, judge cache/ensemble, report, CLI."""

import json

from typer.testing import CliRunner

from spanscore.cases import Case, Dataset
from spanscore.cli import app
from spanscore.evaluators.retrieval import MRR, RecallAtK
from spanscore.judge.client import CachedJudge, EnsembleJudge, parse_verdict
from spanscore.report import render_report
from spanscore.results import ResultSet
from spanscore.runner import TRACE_CASE_ID_ATTR, Suite, run_suite, score_traces
from spanscore.trace.model import COMPLETION
from tests.conftest import make_trace, retrieval_span

runner = CliRunner()


def dataset() -> Dataset:
    return Dataset(
        name="mini",
        cases=[
            Case(id="one", query="q1", relevant_doc_ids=["d1"]),
            Case(id="two", query="q2", relevant_doc_ids=["d9"]),
        ],
    )


async def echo_task(case: Case, trace) -> None:
    with trace.span("run", **{TRACE_CASE_ID_ATTR: case.id}):
        with trace.retrieval_span(query=case.query or "", documents=[{"id": "d1", "content": "x"}]):
            pass
        with trace.llm_span(model="fake") as span:
            span.set(COMPLETION, "answer")


async def test_task_mode_end_to_end():
    suite = Suite(dataset=dataset(), task=echo_task, evaluators=[RecallAtK(1), MRR()])
    results = await run_suite(suite)
    assert results.values("recall@1") == {"one": 1.0, "two": 0.0}
    [summary] = [s for s in results.summaries() if s.metric == "recall@1"]
    assert summary.mean == 0.5


async def test_task_mode_survives_task_exceptions():
    async def flaky(case: Case, trace) -> None:
        if case.id == "two":
            raise RuntimeError("boom")
        await echo_task(case, trace)

    suite = Suite(dataset=dataset(), task=flaky, evaluators=[RecallAtK(1)])
    results = await run_suite(suite)
    two = next(r for r in results.results if r.case_id == "two")
    assert two.error == "RuntimeError: boom"
    one = next(r for r in results.results if r.case_id == "one")
    assert one.value("recall@1") == 1.0


async def test_trace_mode_matches_by_case_id_attribute():
    traces = [
        make_trace(retrieval_span([{"id": "d1"}], **{TRACE_CASE_ID_ATTR: "two"}), trace_id="t-x"),
        make_trace(retrieval_span([{"id": "d1"}], **{TRACE_CASE_ID_ATTR: "one"}), trace_id="t-y"),
    ]
    suite = Suite(dataset=dataset(), evaluators=[RecallAtK(1)])
    results = await score_traces(suite, traces)
    assert results.metadata["pairing"] == "case-id attribute"
    # "two" wants d9 but got d1 -> 0; "one" wants d1 -> 1
    assert results.values("recall@1") == {"one": 1.0, "two": 0.0}


async def test_evaluator_exception_becomes_skip():
    class Broken(RecallAtK):
        def compute(self, ranked, relevant):
            raise ZeroDivisionError("bug")

    traces = [make_trace(retrieval_span([{"id": "d1"}], **{TRACE_CASE_ID_ATTR: "one"}))]
    suite = Suite(dataset=dataset(), evaluators=[Broken(1)])
    results = await score_traces(suite, traces)
    one = next(r for r in results.results if r.case_id == "one")
    [score] = one.scores
    assert score.skipped
    assert "ZeroDivisionError" in (score.reason or "")


# --- judge cache & ensemble ---


class CountingJudge:
    name = "fake:counting"

    def __init__(self, completion='{"score": 3, "reasoning": "ok"}'):
        self.calls = 0
        self.completion = completion

    async def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return self.completion


async def test_cached_judge_hits_disk(tmp_path):
    inner = CountingJudge()
    judge = CachedJudge(inner, cache_dir=str(tmp_path))
    first = await judge.complete("sys", "user")
    second = await judge.complete("sys", "user")
    assert first == second
    assert inner.calls == 1
    assert await judge.complete("sys", "different") != ""
    assert inner.calls == 2


async def test_ensemble_reports_median():
    class VaryingJudge:
        name = "fake:varying"
        scores = iter([4, 2, 5])

        async def complete(self, system: str, user: str) -> str:
            return json.dumps({"score": next(self.scores), "reasoning": "r"})

    verdict = parse_verdict(await EnsembleJudge(VaryingJudge(), n=3).complete("s", "u"))
    assert verdict.score == 4  # median of {2, 4, 5}
    assert sorted(verdict.extras["samples"]) == [2, 4, 5]


# --- report & CLI ---


async def test_report_renders_selfcontained_html():
    suite = Suite(dataset=dataset(), task=echo_task, evaluators=[RecallAtK(1), MRR()])
    results = await run_suite(suite)
    html = render_report(results)
    assert "<!doctype html>" in html
    assert "recall@1" in html
    assert "http" not in html.split("footer")[0].split("href")[0]  # no external resources
    assert "prefers-color-scheme" in html


def test_cli_init_run_gate_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["init", "evals"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        app, ["run", "evals/suite.py", "-o", "results.json", "--report", "report.html"]
    )
    assert result.exit_code == 0, result.output
    results = ResultSet.load("results.json")
    assert results.metrics  # scored something

    # identical results -> gate passes
    result = runner.invoke(
        app,
        ["gate", "results.json", "--baseline", "results.json", "--config", "evals/gate.toml"],
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(app, ["report", "results.json", "-o", "again.html"])
    assert result.exit_code == 0, result.output


def test_cli_gate_blocks_regression(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from spanscore.evaluators.base import Score
    from spanscore.results import CaseResult

    def rs(value: float) -> ResultSet:
        return ResultSet(
            dataset="d",
            results=[
                CaseResult(case_id=f"c{i}", scores=[Score(metric="mrr", value=value)])
                for i in range(40)
            ],
        )

    rs(0.9).save("base.json")
    rs(0.5).save("cand.json")
    result = runner.invoke(app, ["gate", "cand.json", "--baseline", "base.json"])
    assert result.exit_code == 1
    assert "block" in result.output
