"""Generation evaluators: deterministic citation coverage, judge-backed metrics
tested against a scripted fake judge."""

import json

import pytest

from spanscore.cases import Case
from spanscore.evaluators.generation import AnswerCorrectness, CitationCoverage, Faithfulness
from tests.conftest import llm_span, make_trace, retrieval_span


class FakeJudge:
    """Returns a scripted completion; records the prompts it saw."""

    name = "fake:judge"

    def __init__(self, completion: str):
        self.completion = completion
        self.prompts: list[str] = []

    async def complete(self, system: str, user: str) -> str:
        self.prompts.append(user)
        return self.completion


DOCS = [{"id": "doc-a", "content": "Claims must be filed within 30 days."}]


def rag_trace(answer: str):
    return make_trace(retrieval_span(DOCS), llm_span(answer, start=2_000_000, end=3_000_000))


async def test_faithfulness_uses_judge_fraction():
    verdict = {"claims": 4, "unsupported": 1, "score": 0.75, "reasoning": "one unsupported"}
    judge = FakeJudge(json.dumps(verdict))
    [score] = await Faithfulness(judge).evaluate(Case(id="c"), rag_trace("some answer"))
    assert score.value == 0.75
    assert score.details["claims"] == 4
    assert "doc-a" in judge.prompts[0]  # context made it into the prompt


async def test_faithfulness_skips_on_unparseable_judge():
    [score] = await Faithfulness(FakeJudge("I refuse")).evaluate(Case(id="c"), rag_trace("a"))
    assert score.skipped
    assert "unparseable" in (score.reason or "")


async def test_answer_correctness_normalizes_anchored_scale():
    judge = FakeJudge(json.dumps({"score": 4, "reasoning": "minor gap"}))
    c = Case(id="c", query="q?", reference_answer="30 days")
    [score] = await AnswerCorrectness(judge).evaluate(c, rag_trace("within 30 days"))
    assert score.value == pytest.approx(0.75)  # (4 - 1) / 4
    assert score.details["rubric_level"] == 4


async def test_answer_correctness_skips_without_reference():
    [score] = await AnswerCorrectness(FakeJudge("{}")).evaluate(
        Case(id="c", query="q?"), rag_trace("answer")
    )
    assert score.skipped


async def test_citation_coverage_counts_resolvable_citations():
    answer = (
        "Claims must be filed within 30 days [doc-a]. "
        "Payouts arrive within 5 business days [doc-x]. "
        "This sentence has no citation at all."
    )
    [score] = await CitationCoverage().evaluate(Case(id="c"), rag_trace(answer))
    # 3 sentences; only [doc-a] resolves to a retrieved doc -> 1/3
    assert score.value == pytest.approx(1 / 3)
    assert score.details == {"sentences": 3, "cited": 1}


async def test_citation_coverage_exempts_short_sentences():
    answer = "Yes. Claims must be filed within 30 days [doc-a]."
    [score] = await CitationCoverage().evaluate(Case(id="c"), rag_trace(answer))
    assert score.value == 1.0


async def test_citation_coverage_skips_without_completion():
    trace = make_trace(retrieval_span(DOCS))
    [score] = await CitationCoverage().evaluate(Case(id="c"), trace)
    assert score.skipped
