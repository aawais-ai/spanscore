"""Golden-file tests for retrieval metrics — every expected value hand-computed."""

import math

import pytest

from spanscore.cases import Case
from spanscore.evaluators.retrieval import MRR, ContextSufficiency, NDCGAtK, PrecisionAtK, RecallAtK
from tests.conftest import make_trace, retrieval_span


def case(relevant: list[str], **kw) -> Case:
    return Case(id="c1", query="q", relevant_doc_ids=relevant, **kw)


async def evaluate(evaluator, relevant, docs):
    trace = make_trace(retrieval_span(docs))
    [score] = await evaluator.evaluate(case(relevant), trace)
    return score


# Ranking under test: [doc-b, doc-a, doc-c, doc-d]


async def test_recall_at_2(ranked_docs):
    # relevant {a, c, x}: top-2 = {b, a} -> hits {a} -> 1/3
    score = await evaluate(RecallAtK(2), ["doc-a", "doc-c", "doc-x"], ranked_docs)
    assert score.value == pytest.approx(1 / 3)


async def test_recall_at_k_full(ranked_docs):
    score = await evaluate(RecallAtK(4), ["doc-a", "doc-c"], ranked_docs)
    assert score.value == 1.0


async def test_precision_at_2(ranked_docs):
    # top-2 = {b, a}, relevant {a, c, x} -> 1/2
    score = await evaluate(PrecisionAtK(2), ["doc-a", "doc-c", "doc-x"], ranked_docs)
    assert score.value == 0.5


async def test_precision_penalizes_short_result_lists():
    # only 1 doc returned but k=5: 1 hit / 5, not 1/1
    docs = [{"id": "doc-a"}]
    score = await evaluate(PrecisionAtK(5), ["doc-a"], docs)
    assert score.value == pytest.approx(0.2)


async def test_mrr_first_relevant_at_rank_2(ranked_docs):
    score = await evaluate(MRR(), ["doc-a"], ranked_docs)
    assert score.value == 0.5


async def test_mrr_no_relevant_found(ranked_docs):
    score = await evaluate(MRR(), ["doc-z"], ranked_docs)
    assert score.value == 0.0


async def test_ndcg_at_3(ranked_docs):
    # relevant {a, c}; a at rank 2, c at rank 3.
    # DCG = 1/log2(3) + 1/log2(4); IDCG = 1/log2(2) + 1/log2(3)
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    score = await evaluate(NDCGAtK(3), ["doc-a", "doc-c"], ranked_docs)
    assert score.value == pytest.approx(expected)


async def test_ndcg_perfect_ranking():
    docs = [{"id": "doc-a"}, {"id": "doc-c"}, {"id": "doc-b"}]
    score = await evaluate(NDCGAtK(3), ["doc-a", "doc-c"], docs)
    assert score.value == 1.0


async def test_skips_without_gold(ranked_docs):
    trace = make_trace(retrieval_span(ranked_docs))
    [score] = await RecallAtK(2).evaluate(Case(id="c1"), trace)
    assert score.skipped
    assert "relevant_doc_ids" in (score.reason or "")


async def test_skips_without_retrieval_span():
    [score] = await RecallAtK(2).evaluate(case(["doc-a"]), make_trace())
    assert score.skipped


async def test_context_sufficiency_counts_found_facts(ranked_docs):
    c = Case(
        id="c1",
        reference_answer="unused",
        relevant_doc_ids=["doc-a"],
        metadata={"gold_facts": ["The answer is 42", "not present anywhere"]},
    )
    trace = make_trace(retrieval_span(ranked_docs))
    [score] = await ContextSufficiency().evaluate(c, trace)
    assert score.value == 0.5  # 1 of 2 facts found, case-insensitively


async def test_context_sufficiency_falls_back_to_reference_answer(ranked_docs):
    c = Case(id="c1", reference_answer="the ANSWER is 42")
    trace = make_trace(retrieval_span(ranked_docs))
    [score] = await ContextSufficiency().evaluate(c, trace)
    assert score.value == 1.0
