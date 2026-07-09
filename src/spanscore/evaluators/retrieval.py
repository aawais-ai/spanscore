"""Retrieval evaluators — deterministic, no LLM required.

All metrics read the trace's first retrieval span and score the ranked
document ids against ``case.relevant_doc_ids``. They are bit-reproducible.

When these metrics lie to you:

* With a tiny corpus, ``recall@k`` saturates — if there are 5 documents and
  k=5, recall is 1.0 by construction. Check ``candidates`` in the details.
* nDCG with binary relevance and one gold document degenerates to
  1/log2(rank+1); prefer MRR there.
"""

from __future__ import annotations

import math

from spanscore.cases import Case
from spanscore.evaluators.base import Evaluator, Score
from spanscore.trace.model import Trace


class _RankedRetrievalEvaluator(Evaluator):
    """Shared plumbing: pull ranked ids and gold ids, delegate to `compute`."""

    def __init__(self, k: int | None = None):
        self.k = k

    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        if not case.relevant_doc_ids:
            return self.skip("case has no relevant_doc_ids")
        span = trace.first_retrieval()
        if span is None:
            return self.skip("trace has no retrieval span")
        ranked = [doc.id for doc in span.retrieved_documents]
        if not ranked:
            return self.skip("retrieval span has no documents")
        value = self.compute(ranked, set(case.relevant_doc_ids))
        return [self.score(value, retrieved=len(ranked), gold=len(case.relevant_doc_ids))]

    def compute(self, ranked: list[str], relevant: set[str]) -> float:
        raise NotImplementedError


class RecallAtK(_RankedRetrievalEvaluator):
    """recall@k = |top-k ∩ relevant| / |relevant|."""

    def __init__(self, k: int):
        super().__init__(k)
        self.metric = f"recall@{k}"

    def compute(self, ranked: list[str], relevant: set[str]) -> float:
        hits = len(set(ranked[: self.k]) & relevant)
        return hits / len(relevant)


class PrecisionAtK(_RankedRetrievalEvaluator):
    """precision@k = |top-k ∩ relevant| / k.

    Uses k as the denominator even when fewer than k documents were returned:
    returning fewer results is not rewarded.
    """

    def __init__(self, k: int):
        super().__init__(k)
        self.metric = f"precision@{k}"

    def compute(self, ranked: list[str], relevant: set[str]) -> float:
        assert self.k is not None
        hits = len(set(ranked[: self.k]) & relevant)
        return hits / self.k


class MRR(_RankedRetrievalEvaluator):
    """Mean reciprocal rank: 1/rank of the first relevant document, else 0."""

    metric = "mrr"

    def __init__(self) -> None:
        super().__init__(k=None)

    def compute(self, ranked: list[str], relevant: set[str]) -> float:
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in relevant:
                return 1.0 / rank
        return 0.0


class NDCGAtK(_RankedRetrievalEvaluator):
    """nDCG@k with binary relevance.

    DCG@k = Σ_{i=1..k} rel_i / log2(i + 1); IDCG places all |relevant|
    documents at the top. Score = DCG / IDCG.
    """

    def __init__(self, k: int):
        super().__init__(k)
        self.metric = f"ndcg@{k}"

    def compute(self, ranked: list[str], relevant: set[str]) -> float:
        assert self.k is not None
        dcg = sum(
            1.0 / math.log2(i + 1)
            for i, doc_id in enumerate(ranked[: self.k], start=1)
            if doc_id in relevant
        )
        ideal_hits = min(len(relevant), self.k)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
        return dcg / idcg if idcg > 0 else 0.0


class ContextSufficiency(Evaluator):
    """Do the retrieved chunks contain the reference answer's key facts?

    Deterministic proxy for "could a perfect generator answer from this
    context": the fraction of gold fact strings (``case.metadata['gold_facts']``,
    falling back to the reference answer as a single fact) found in the
    concatenated retrieved content, after case- and whitespace-folding.

    When this metric lies to you: it is string containment, so paraphrased
    context scores 0 for a fact that is semantically present. Treat it as a
    lower bound and keep gold facts short and literal.
    """

    metric = "context_sufficiency"

    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        facts: list[str] = case.metadata.get("gold_facts") or (
            [case.reference_answer] if case.reference_answer else []
        )
        if not facts:
            return self.skip("case has no gold_facts or reference_answer")
        span = trace.first_retrieval()
        if span is None:
            return self.skip("trace has no retrieval span")
        context = _fold(" ".join(doc.content or "" for doc in span.retrieved_documents))
        if not context.strip():
            return self.skip("retrieved documents carry no content")
        found = sum(1 for fact in facts if _fold(fact) in context)
        return [self.score(found / len(facts), facts=len(facts), found=found)]


def _fold(text: str) -> str:
    return " ".join(text.lower().split())
