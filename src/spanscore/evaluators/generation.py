"""Generation evaluators.

``Faithfulness`` and ``AnswerCorrectness`` are judge-backed and therefore
report mean ± CI at the suite level, never a bare number. ``CitationCoverage``
is deterministic. All three read the answer from the trace's final LLM span
(``gen_ai.completion``) and the context from its retrieval span, so they work
identically in task mode and on ingested production traces.
"""

from __future__ import annotations

import re

from spanscore.cases import Case
from spanscore.evaluators.base import Evaluator, Score
from spanscore.judge import rubrics
from spanscore.judge.client import Judge, JudgeParseError, parse_verdict
from spanscore.trace.model import Trace


class Faithfulness(Evaluator):
    """Fraction of the answer's atomic claims supported by the retrieved context.

    Judge-backed (single call: claim decomposition and verification in one
    structured verdict). Score in [0, 1].

    When this metric lies to you: a vacuous answer ("please check the policy")
    makes no claims and scores 1.0 — read it next to answer_correctness.
    """

    metric = "faithfulness"

    def __init__(self, judge: Judge):
        self.judge = judge

    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        answer = trace.final_output
        if not answer:
            return self.skip("trace has no final LLM completion")
        span = trace.first_retrieval()
        if span is None:
            return self.skip("trace has no retrieval span")
        context = "\n\n".join(
            f"[{doc.id}] {doc.content}" for doc in span.retrieved_documents if doc.content
        )
        if not context:
            return self.skip("retrieved documents carry no content")
        prompt = rubrics.FAITHFULNESS.format(context=context, answer=answer)
        try:
            verdict = parse_verdict(await self.judge.complete(rubrics.SYSTEM, prompt))
        except JudgeParseError as exc:
            return self.skip(f"judge output unparseable: {exc}")
        value = min(max(verdict.score, 0.0), 1.0)
        return [self.score(value, reason=verdict.reasoning or None, **verdict.extras)]


class AnswerCorrectness(Evaluator):
    """Judge-scored correctness against the reference answer, anchored 1-5.

    Reported normalized to [0, 1] via (score - 1) / 4 so the gate and report
    can treat all metrics uniformly; the raw 1-5 level is kept in details.
    """

    metric = "answer_correctness"

    def __init__(self, judge: Judge):
        self.judge = judge

    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        if not case.query or not case.reference_answer:
            return self.skip("case has no query or reference_answer")
        answer = trace.final_output
        if not answer:
            return self.skip("trace has no final LLM completion")
        prompt = rubrics.ANSWER_CORRECTNESS.format(
            question=case.query, reference=case.reference_answer, candidate=answer
        )
        try:
            verdict = parse_verdict(await self.judge.complete(rubrics.SYSTEM, prompt))
        except JudgeParseError as exc:
            return self.skip(f"judge output unparseable: {exc}")
        level = min(max(verdict.score, 1.0), 5.0)
        return [self.score((level - 1) / 4, reason=verdict.reasoning or None, rubric_level=level)]


class CitationCoverage(Evaluator):
    """Fraction of answer sentences carrying a resolvable citation.

    Deterministic. A citation is ``[doc_id]``; it resolves when ``doc_id``
    matches a document actually returned by the trace's retrieval span.
    Sentences shorter than ``min_words`` (greetings, "Yes.") are exempt.
    """

    metric = "citation_coverage"
    _citation = re.compile(r"\[([^\[\]]+)\]")
    _sentence_end = re.compile(r"(?<=[.!?])\s+")

    def __init__(self, min_words: int = 4):
        self.min_words = min_words

    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        answer = trace.final_output
        if not answer:
            return self.skip("trace has no final LLM completion")
        span = trace.first_retrieval()
        retrieved_ids = {doc.id for doc in span.retrieved_documents} if span is not None else set()
        sentences = [
            s for s in self._sentence_end.split(answer.strip()) if len(s.split()) >= self.min_words
        ]
        if not sentences:
            return self.skip("answer has no sentences above the length threshold")
        cited = sum(
            1
            for sentence in sentences
            if any(ref in retrieved_ids for ref in self._citation.findall(sentence))
        )
        return [self.score(cited / len(sentences), sentences=len(sentences), cited=cited)]
