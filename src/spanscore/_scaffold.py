"""`spanscore init` scaffold: a runnable example suite with no API key needed."""

from __future__ import annotations

from pathlib import Path

_SUITE = '''\
"""Example spanscore suite: a toy RAG task over an in-memory corpus.

Runs offline — the "retriever" is keyword overlap and the "generator" is a
template, so you can see the whole loop (task -> spans -> scores -> report)
before wiring in your real pipeline or an LLM judge.
"""

from spanscore import Case, Dataset, Suite, TraceBuilder
from spanscore.evaluators import MRR, ContextSufficiency, RecallAtK
from spanscore.trace.model import COMPLETION
from spanscore.runner import TRACE_CASE_ID_ATTR

CORPUS = {
    "doc-returns": "Items can be returned within 30 days of delivery for a full refund.",
    "doc-shipping": "Standard shipping takes 3 to 5 business days within the EU.",
    "doc-warranty": "Electronics carry a 2 year manufacturer warranty.",
}

dataset = Dataset(
    name="example",
    cases=[
        Case(
            id="returns-window",
            query="How long do I have to return an item?",
            reference_answer="Items can be returned within 30 days of delivery.",
            relevant_doc_ids=["doc-returns"],
        ),
        Case(
            id="shipping-time",
            query="How long does shipping take?",
            reference_answer="Standard shipping takes 3 to 5 business days.",
            relevant_doc_ids=["doc-shipping"],
        ),
    ],
)


def retrieve(query: str, k: int = 2) -> list[dict[str, object]]:
    words = set(query.lower().split())
    scored = sorted(
        CORPUS.items(),
        key=lambda item: len(words & set(item[1].lower().split())),
        reverse=True,
    )
    return [{"id": doc_id, "content": text} for doc_id, text in scored[:k]]


async def task(case: Case, trace: TraceBuilder) -> None:
    with trace.span("answer", **{TRACE_CASE_ID_ATTR: case.id}):
        with trace.retrieval_span(query=case.query or "", documents=retrieve(case.query or "")):
            pass
        with trace.llm_span(model="template") as span:
            docs = retrieve(case.query or "", k=1)
            span.set(COMPLETION, str(docs[0]["content"]))


suite = Suite(
    dataset=dataset,
    task=task,
    evaluators=[RecallAtK(2), MRR(), ContextSufficiency()],
)
'''

_GATE = """\
[gate]
alpha = 0.05
resamples = 2000

[metrics."recall@2"]
max_regression = 0.03

[metrics.mrr]
max_regression = 0.03
"""


def write_scaffold(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        directory / "suite.py": _SUITE,
        directory / "gate.toml": _GATE,
    }
    created = []
    for path, content in files.items():
        if path.exists():
            continue
        path.write_text(content)
        created.append(path)
    return created
