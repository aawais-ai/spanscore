"""Offline RAG example — runs with no API key, used by CI's self-eval gate.

A deliberately simple pipeline (token-overlap retrieval + template answers)
over a small handbook corpus. The point is the loop, not the pipeline: task ->
spans -> deterministic scores -> gate. Swap in your retriever and an LLM judge
and the suite shape stays identical.
"""

from spanscore import Case, Dataset, Suite, TraceBuilder
from spanscore.evaluators import MRR, ContextSufficiency, NDCGAtK, RecallAtK
from spanscore.runner import TRACE_CASE_ID_ATTR
from spanscore.trace.model import COMPLETION

CORPUS = {
    "returns": "Items can be returned within 30 days of delivery for a full refund.",
    "shipping-eu": "Standard shipping takes 3 to 5 business days within the EU.",
    "shipping-world": "International shipping takes 7 to 14 business days.",
    "warranty": "Electronics carry a 2 year manufacturer warranty covering defects.",
    "warranty-claim": "Warranty claims require the original receipt and a defect description.",
    "payment": "We accept credit cards, PayPal, and bank transfer at checkout.",
    "cancellation": "Orders can be cancelled free of charge until they are dispatched.",
    "gift-cards": "Gift cards are valid for 3 years from the date of purchase.",
}

dataset = Dataset(
    name="handbook",
    cases=[
        Case(
            id="returns-window",
            query="How many days do I have to return an item after delivery?",
            reference_answer="Items can be returned within 30 days of delivery.",
            relevant_doc_ids=["returns"],
            metadata={"gold_facts": ["within 30 days of delivery"]},
        ),
        Case(
            id="shipping-eu-days",
            query="How long does standard shipping take within the EU?",
            reference_answer="Standard shipping takes 3 to 5 business days in the EU.",
            relevant_doc_ids=["shipping-eu"],
            metadata={"gold_facts": ["3 to 5 business days"]},
        ),
        Case(
            id="shipping-international",
            query="How long does international shipping take?",
            reference_answer="International shipping takes 7 to 14 business days.",
            relevant_doc_ids=["shipping-world"],
            metadata={"gold_facts": ["7 to 14 business days"]},
        ),
        Case(
            id="warranty-length",
            query="How long is the warranty on electronics?",
            reference_answer="Electronics have a 2 year manufacturer warranty.",
            relevant_doc_ids=["warranty"],
            metadata={"gold_facts": ["2 year manufacturer warranty"]},
        ),
        Case(
            id="warranty-claim-requirements",
            query="What do I need to make a warranty claim?",
            reference_answer=(
                "A warranty claim needs the original receipt and a defect description."
            ),
            relevant_doc_ids=["warranty-claim"],
            metadata={"gold_facts": ["original receipt"]},
        ),
        Case(
            id="payment-methods",
            query="Which payment methods are accepted at checkout?",
            reference_answer="Credit cards, PayPal, and bank transfer.",
            relevant_doc_ids=["payment"],
            metadata={"gold_facts": ["credit cards, PayPal, and bank transfer"]},
        ),
        Case(
            id="cancel-order",
            query="Can I cancel my order for free?",
            reference_answer="Yes, orders can be cancelled free of charge until dispatch.",
            relevant_doc_ids=["cancellation"],
            metadata={"gold_facts": ["until they are dispatched"]},
        ),
        Case(
            id="gift-card-validity",
            query="How long are gift cards valid?",
            reference_answer="Gift cards are valid for 3 years from purchase.",
            relevant_doc_ids=["gift-cards"],
            metadata={"gold_facts": ["valid for 3 years"]},
        ),
    ],
)


def retrieve(query: str, k: int = 3) -> list[dict[str, object]]:
    """Token-overlap ranking — the baseline any real retriever must beat."""
    words = set(query.lower().split())
    ranked = sorted(
        CORPUS.items(),
        key=lambda item: len(words & set(item[1].lower().split())),
        reverse=True,
    )
    return [{"id": doc_id, "content": text} for doc_id, text in ranked[:k]]


async def task(case: Case, trace: TraceBuilder) -> None:
    with trace.span("rag", **{TRACE_CASE_ID_ATTR: case.id}):
        docs = retrieve(case.query or "")
        with trace.retrieval_span(query=case.query or "", documents=docs):
            pass
        with trace.llm_span(model="template") as span:
            span.set(COMPLETION, str(docs[0]["content"]))


suite = Suite(
    dataset=dataset,
    task=task,
    evaluators=[RecallAtK(3), NDCGAtK(3), MRR(), ContextSufficiency()],
)
