"""Trace-mode suite for the enterprise-rag measurement.

Scores traces produced by ``experiment.py``:

    uv run --extra openai spanscore score evals/enterprise-rag/suite.py \
        evals/enterprise-rag/traces-v1.json -o evals/enterprise-rag/results-v1.json

Judge calls go through a committed disk cache, so re-scoring the committed
traces needs no API key.
"""

from pathlib import Path

from spanscore import Budgets, Dataset, Suite
from spanscore.evaluators import (
    MRR,
    AnswerCorrectness,
    BudgetCompliance,
    CitationCoverage,
    ContextSufficiency,
    Faithfulness,
    RecallAtK,
)
from spanscore.judge import CachedJudge, OpenAIJudge

HERE = Path(__file__).parent

judge = CachedJudge(OpenAIJudge("gpt-4o-mini"), cache_dir=str(HERE / "judge-cache"))

suite = Suite(
    dataset=Dataset.from_jsonl(HERE / "gold.jsonl", name="enterprise-rag-gold"),
    evaluators=[
        RecallAtK(1),
        RecallAtK(3),
        RecallAtK(5),
        MRR(),
        ContextSufficiency(),
        Faithfulness(judge),
        AnswerCorrectness(judge),
        CitationCoverage(),
        BudgetCompliance(default=Budgets(max_total_tokens=1500, max_cost_usd=0.001)),
    ],
)
