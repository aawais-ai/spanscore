"""The evaluator catalog."""

from spanscore.evaluators.base import Evaluator, Score
from spanscore.evaluators.budgets import BudgetCompliance
from spanscore.evaluators.generation import AnswerCorrectness, CitationCoverage, Faithfulness
from spanscore.evaluators.retrieval import (
    MRR,
    ContextSufficiency,
    NDCGAtK,
    PrecisionAtK,
    RecallAtK,
)
from spanscore.evaluators.trajectory import (
    ErrorRecovery,
    GoalDrift,
    ToolArgsCorrectness,
    ToolSelection,
    TrajectoryEfficiency,
)

__all__ = [
    "MRR",
    "AnswerCorrectness",
    "BudgetCompliance",
    "CitationCoverage",
    "ContextSufficiency",
    "ErrorRecovery",
    "Evaluator",
    "Faithfulness",
    "GoalDrift",
    "NDCGAtK",
    "PrecisionAtK",
    "RecallAtK",
    "Score",
    "ToolArgsCorrectness",
    "ToolSelection",
    "TrajectoryEfficiency",
]
