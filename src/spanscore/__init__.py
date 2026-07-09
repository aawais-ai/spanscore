"""spanscore — score AI agents and RAG pipelines from their OpenTelemetry traces."""

from spanscore.cases import Budgets, Case, Dataset
from spanscore.evaluators.base import Evaluator, Score
from spanscore.results import CaseResult, ResultSet
from spanscore.runner import Suite, run_suite, score_traces
from spanscore.trace.ingest import load_traces
from spanscore.trace.model import Span, SpanStatus, Trace
from spanscore.trace.record import TraceBuilder, TraceRecorder

__version__ = "0.6.0"

__all__ = [
    "Budgets",
    "Case",
    "CaseResult",
    "Dataset",
    "Evaluator",
    "ResultSet",
    "Score",
    "Span",
    "SpanStatus",
    "Suite",
    "Trace",
    "TraceBuilder",
    "TraceRecorder",
    "__version__",
    "load_traces",
    "run_suite",
    "score_traces",
]
