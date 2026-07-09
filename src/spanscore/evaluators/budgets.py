"""Budget evaluators — cost, latency, and token ceilings as assertions.

Budgets come from ``case.budgets`` (falling back to suite-level defaults) and
are checked against ``gen_ai.usage.*`` attributes and span timings. The score
is binary per case: 1.0 within budget, 0.0 over — a budget is a contract, not
a gradient.
"""

from __future__ import annotations

from spanscore.cases import Budgets, Case
from spanscore.evaluators.base import Evaluator, Score
from spanscore.trace.model import Trace

#: USD per 1M tokens (input, output). Extend via the ``pricing`` constructor arg.
DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
}


class BudgetCompliance(Evaluator):
    """Checks every ceiling defined on the case (or the suite default)."""

    metric = "budget_compliance"

    def __init__(
        self,
        default: Budgets | None = None,
        pricing: dict[str, tuple[float, float]] | None = None,
    ):
        self.default = default
        self.pricing = {**DEFAULT_PRICING, **(pricing or {})}

    async def evaluate(self, case: Case, trace: Trace) -> list[Score]:
        budgets = case.budgets or self.default
        if budgets is None:
            return self.skip("no budgets on case or suite")
        violations = list(self._violations(budgets, trace))
        if not any(value is not None for value in budgets.model_dump().values()):
            return self.skip("budgets object defines no ceilings")
        return [
            self.score(
                0.0 if violations else 1.0,
                reason="; ".join(violations) or None,
                cost_usd=round(self._cost(trace), 6),
            )
        ]

    def _violations(self, budgets: Budgets, trace: Trace) -> list[str]:
        checks: list[tuple[str, float | None, float]] = [
            ("input_tokens", budgets.max_input_tokens, trace.input_tokens),
            ("output_tokens", budgets.max_output_tokens, trace.output_tokens),
            ("total_tokens", budgets.max_total_tokens, trace.total_tokens),
            ("latency_ms", budgets.max_latency_ms, trace.duration_ms),
            ("llm_calls", budgets.max_llm_calls, len(trace.llm_spans)),
            ("cost_usd", budgets.max_cost_usd, self._cost(trace)),
        ]
        return [
            f"{name} {actual:g} > budget {ceiling:g}"
            for name, ceiling, actual in checks
            if ceiling is not None and actual > ceiling
        ]

    def _cost(self, trace: Trace) -> float:
        total = 0.0
        for span in trace.llm_spans:
            model = str(
                span.attributes.get("gen_ai.response.model")
                or span.attributes.get("gen_ai.request.model")
                or ""
            )
            if model in self.pricing:
                input_rate, output_rate = self.pricing[model]
                total += (span.input_tokens * input_rate + span.output_tokens * output_rate) / 1e6
        return total
