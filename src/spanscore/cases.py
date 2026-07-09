"""Datasets and cases.

A :class:`Case` is one evaluated scenario: the input, the gold knowledge an
evaluator may need (relevant document ids, a reference answer, an expected
tool trajectory, budgets), and free-form metadata. A :class:`Dataset` is a
named list of cases, stored as JSONL so gold sets diff cleanly in review.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class Budgets(BaseModel):
    """Per-case ceilings, asserted by the budget evaluators."""

    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    max_latency_ms: float | None = None
    max_llm_calls: int | None = None
    max_cost_usd: float | None = None


class Case(BaseModel):
    """One evaluated scenario. All gold fields are optional; each evaluator
    documents which ones it needs and skips cleanly when they are absent."""

    id: str
    query: str | None = None
    reference_answer: str | None = None
    relevant_doc_ids: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    expected_tool_args: dict[str, dict[str, Any]] = Field(default_factory=dict)
    reference_trajectory_length: int | None = None
    budgets: Budgets | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Dataset(BaseModel):
    """A named collection of cases."""

    name: str = "dataset"
    cases: list[Case] = Field(default_factory=list)

    def __iter__(self) -> Any:
        return iter(self.cases)

    def __len__(self) -> int:
        return len(self.cases)

    def case(self, case_id: str) -> Case:
        for case in self.cases:
            if case.id == case_id:
                return case
        raise KeyError(f"no case with id {case_id!r}")

    @classmethod
    def from_jsonl(cls, path: str | Path, name: str | None = None) -> Dataset:
        path = Path(path)
        cases = [
            Case.model_validate(json.loads(line))
            for line in path.read_text().splitlines()
            if line.strip()
        ]
        return cls(name=name or path.stem, cases=cases)

    def to_jsonl(self, path: str | Path) -> None:
        lines = [case.model_dump_json(exclude_defaults=True) for case in self.cases]
        Path(path).write_text("\n".join(lines) + "\n")
