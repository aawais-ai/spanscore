# Contributing

Thanks for looking! Issues and PRs are welcome — small, focused changes land
fastest.

## Setup

```bash
git clone https://github.com/aawais-ai/spanscore
cd spanscore
uv sync          # Python 3.11+ managed by uv
uv run pytest
```

## Before you open a PR

```bash
uv run ruff format .
uv run ruff check .
uv run mypy
uv run pytest --cov
```

CI runs the same commands plus the self-eval gate (`spanscore` gates its own
example suite on every PR).

## Ground rules for evaluators

New evaluators are the most valuable contribution and have three requirements:

1. **A formal definition in the docstring**, including a *"when this metric
   lies to you"* note — every metric has a failure mode; document it.
2. **A golden-file test** with hand-computed expected values (see
   `tests/test_retrieval.py` for the pattern).
3. **Skip, don't crash** — return `self.skip(reason)` when the case or trace
   lacks what you need. One broken case must not take down a suite.

Judge-backed evaluators must go through the `Judge` protocol and be tested
with a scripted fake judge — tests never call a model API.

## Reporting bugs

A minimal trace file (flat-JSON list of spans) that reproduces the problem
makes retrieval/trajectory bugs almost self-fixing — please attach one.
