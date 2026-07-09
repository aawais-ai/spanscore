# spanscore

[![ci](https://github.com/aawais-ai/spanscore/actions/workflows/ci.yml/badge.svg)](https://github.com/aawais-ai/spanscore/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)

**Score AI agents and RAG pipelines from their OpenTelemetry traces.**

Retrieval metrics, trajectory/tool-call evaluation, calibrated LLM-as-judge, a
statistical CI regression gate, and a self-contained HTML report — all computed
from GenAI-convention spans, so the same evaluators run offline in CI and on
traces exported from production, whatever framework produced them.

**The trace is the interface.** If your system emits OpenTelemetry GenAI spans
(LangGraph, Pydantic AI, OpenAI Agents SDK, raw SDK calls through an OTel
instrumentor, …), spanscore can score it without ever importing your code.

```
pip install spanscore            # core: deterministic metrics, gate, report
pip install "spanscore[openai]"  # + LLM-judge metrics via OpenAI
```

## Why another eval tool?

Most eval stacks score the **final answer**. By 2026 the interesting failures
live in the **trajectory**: the agent that calls the right tools in the wrong
order, retries itself into a loop, or burns 40k tokens to answer a yes/no
question. And almost every stack uses an **LLM judge that nobody has measured**
— scores get compared across runs as if they were load cells, when nobody
knows whether the judge even agrees with a human.

spanscore is deliberately the *CI-gate half* of evaluation, done carefully:

- **Trajectory metrics from spans** — tool selection, argument correctness,
  step efficiency with loop detection, goal drift, error recovery, and
  cost/latency/token budgets as first-class assertions, all read from
  `gen_ai.*` span attributes.
- **A judge you can calibrate** — `spanscore calibrate` compares judge scores
  with your human labels: weighted Cohen's κ, Kendall's τ-b, confusion matrix,
  per-level bias, and a verbosity-bias diagnostic. It refuses to report κ on
  fewer than 30 labels — better no number than a false one.
- **A gate that doesn't flap** — regressions block CI only when the
  paired-bootstrap CI on the delta excludes zero *and* the delta is beyond
  your practical threshold. Judge noise produces warnings, not red builds.
- **Honest numbers by construction** — deterministic metrics are
  bit-reproducible; judge metrics always report mean ± bootstrap CI; judge
  calls are content-hash cached on disk, so re-runs are free and CI can run
  from a committed cache without an API key.

### Non-goals

Scoping is a feature. spanscore is **not**:

- an observability platform — no server, no database, no UI beyond a static
  `report.html`;
- a prompt-management or red-teaming tool;
- another agent framework.

## Sixty seconds

```bash
spanscore init          # scaffold a runnable example suite (no API key needed)
spanscore run evals/suite.py --report report.html
```

A suite is a plain Python file:

```python
from spanscore import Case, Dataset, Suite
from spanscore.evaluators import MRR, Faithfulness, RecallAtK, ToolSelection
from spanscore.judge import CachedJudge, OpenAIJudge

judge = CachedJudge(OpenAIJudge("gpt-4o-mini"))

suite = Suite(
    dataset=Dataset.from_jsonl("gold.jsonl"),
    evaluators=[
        RecallAtK(5), MRR(),
        Faithfulness(judge),
        ToolSelection(mode="set"),
    ],
)
```

**Trace mode** — score traces you already have, no code execution:

```bash
spanscore score evals/suite.py traces/*.json -o results.json
```

**Gate a PR against the main-branch baseline:**

```bash
spanscore gate results.json --baseline main-results.json --config gate.toml
# exit 1 only on a statistically significant AND practically large regression
```

**Measure your judge:**

```bash
spanscore calibrate results.json labels.csv --metric answer_correctness
```

## The evaluator catalog

| Metric | Kind | Needs |
| --- | --- | --- |
| `recall@k`, `precision@k`, `mrr`, `ndcg@k` | deterministic | retrieval span + gold doc ids |
| `context_sufficiency` | deterministic | retrieval span + gold facts |
| `faithfulness` | judge | retrieval span + final completion |
| `answer_correctness` | judge (anchored 1–5) | reference answer |
| `citation_coverage` | deterministic | final completion |
| `tool_selection` | deterministic (set F1 / sequence) | expected tools |
| `tool_args_correctness` | deterministic | expected args |
| `trajectory_efficiency` | deterministic + loop detection | reference length |
| `goal_drift` | judge (anchored 1–5) | query + tool spans |
| `error_recovery` | deterministic | failed tool spans |
| `budget_compliance` | deterministic | budgets on case/suite |

Every judge-backed metric reports **mean ± 95% bootstrap CI** at the suite
level. Every evaluator's docstring states the metric's formal definition and —
important — *when the metric lies to you*.

## The attribute contract

spanscore reads the [OTel GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/):
`gen_ai.operation.name`, `gen_ai.usage.{input,output}_tokens`,
`gen_ai.tool.name`, `gen_ai.tool.call.arguments`, `gen_ai.completion`.
Retrieval has no finalized convention yet, so spanscore documents its own two
attributes (aligned with OpenInference naming):

- `retrieval.query` — the query string
- `retrieval.documents` — JSON list of `{"id", "score", "content"}`

Traces are matched to gold cases via a `spanscore.case.id` span attribute
(fallback: dataset order). Ingestion accepts standard OTLP-JSON exports or a
flat JSON list of spans.

## CI in one job

```yaml
- run: uv run spanscore score evals/suite.py traces/*.json -o results.json
- run: uv run spanscore gate results.json --baseline baselines/main.json --config gate.toml
```

Judge metrics run from the committed judge cache — no secret required until
you change prompts or cases, at which point only the new calls hit the API.

## Determinism policy

- Deterministic metrics are bit-reproducible. Bootstrap resampling uses a
  fixed seed by default, so gate verdicts are reproducible for identical inputs.
- Judge metrics are cached by content hash `(model, system prompt, user prompt)`;
  a cache hit is bit-identical to the original call.
- Judge cost is documented honestly: ~120 case suite with faithfulness +
  correctness on `gpt-4o-mini` ≈ $0.05 cold, $0.00 warm.

## Status

`0.x` — the API may move. Dogfooded on a fully reproducible RAG measurement
(committed traces, judge cache, and human labels in [`evals/enterprise-rag/`](evals/enterprise-rag));
the write-up, including calibrating the judge against human labels:
[*I measured my RAG system before believing it*](https://a-awais.com/writing/measure-rag-before-believing-it).
Trajectory dogfooding on [sales-research-agent](https://github.com/aawais-ai/sales-research-agent)
is next.

## License

MIT
