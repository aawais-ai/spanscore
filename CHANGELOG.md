# Changelog

All notable changes to this project will be documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/) (0.x:
the API may change between minor versions).

## [0.6.0] — 2026-07-09

First public release, built up in milestones:

### Added

- **Trace model & ingestion** — typed OTel GenAI span/trace model; OTLP-JSON
  and flat-JSON ingestion; grouping by trace id; `spanscore.case.id` matching.
- **Task-mode recorder** — dependency-free contextvars tracer with
  GenAI-convention attribute names (`llm_span`, `tool_span`, `retrieval_span`).
- **Retrieval evaluators** — `recall@k`, `precision@k`, `mrr`, `ndcg@k`,
  `context_sufficiency`; all deterministic, all with hand-computed golden tests.
- **Judge infrastructure** — provider-agnostic `Judge` protocol with OpenAI and
  Anthropic adapters, content-addressed disk cache, median-of-n ensembling,
  anchored rubrics.
- **Generation evaluators** — `faithfulness` (claim decomposition),
  `answer_correctness` (anchored 1–5), `citation_coverage` (deterministic).
- **Trajectory evaluators** — `tool_selection` (set-F1 / sequence),
  `tool_args_correctness`, `trajectory_efficiency` with loop detection,
  `goal_drift`, `error_recovery`, and `budget_compliance`
  (tokens / latency / calls / cost ceilings).
- **Judge calibration** — weighted Cohen's κ (refused below 30 labels),
  Kendall's τ-b, confusion matrix, per-level bias, verbosity-bias diagnostic.
- **Statistical gate** — paired-bootstrap CI on metric deltas; blocks only
  significant *and* practically large regressions; `gate.toml` config.
- **Report** — single-file HTML: scorecard with bootstrap CIs and histograms,
  gate diff view, per-case drill-down with pure-CSS trace waterfalls.
- **CLI** — `run`, `score`, `gate`, `calibrate`, `report`, `init`.
