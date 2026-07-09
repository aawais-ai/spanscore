# enterprise-rag measurement

The experiment behind the blog post *"I measured my RAG system before
believing it"* — a baseline vs. improved retrieval pipeline over a 16-document
insurance corpus, scored entirely by spanscore in trace mode.

## Contents

- `corpus/` — 16 markdown policy documents with deliberately confusable facts
  (four different deductibles, five different "X days" periods). Constructed
  as a benchmark: written for this experiment, every gold case verified
  against it programmatically.
- `gold.jsonl` — 60 query → relevant-docs → reference-answer cases with
  `gold_facts` for context sufficiency. Generation is checked by script:
  a case only lands here if its facts are literal substrings of its documents.
- `experiment.py` — the two pipelines (v1: fixed-size chunks + BM25;
  v2: heading-aware chunks + BM25/embedding RRF), generation with gpt-4o-mini,
  traces recorded with spanscore.
- `traces-v1.json`, `traces-v2.json` — the recorded traces. **Committed on
  purpose**: anyone can re-score without any API key.
- `suite.py` — evaluators; judge calls are served from `judge-cache/`.
- `labels-v1.csv` — human labels for the 60 v1 answers on the same anchored
  rubric the judge uses; `review-v1.json` is the review sheet they were made
  from.
- `results-v*.json`, `report.html` — scored output.

## Reproduce (no API key needed)

```bash
uv run spanscore score evals/enterprise-rag/suite.py evals/enterprise-rag/traces-v2.json -o results-v2.json
uv run spanscore gate results-v2.json --baseline evals/enterprise-rag/results-v1.json --config evals/enterprise-rag/gate.toml
uv run spanscore calibrate evals/enterprise-rag/results-v1.json evals/enterprise-rag/labels-v1.csv
```

Regenerating the traces themselves (`experiment.py`) needs `OPENAI_API_KEY`;
a full cold run costs about $0.05 in API usage.
