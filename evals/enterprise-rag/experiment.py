"""The measurement behind the blog post: baseline vs. improved retrieval.

Two real pipelines over the same corpus and gold set, traced with spanscore's
recorder and scored in trace mode:

* **v1-naive**  — fixed-size character chunks + BM25.
* **v2-hybrid** — heading-aware chunks + BM25/embedding fusion
  (``text-embedding-3-small``, reciprocal rank fusion).

Both generate answers with ``gpt-4o-mini`` from their own retrieved context.
Requires ``OPENAI_API_KEY``; embeddings are cached to ``.cache/`` so re-runs
are free. Produces ``traces-v1.json`` and ``traces-v2.json`` — commit those,
and anyone can re-score with ``spanscore score`` and no API key.

Run:  uv run --extra openai python evals/enterprise-rag/experiment.py
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from openai import AsyncOpenAI

from spanscore import Case, Dataset, TraceRecorder
from spanscore.runner import TRACE_CASE_ID_ATTR
from spanscore.trace.model import COMPLETION, INPUT_TOKENS, OUTPUT_TOKENS

HERE = Path(__file__).parent
GENERATOR_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
TOP_K = 5


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str  # parent document name — the unit gold relevance is defined on
    text: str


# --- chunking -----------------------------------------------------------------


def naive_chunks(corpus: dict[str, str], size: int = 280) -> list[Chunk]:
    """v1: fixed-size windows over raw text, blind to structure."""
    chunks = []
    for doc, text in corpus.items():
        flat = " ".join(text.split())
        for i, start in enumerate(range(0, len(flat), size)):
            chunks.append(Chunk(id=f"{doc}#w{i}", doc=doc, text=flat[start : start + size]))
    return chunks


def heading_chunks(corpus: dict[str, str]) -> list[Chunk]:
    """v2: one chunk per markdown section, title and heading kept as context."""
    chunks = []
    for doc, text in corpus.items():
        title_match = re.search(r"^# (.+)$", text, flags=re.MULTILINE)
        title = title_match.group(1) if title_match else doc
        sections = re.split(r"^## ", text, flags=re.MULTILINE)[1:]
        for i, section in enumerate(sections):
            heading, _, body = section.partition("\n")
            content = f"{title} — {heading}\n{' '.join(body.split())}"
            chunks.append(Chunk(id=f"{doc}#s{i}", doc=doc, text=content))
    return chunks


# --- retrieval ----------------------------------------------------------------

_token_re = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _token_re.findall(text.lower())


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75) — the classic lexical baseline."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [tokenize(c.text) for c in chunks]
        self.avg_len = sum(len(d) for d in self.docs) / len(self.docs)
        self.freqs = [Counter(d) for d in self.docs]
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        out = []
        for freq, doc in zip(self.freqs, self.docs, strict=True):
            score = 0.0
            for term in tokenize(query):
                if term not in freq:
                    continue
                tf = freq[term]
                norm = (
                    tf
                    * (self.k1 + 1)
                    / (tf + self.k1 * (1 - self.b + self.b * len(doc) / self.avg_len))
                )
                score += self.idf.get(term, 0.0) * norm
            out.append(score)
        return out

    def rank(self, query: str) -> list[int]:
        scores = self.scores(query)
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


class EmbeddingIndex:
    """Cosine ranking over cached OpenAI embeddings."""

    def __init__(self, client: AsyncOpenAI, cache_path: Path):
        self.client = client
        self.cache_path = cache_path
        self.cache: dict[str, list[float]] = (
            json.loads(cache_path.read_text()) if cache_path.exists() else {}
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in texts if t not in self.cache]
        for batch_start in range(0, len(missing), 128):
            batch = missing[batch_start : batch_start + 128]
            response = await self.client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
            for text, item in zip(batch, response.data, strict=True):
                self.cache[text] = item.embedding
        if missing:
            self.cache_path.parent.mkdir(exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache))
        return [self.cache[t] for t in texts]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion over index rankings."""
    scores: Counter[int] = Counter()
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] += 1.0 / (k + rank)
    return [idx for idx, _ in scores.most_common()]


# --- pipelines ----------------------------------------------------------------


class NaiveBM25Pipeline:
    """v1: what the first version of enterprise-rag effectively did."""

    name = "v1-naive-bm25"

    def __init__(self, corpus: dict[str, str]):
        self.chunks = naive_chunks(corpus)
        self.bm25 = BM25(self.chunks)

    async def retrieve(self, query: str) -> list[Chunk]:
        return [self.chunks[i] for i in self.bm25.rank(query)[:TOP_K]]


class HybridPipeline:
    """v2: heading-aware chunking + BM25/embedding fusion."""

    name = "v2-heading-hybrid"

    def __init__(self, corpus: dict[str, str], index: EmbeddingIndex):
        self.chunks = heading_chunks(corpus)
        self.bm25 = BM25(self.chunks)
        self.index = index
        self.chunk_vectors: list[list[float]] = []

    async def prepare(self) -> None:
        self.chunk_vectors = await self.index.embed([c.text for c in self.chunks])

    async def retrieve(self, query: str) -> list[Chunk]:
        [query_vector] = await self.index.embed([query])
        sims = [cosine(query_vector, v) for v in self.chunk_vectors]
        dense = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)
        fused = rrf([self.bm25.rank(query), dense])
        return [self.chunks[i] for i in fused[:TOP_K]]


# --- generation and tracing ----------------------------------------------------

ANSWER_SYSTEM = (
    "Answer the question using ONLY the provided context. Cite the source id "
    "in square brackets after each factual sentence, e.g. [claims-filing.md]. "
    "If the context does not contain the answer, say so. Be concise: 1-3 sentences."
)


async def answer(client: AsyncOpenAI, query: str, chunks: list[Chunk]) -> tuple[str, int, int]:
    context = "\n\n".join(f"[{c.doc}] {c.text}" for c in chunks)
    response = await client.chat.completions.create(
        model=GENERATOR_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
    )
    usage = response.usage
    return (
        response.choices[0].message.content or "",
        usage.prompt_tokens if usage else 0,
        usage.completion_tokens if usage else 0,
    )


async def run_pipeline(pipeline, dataset: Dataset, client: AsyncOpenAI, out: Path) -> None:
    recorder = TraceRecorder()
    spans = []
    semaphore = asyncio.Semaphore(8)

    async def one(case: Case) -> list:
        async with semaphore:
            with recorder.trace() as t, t.span(f"rag {case.id}", **{TRACE_CASE_ID_ATTR: case.id}):
                chunks = await pipeline.retrieve(case.query or "")
                documents = [{"id": c.doc, "content": c.text} for c in chunks]
                with t.retrieval_span(query=case.query or "", documents=documents):
                    pass
                completion, tokens_in, tokens_out = await answer(client, case.query or "", chunks)
                with t.llm_span(model=GENERATOR_MODEL) as span:
                    span.set(COMPLETION, completion)
                    span.set(INPUT_TOKENS, tokens_in)
                    span.set(OUTPUT_TOKENS, tokens_out)
            return t.build().spans

    for result in await asyncio.gather(*(one(case) for case in dataset.cases)):
        spans.extend(result)
    out.write_text(json.dumps([s.model_dump(mode="json") for s in spans], indent=1))
    print(f"{pipeline.name}: wrote {out} ({len(spans)} spans)")


async def main() -> None:
    corpus = {p.name: p.read_text() for p in sorted((HERE / "corpus").glob("*.md"))}
    dataset = Dataset.from_jsonl(HERE / "gold.jsonl")
    client = AsyncOpenAI()
    index = EmbeddingIndex(client, HERE / ".cache" / "embeddings.json")

    v1 = NaiveBM25Pipeline(corpus)
    v2 = HybridPipeline(corpus, index)
    await v2.prepare()

    await run_pipeline(v1, dataset, client, HERE / "traces-v1.json")
    await run_pipeline(v2, dataset, client, HERE / "traces-v2.json")


if __name__ == "__main__":
    asyncio.run(main())
