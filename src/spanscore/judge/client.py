"""Judge clients.

A judge is anything with ``async complete(system, user) -> str``. Providers
are thin adapters over their official SDKs (installed via the ``openai`` /
``anthropic`` extras) so the core package stays framework-free. Wrap any
judge in :class:`CachedJudge` for content-addressed disk caching, and in
:class:`EnsembleJudge` to take the median score of several samples.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from spanscore.judge.cache import JudgeCache


@runtime_checkable
class Judge(Protocol):
    """Minimal judge interface."""

    name: str

    async def complete(self, system: str, user: str) -> str: ...


class JudgeVerdict(BaseModel):
    """Parsed structured verdict from a judge completion."""

    score: float
    reasoning: str = ""
    extras: dict[str, Any] = {}


class JudgeParseError(ValueError):
    """The judge did not return parseable JSON."""


def parse_verdict(completion: str) -> JudgeVerdict:
    """Parse a judge completion into a verdict.

    Judges are instructed to answer with a single JSON object; this tolerates
    surrounding prose and markdown fences, but a missing ``score`` is an
    error — silently coercing garbage into a number would corrupt results.
    """
    match = re.search(r"\{.*\}", completion, flags=re.DOTALL)
    if match is None:
        raise JudgeParseError(f"no JSON object in judge output: {completion[:200]!r}")
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"invalid JSON in judge output: {exc}") from exc
    if "score" not in payload:
        raise JudgeParseError(f"judge output has no 'score' field: {payload!r}")
    return JudgeVerdict(
        score=float(payload["score"]),
        reasoning=str(payload.get("reasoning", "")),
        extras={k: v for k, v in payload.items() if k not in {"score", "reasoning"}},
    )


class OpenAIJudge:
    """Judge backed by the OpenAI chat completions API (``pip install spanscore[openai]``)."""

    def __init__(self, model: str = "gpt-4o-mini", *, temperature: float = 0.0):
        from openai import AsyncOpenAI

        self.name = f"openai:{model}"
        self.model = model
        self.temperature = temperature
        self._client = AsyncOpenAI()

    async def complete(self, system: str, user: str) -> str:
        response = await self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content or ""


class AnthropicJudge:
    """Judge backed by the Anthropic messages API (``pip install spanscore[anthropic]``)."""

    def __init__(self, model: str = "claude-haiku-4-5-20251001", *, max_tokens: int = 1024):
        from anthropic import AsyncAnthropic

        self.name = f"anthropic:{model}"
        self.model = model
        self.max_tokens = max_tokens
        self._client = AsyncAnthropic()

    async def complete(self, system: str, user: str) -> str:
        response = await self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


class CachedJudge:
    """Wraps a judge with a content-addressed disk cache."""

    def __init__(self, judge: Judge, cache_dir: str = ".spanscore/judge-cache"):
        self._judge = judge
        self._cache = JudgeCache(cache_dir)
        self.name = judge.name

    async def complete(self, system: str, user: str) -> str:
        cached = self._cache.get(self.name, system, user)
        if cached is not None:
            return cached
        completion = await self._judge.complete(system, user)
        self._cache.put(self.name, system, user, completion)
        return completion


class EnsembleJudge:
    """Samples the wrapped judge ``n`` times and reports the median score.

    A cheap defence against single-sample judge variance. The prompt is
    salted per sample so a :class:`CachedJudge` inside the ensemble caches
    each sample separately (and the ensemble stays reproducible).
    """

    def __init__(self, judge: Judge, n: int = 3):
        if n < 1 or n % 2 == 0:
            raise ValueError("ensemble size must be a positive odd number")
        self._judge = judge
        self.n = n
        self.name = f"ensemble({judge.name}, n={n})"

    async def complete(self, system: str, user: str) -> str:
        completions = await asyncio.gather(
            *(self._judge.complete(system, f"{user}\n\n[sample {i}]") for i in range(self.n))
        )
        verdicts = [parse_verdict(c) for c in completions]
        verdicts.sort(key=lambda v: v.score)
        median = verdicts[self.n // 2]
        return json.dumps(
            {
                "score": median.score,
                "reasoning": median.reasoning,
                **median.extras,
                "samples": [v.score for v in verdicts],
            }
        )
