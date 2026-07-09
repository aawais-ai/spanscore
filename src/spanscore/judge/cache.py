"""Disk cache for judge completions.

Judge calls are the only expensive, non-deterministic part of a suite, so
they are cached by content: the key is a SHA-256 over the model name and the
exact prompt pair. Re-running an unchanged suite costs nothing, and CI can
run judge metrics from a committed cache without any API key.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class JudgeCache:
    """Content-addressed cache: one small JSON file per completion."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(model: str, system: str, user: str) -> str:
        payload = json.dumps({"model": model, "system": system, "user": user}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, model: str, system: str, user: str) -> str | None:
        path = self.directory / f"{self.key(model, system, user)}.json"
        if not path.exists():
            return None
        return str(json.loads(path.read_text())["completion"])

    def put(self, model: str, system: str, user: str, completion: str) -> None:
        path = self.directory / f"{self.key(model, system, user)}.json"
        path.write_text(json.dumps({"model": model, "completion": completion}, indent=2))
