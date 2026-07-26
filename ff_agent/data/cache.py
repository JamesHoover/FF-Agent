"""A small on-disk response cache.

Providers like The Odds API have hard monthly request caps, and nflverse pulls
are large. Caching is therefore load-bearing, not an optimization.

This is deliberately a file cache rather than anything clever: it works
identically on a laptop and inside a Flyte task container, and Flyte's own task
cache handles the coarser "don't re-run this task" question.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from ff_agent.config import cache_dir

logger = logging.getLogger(__name__)


class ResponseCache:
    """TTL'd JSON cache keyed by an arbitrary string."""

    def __init__(self, namespace: str, ttl_seconds: int = 3600) -> None:
        self.namespace = namespace
        self.ttl_seconds = ttl_seconds
        self._dir = cache_dir() / namespace
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode()).hexdigest()[:32]
        return self._dir / f"{digest}.json"

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            envelope = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            # A corrupt cache entry is not worth an exception; treat as a miss.
            logger.debug("Discarding unreadable cache entry %s", path)
            path.unlink(missing_ok=True)
            return None

        age = time.time() - envelope.get("stored_at", 0)
        if age > self.ttl_seconds:
            return None
        return envelope.get("payload")

    def set(self, key: str, payload: Any) -> None:
        try:
            self._path(key).write_text(
                json.dumps({"stored_at": time.time(), "key": key, "payload": payload})
            )
        except (OSError, TypeError) as exc:
            # Cache writes must never break a request path.
            logger.debug("Could not cache %s/%s: %s", self.namespace, key, exc)

    def clear(self) -> int:
        removed = 0
        for path in self._dir.glob("*.json"):
            path.unlink(missing_ok=True)
            removed += 1
        return removed
