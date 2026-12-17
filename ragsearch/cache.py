"""Thread-safe LRU cache for search results.

Repeated queries are common in real workloads: the same question from
different users, retries, and dashboard refreshes. Caching the ranked
hits avoids re-running both retrievers and the fusion step.

The cache is deliberately small and dependency-free:

* ``OrderedDict`` gives O(1) move-to-end on access, which is all an
  LRU needs.
* A lock guards every operation so the HTTP API can share one cache
  across request threads.
* An optional TTL bounds staleness when the corpus changes under a
  long-running process. Callers that re-index should still call
  ``clear()``; TTL is a safety net, not a correctness mechanism.

Keys are tuples built by the caller, typically
``(normalised_query, k, fusion, alpha)``. Values are stored as given;
callers should treat cached hit lists as read-only.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Hashable


class QueryCache:
    """Bounded least-recently-used cache with hit/miss statistics."""

    def __init__(self, maxsize: int = 256, ttl_seconds: float | None = None) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive or None")
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._entries: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: Hashable) -> Any | None:
        """Return the cached value, or None on a miss or expired entry."""
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            stored_at, value = entry
            if self.ttl_seconds is not None and now - stored_at > self.ttl_seconds:
                del self._entries[key]
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return value

    def put(self, key: Hashable, value: Any) -> None:
        """Store a value, evicting least-recently-used entries as needed."""
        with self._lock:
            self._entries[key] = (time.monotonic(), value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Drop every entry. Statistics are kept for observability."""
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "size": len(self._entries),
                "maxsize": self.maxsize,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def cache_key(query: str, k: int, fusion: str, alpha: float) -> tuple:
    """Normalise a search request into a stable cache key.

    Case and surrounding whitespace do not change results because the
    tokenizer lowercases, so they must not fragment the cache either.
    """
    return (" ".join(query.lower().split()), k, fusion, round(alpha, 6))
