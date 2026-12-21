"""Zero-cost operation: persistent disk cache and offline answers.

The search engine itself is already local (TF-IDF + hashed dense
vectors, no embedding API). This module removes the two remaining
reasons a deployment might pay for something:

* **Persistent query cache** -- ``DiskQueryCache`` stores ranked hits
  as JSON on disk with a TTL, so restarts on a free-tier host (where
  the process sleeps and wakes) do not re-run retrieval for common
  queries. Writes are atomic (temp file + rename) and a corrupt cache
  file is treated as empty rather than crashing the service.
* **Offline extractive answers** -- ``extractive_answer`` composes a
  cited answer directly from retrieved chunks. No LLM call, no API
  key, no network. It is extractive, not generative: every sentence
  comes verbatim from a retrieved chunk and carries its document id,
  so it cannot hallucinate beyond the corpus.

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

from .cache import cache_key
from .core import Hit


def _key_string(query: str, k: int, fusion: str, alpha: float) -> str:
    raw = repr(cache_key(query, k, fusion, alpha)).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class DiskQueryCache:
    """JSON-on-disk cache of search hits, keyed like ``QueryCache``.

    One file holds all entries: ``{key: {stored_at, hits: [...]}}``.
    That is plenty for a free-tier single instance; it is not a
    shared/distributed cache and does not try to be.
    """

    path: Path
    ttl_seconds: float = 86400.0
    max_entries: int = 512
    clock: Callable[[], float] = time.time

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if self.ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if self.max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._hits = 0
        self._misses = 0

    # -- storage -----------------------------------------------------
    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent),
                                   prefix=self.path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    # -- public API --------------------------------------------------
    def get(self, query: str, k: int = 5, fusion: str = "rrf",
            alpha: float = 0.5) -> Optional[list[Hit]]:
        data = self._load()
        entry = data.get(_key_string(query, k, fusion, alpha))
        if not isinstance(entry, dict):
            self._misses += 1
            return None
        if self.clock() - float(entry.get("stored_at", 0)) > self.ttl_seconds:
            self._misses += 1
            return None
        self._hits += 1
        return [
            Hit(doc_id=h["doc_id"], chunk_id=int(h["chunk_id"]),
                text=h["text"], score=float(h["score"]),
                sparse_score=float(h.get("sparse_score", 0.0)),
                dense_score=float(h.get("dense_score", 0.0)))
            for h in entry.get("hits", [])
        ]

    def put(self, query: str, hits: Iterable[Hit], k: int = 5,
            fusion: str = "rrf", alpha: float = 0.5) -> None:
        data = self._load()
        now = self.clock()
        # Drop expired entries on write so the file cannot grow forever.
        data = {key: e for key, e in data.items()
                if isinstance(e, dict)
                and now - float(e.get("stored_at", 0)) <= self.ttl_seconds}
        data[_key_string(query, k, fusion, alpha)] = {
            "stored_at": now,
            "hits": [
                {"doc_id": h.doc_id, "chunk_id": h.chunk_id, "text": h.text,
                 "score": h.score, "sparse_score": h.sparse_score,
                 "dense_score": h.dense_score}
                for h in hits
            ],
        }
        while len(data) > self.max_entries:
            oldest = min(data, key=lambda key: float(data[key]["stored_at"]))
            del data[oldest]
        self._save(data)

    def clear(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass

    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "entries": len(self._load()),
            "max_entries": self.max_entries,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total else 0.0,
        }


def extractive_answer(query: str, hits: Iterable[Hit],
                      max_chunks: int = 3, max_chars: int = 900) -> dict:
    """Compose a cited answer from retrieved chunks, with no LLM.

    Returns ``{"answer", "citations", "mode": "offline-extractive"}``.
    With no hits the answer says so plainly instead of inventing one.
    """
    if max_chunks <= 0:
        raise ValueError("max_chunks must be positive")
    selected = list(hits)[:max_chunks]
    if not selected:
        return {
            "answer": "No matching passages were found in the indexed "
                      "documents for this question.",
            "citations": [],
            "mode": "offline-extractive",
        }
    parts: list[str] = []
    citations: list[dict] = []
    used = 0
    for hit in selected:
        text = " ".join(hit.text.split())
        if used + len(text) > max_chars and parts:
            break
        parts.append(f"{text} [{hit.doc_id}]")
        citations.append({"doc_id": hit.doc_id, "chunk_id": hit.chunk_id,
                          "score": round(hit.score, 6)})
        used += len(text)
    return {
        "answer": "\n\n".join(parts),
        "citations": citations,
        "mode": "offline-extractive",
    }
