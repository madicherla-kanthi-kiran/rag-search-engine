"""Hybrid TF-IDF + dense vector search with rank fusion and recall eval.

Note: the scoring function is ``ragsearch.core.evaluate`` (also
re-exported from ``ragsearch.evaluate``). It is not exported here
because the ``ragsearch.evaluate`` submodule would shadow it.
"""

from .cache import QueryCache, cache_key
from .core import Chunk, Hit, SearchEngine, chunk_document, recall_at_k, tokenize

__all__ = [
    "Chunk",
    "Hit",
    "QueryCache",
    "SearchEngine",
    "cache_key",
    "chunk_document",
    "recall_at_k",
    "tokenize",
]
