"""Hybrid TF-IDF + dense vector search with rank fusion and recall eval.

Note: the scoring function is ``ragsearch.core.evaluate`` (also
re-exported from ``ragsearch.evaluate``). It is not exported here
because the ``ragsearch.evaluate`` submodule would shadow it.
"""

from .cache import QueryCache, cache_key
from .citations import (
    CitationBuilder,
    CitationCheck,
    CitedAnswer,
    ClaimAudit,
    Source,
    split_sentences,
)
from .free_tier import DiskQueryCache, extractive_answer
from .metrics import (
    average_precision,
    evaluate_extended,
    ndcg_at_k,
    precision_at_k,
)
from .rerank import dedupe_by_document, filter_by_score, mmr_rerank
from .core import Chunk, Hit, SearchEngine, chunk_document, recall_at_k, tokenize

__all__ = [
    "Chunk",
    "CitationBuilder",
    "CitationCheck",
    "CitedAnswer",
    "ClaimAudit",
    "Source",
    "split_sentences",
    "DiskQueryCache",
    "Hit",
    "QueryCache",
    "SearchEngine",
    "average_precision",
    "cache_key",
    "dedupe_by_document",
    "extractive_answer",
    "evaluate_extended",
    "filter_by_score",
    "mmr_rerank",
    "ndcg_at_k",
    "precision_at_k",
    "chunk_document",
    "recall_at_k",
    "tokenize",
]
