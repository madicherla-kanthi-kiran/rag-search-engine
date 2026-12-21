"""Hybrid document search: chunking, TF-IDF, dense vectors, rank fusion.

Design notes
------------
Two retrievers run over the same chunks:

* Sparse: TF-IDF with cosine similarity. Exact term matches win here,
  which matters for names, codes and rare words.
* Dense: hashed bag-of-words embeddings stored in a flat numpy matrix,
  searched with inner product after L2 normalisation. This is the same
  shape as a FAISS IndexFlatIP search, kept dependency-light so the
  project runs anywhere numpy runs.

Scores from both sides are fused with Reciprocal Rank Fusion (RRF),
which needs no score calibration between the two retrievers. A linear
blend is available when the caller wants direct control.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the and or of to in is are was were for on with as at by from "
    "it its this that these those be been being have has had do does did "
    "will would can could should may might not no yes if then than so "
    "such into over under between about after before during each other".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str
    start: int  # character offset in the source document
    end: int


def chunk_document(
    doc_id: str, text: str, size: int = 600, overlap: int = 120
) -> list[Chunk]:
    """Split text into overlapping character windows on word boundaries."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    if not text:
        return []
    chunks: list[Chunk] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # Prefer ending at a sentence or word boundary near the limit.
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("\n"), window.rfind(" "))
            if cut > size // 2:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(doc_id, len(chunks), piece, start, end))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


class TfidfIndex:
    """Sparse TF-IDF index with sublinear term frequency."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float64)
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=np.float64)

    def fit(self, docs_tokens: list[list[str]]) -> None:
        df: Counter[str] = Counter()
        for tokens in docs_tokens:
            df.update(set(tokens))
        terms = sorted(df)
        self.vocab = {t: i for i, t in enumerate(terms)}
        n = max(len(docs_tokens), 1)
        self.idf = np.array(
            [math.log((1 + n) / (1 + df[t])) + 1.0 for t in terms],
            dtype=np.float64,
        )
        rows = [self._vectorize(tokens) for tokens in docs_tokens]
        self.matrix = (
            np.vstack(rows) if rows else np.zeros((0, len(terms)), dtype=np.float64)
        )

    def _vectorize(self, tokens: list[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float64)
        for term, count in Counter(tokens).items():
            idx = self.vocab.get(term)
            if idx is not None:
                vec[idx] = (1.0 + math.log(count)) * self.idf[idx]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def search(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        if self.matrix.shape[0] == 0 or not query_tokens:
            return []
        scores = self.matrix @ self._vectorize(query_tokens)
        return _top_k(scores, k)


class DenseIndex:
    """Flat inner-product vector index over hashed embeddings.

    Embeddings use signed feature hashing of word unigrams and bigrams,
    weighted by inverse document frequency. Deterministic, no model
    download, and honest about its limits: it captures lexical overlap
    in a dense space, not true semantics. Swap ``embed`` for a hosted
    embedding model and the rest of the engine stays the same.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.idf: dict[str, float] = {}
        self.matrix: np.ndarray = np.zeros((0, dim), dtype=np.float32)

    def _features(self, tokens: list[str]) -> list[str]:
        bigrams = [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        return tokens + bigrams

    def fit(self, docs_tokens: list[list[str]]) -> None:
        df: Counter[str] = Counter()
        for tokens in docs_tokens:
            df.update(set(self._features(tokens)))
        n = max(len(docs_tokens), 1)
        self.idf = {
            f: math.log((1 + n) / (1 + c)) + 1.0 for f, c in df.items()
        }
        rows = [self.embed(tokens) for tokens in docs_tokens]
        self.matrix = (
            np.vstack(rows) if rows else np.zeros((0, self.dim), dtype=np.float32)
        )

    def embed(self, tokens: list[str]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        for feat, count in Counter(self._features(tokens)).items():
            digest = hashlib.md5(feat.encode()).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            weight = (1.0 + math.log(count)) * self.idf.get(feat, 1.0)
            vec[bucket] += sign * weight
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec.astype(np.float32)

    def search(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        if self.matrix.shape[0] == 0 or not query_tokens:
            return []
        scores = self.matrix @ self.embed(query_tokens)
        return _top_k(scores.astype(np.float64), k)


def _top_k(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    k = min(k, len(scores))
    if k <= 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]


@dataclass
class Hit:
    doc_id: str
    chunk_id: int
    text: str
    score: float
    sparse_score: float = 0.0
    dense_score: float = 0.0


@dataclass
class SearchEngine:
    chunk_size: int = 600
    chunk_overlap: int = 120
    dense_dim: int = 512
    chunks: list[Chunk] = field(default_factory=list)
    sparse: TfidfIndex = field(default_factory=TfidfIndex)
    dense: DenseIndex = field(default_factory=lambda: DenseIndex(512))

    def __post_init__(self) -> None:
        # Validate here, not only inside chunk_document: a bad config
        # should fail at construction, even before any document is seen.
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.dense_dim <= 0:
            raise ValueError("dense_dim must be positive")

    def index(self, documents: dict[str, str]) -> int:
        """Index {doc_id: text}. Returns the number of chunks created."""
        self.chunks = []
        for doc_id, text in documents.items():
            self.chunks.extend(
                chunk_document(doc_id, text, self.chunk_size, self.chunk_overlap)
            )
        tokens = [tokenize(c.text) for c in self.chunks]
        self.sparse = TfidfIndex()
        self.sparse.fit(tokens)
        self.dense = DenseIndex(self.dense_dim)
        self.dense.fit(tokens)
        return len(self.chunks)

    def search(
        self, query: str, k: int = 5, fusion: str = "rrf", alpha: float = 0.5
    ) -> list[Hit]:
        """Hybrid search. fusion='rrf' (rank fusion) or 'blend' (alpha*sparse)."""
        # Validate arguments before the empty-query shortcut, so a bad
        # call fails loudly instead of looking like "no results".
        if k < 1:
            raise ValueError("k must be at least 1")
        if fusion not in {"rrf", "blend"}:
            raise ValueError("fusion must be 'rrf' or 'blend'")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        tokens = tokenize(query)
        if not tokens or not self.chunks:
            return []
        pool = max(k * 4, 20)
        sparse_hits = self.sparse.search(tokens, pool)
        dense_hits = self.dense.search(tokens, pool)
        sparse_map = dict(sparse_hits)
        dense_map = dict(dense_hits)

        combined: dict[int, float] = defaultdict(float)
        if fusion == "rrf":
            for rank, (idx, _) in enumerate(sparse_hits):
                combined[idx] += 1.0 / (60 + rank + 1)
            for rank, (idx, _) in enumerate(dense_hits):
                combined[idx] += 1.0 / (60 + rank + 1)
        elif fusion == "blend":
            for idx, score in sparse_hits:
                combined[idx] += alpha * score
            for idx, score in dense_hits:
                combined[idx] += (1.0 - alpha) * score
        ranked = sorted(combined.items(), key=lambda kv: -kv[1])[:k]
        return [
            Hit(
                doc_id=self.chunks[idx].doc_id,
                chunk_id=self.chunks[idx].chunk_id,
                text=self.chunks[idx].text,
                score=score,
                sparse_score=sparse_map.get(idx, 0.0),
                dense_score=dense_map.get(idx, 0.0),
            )
            for idx, score in ranked
        ]


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    found = len(set(retrieved[:k]) & relevant)
    return found / len(relevant)


def evaluate(
    engine: SearchEngine,
    queries: list[tuple[str, set[str]]],
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Mean recall@k and MRR over (query, relevant doc_ids) pairs.

    Retrieval is chunk-level; evaluation dedupes to document level in
    rank order, which is how a reader experiences the results.
    """
    if not queries:
        return {}
    totals: dict[str, float] = {f"recall@{k}": 0.0 for k in ks}
    totals["mrr"] = 0.0
    max_k = max(ks)
    for query, relevant in queries:
        hits = engine.search(query, k=max_k * 3)
        docs: list[str] = []
        for hit in hits:
            if hit.doc_id not in docs:
                docs.append(hit.doc_id)
        for k in ks:
            totals[f"recall@{k}"] += recall_at_k(docs, relevant, k)
        for rank, doc_id in enumerate(docs, start=1):
            if doc_id in relevant:
                totals["mrr"] += 1.0 / rank
                break
    return {name: round(value / len(queries), 4) for name, value in totals.items()}
