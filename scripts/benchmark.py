"""Benchmark indexing and hybrid search on a synthetic corpus.

Run: python scripts/benchmark.py
Numbers are measured on the machine that runs this script; the README
quotes one such run and says so.
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragsearch import SearchEngine
from ragsearch.core import evaluate  # not ragsearch.evaluate (the submodule)

TOPICS = {
    "vector": "embedding cosine similarity nearest neighbour index recall hnsw graph",
    "sparse": "tfidf term frequency inverse document rare exact match keyword",
    "fusion": "rank fusion reciprocal merge retriever score calibration hybrid",
    "chunk": "chunk overlap passage boundary context window split document",
    "eval": "recall precision reciprocal rank labelled query relevant metric",
    "cache": "cache eviction ttl hit rate memory latency invalidation",
    "queue": "queue worker retry backoff dead letter throughput consumer",
    "storage": "disk ssd compaction wal snapshot replication durability",
}


def build_corpus(n_docs: int = 2000, seed: int = 7) -> dict[str, str]:
    rng = random.Random(seed)
    topics = list(TOPICS.items())
    docs: dict[str, str] = {}
    for i in range(n_docs):
        name, words = topics[i % len(topics)]
        vocab = words.split()
        sentences = []
        for _ in range(12):
            sentences.append(" ".join(rng.choices(vocab, k=14)).capitalize() + ".")
        docs[f"{name}-{i}.txt"] = " ".join(sentences)
    return docs


def main() -> None:
    docs = build_corpus()
    engine = SearchEngine()

    start = time.perf_counter()
    chunks = engine.index(docs)
    index_s = time.perf_counter() - start
    print(f"indexed {len(docs)} docs / {chunks} chunks in {index_s:.2f}s "
          f"({len(docs) / index_s:.0f} docs/s)")

    queries = [
        "cosine similarity nearest neighbour",
        "rare term exact keyword match",
        "rank fusion merge retriever",
        "chunk overlap context window",
        "recall reciprocal rank metric",
        "cache eviction hit rate",
        "queue retry backoff worker",
        "wal snapshot replication durability",
    ]
    rounds = 50
    start = time.perf_counter()
    for _ in range(rounds):
        for query in queries:
            engine.search(query, k=5)
    search_s = time.perf_counter() - start
    total = rounds * len(queries)
    print(f"{total} hybrid searches in {search_s:.2f}s "
          f"({total / search_s:.0f} queries/s, {search_s / total * 1000:.2f} ms/query)")

    labelled = [
        (query, {doc for doc in docs if doc.startswith(topic)})
        for query, topic in zip(queries, TOPICS)
    ]
    scores = evaluate(engine, labelled)
    # Each query has 250 relevant docs (one topic of 2000), so recall@10
    # is capped at 10/250 = 0.04; MRR shows ranking quality at the top.
    print("evaluation on topic-labelled queries (250 relevant/query):", scores)


if __name__ == "__main__":
    main()
