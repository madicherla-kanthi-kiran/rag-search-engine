# Architecture

## Overview

The engine answers one question: given a corpus of text documents and
a query, which passages are most relevant, and how do we know the
ranking is any good? It is split so each part can be read, tested and
replaced on its own.

```text
documents ──> chunker ──> chunks ──┬──> TF-IDF index (sparse, cosine)
                                   └──> dense index (hashed embeddings,
                                        flat inner-product scan)
query ──> tokenize ──> both retrievers ──> rank fusion ──> hits
labelled queries ──> evaluate ──> recall@1/3/5/10, MRR
HTTP / CLI ──> SearchService ──> QueryCache ──> SearchEngine
```

## Modules

| Module | Responsibility |
| --- | --- |
| `ragsearch/core.py` | Tokenizer, chunker, TF-IDF index, dense index, fusion, `SearchEngine`, recall/MRR scoring |
| `ragsearch/cache.py` | Thread-safe LRU query cache with optional TTL and hit-rate stats |
| `ragsearch/api.py` | Standard-library HTTP API (`/health`, `/search`, `/index`, `/stats`) over a `SearchService` |
| `ragsearch/evaluate.py` | Loading labelled queries from JSON and building evaluation reports |
| `ragsearch/cli.py` | `index` / `search` / `eval` commands over folders of `.txt`/`.md` files |

## Key decisions

**Two retrievers, fused by rank.** TF-IDF is strong on exact names,
codes and rare terms. The dense index smooths over word order and
partial overlap. Reciprocal Rank Fusion merges the two ranked lists
without calibrating scores across retrievers, which is the part that
usually breaks hybrid search in practice. A linear blend is available
when a caller wants direct control and accepts the calibration burden.

**Hashed embeddings instead of a model.** Signed feature hashing of
unigrams and bigrams keeps the project dependency-light (numpy only)
and fully deterministic. The trade-off is stated plainly: this
captures lexical overlap in a dense space, not true semantics.
`DenseIndex.embed()` is the seam where a hosted embedding model drops
in without touching retrieval or fusion.

**Flat scan instead of an ANN index.** At the corpus sizes this
project targets, one matrix multiply is simpler and exact. The dense
matrix layout matches a FAISS `IndexFlatIP` scan, so moving to an
approximate index later is a storage change, not a redesign.

**Cache in front of the engine, cleared on re-index.** Repeat queries
skip both retrievers. The cache key normalises case and whitespace
because the tokenizer does. Re-indexing clears the cache outright;
TTL exists only as a staleness safety net for long-running processes.

**Standard-library HTTP.** The API is a thin validation and JSON
shell. No framework means no extra dependency, and the service layer
(`SearchService`) is testable without sockets.

## Data flow for one search

1. `SearchService.search` validates query, `k`, fusion mode and alpha.
2. The normalised request is looked up in `QueryCache`; a hit returns
   the stored payload with `"cached": true`.
3. On a miss, `SearchEngine.search` tokenizes, runs both retrievers
   over a candidate pool, fuses ranks and returns hits with sparse
   and dense scores attached for debugging.
4. The payload is cached and returned as JSON.

## Evaluation

Retrieval is chunk-level; evaluation dedupes hits to document level in
rank order, because that is what a reader sees. Reports always carry
the query count and corpus size next to recall@k and MRR, so a score
is never quoted without its context.
