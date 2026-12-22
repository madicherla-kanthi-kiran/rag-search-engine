# RAG Search Engine

Hybrid document search in pure Python + numpy: overlapping chunking,
sparse TF-IDF retrieval, a dense vector index, reciprocal rank fusion,
and recall@k evaluation with labelled queries.

Built to be read as much as run. Every number below was measured with
the included scripts on the development machine; rerun them to get
numbers for yours.

## Problem

Keyword search misses paraphrases; vector search misses exact names,
codes and rare terms. A retrieval layer for question answering needs
both, plus a way to prove the ranking is good before it is trusted.
This project is that layer at readable scale: hybrid retrieval with
rank fusion, and labelled-query evaluation (recall@k, MRR) built in
rather than bolted on.

## Quickstart

```bash
pip install numpy pytest   # pytest only for the test suite

python -m ragsearch index examples/corpus --out index.json
python -m ragsearch search index.json "combining ranked lists score calibration" -k 3
python -m ragsearch eval index.json examples/queries.json
python -m pytest tests -q
python scripts/benchmark.py
```

Example output:

```text
indexed 5 documents, 5 chunks -> index.json
1. rank-fusion.txt#0 score=0.0328 sparse=0.343 dense=0.116
   Reciprocal rank fusion combines ranked lists from different retrievers...
recall@1: 1.0
mrr: 1.0
```

## Architecture

```text
documents ──> chunker ──> chunks ──┬──> TF-IDF index (sparse, cosine)
                                   └──> dense index (hashed embeddings,
                                        flat inner-product scan)
query ──> tokenize ──> both retrievers ──> rank fusion ──> hits
labelled queries ──> evaluate() ──> recall@1/3/5/10, MRR
```

- **Chunking** (`chunk_document`): overlapping character windows that
  prefer sentence/word boundaries. Overlap keeps boundary sentences
  findable; chunk offsets are kept for citation back to the source.
- **Sparse retrieval** (`TfidfIndex`): sublinear term frequency,
  smoothed IDF, L2-normalised rows, cosine via one matrix multiply.
  Strong on exact names, codes and rare terms.
- **Dense retrieval** (`DenseIndex`): signed feature hashing of word
  unigrams + bigrams into a 512-dim float32 matrix, searched by inner
  product — the same shape as a FAISS `IndexFlatIP` scan, without the
  dependency. Swap `embed()` for a hosted embedding model and the
  rest of the engine is unchanged.
- **Fusion** (`SearchEngine.search`): Reciprocal Rank Fusion by
  default, so sparse and dense scores never need calibration. A
  linear blend (`fusion="blend", alpha=...`) is available when direct
  control matters more than robustness.
- **Evaluation** (`evaluate`): chunk hits are deduped to document
  level in rank order, then mean recall@k and MRR are computed over
  labelled `(query, relevant_doc_ids)` pairs.

## Benchmarks (measured)

`python scripts/benchmark.py`, synthetic corpus of 8 topics:

Measured 21 December 2026, Python 3.12, single machine:

```text
indexed 2000 docs / 6000 chunks in 1.18s (1694 docs/s)
400 hybrid searches in 0.86s (464 queries/s, 2.16 ms/query)
evaluation on topic-labelled queries (250 relevant/query):
  recall@1 0.004, recall@3 0.012, recall@5 0.02, recall@10 0.04, mrr 1.0
```

Recall looks small because each benchmark query has 250 relevant
documents, so recall@10 is capped at 10/250 = 0.04 — and the engine
hits that cap, with the first relevant document at rank 1 every time
(MRR 1.0). On the small labelled example set in `examples/`, recall@1
and MRR are both 1.0 across 5 queries. Tests: 71 passed (full suite).

## Trade-offs

- **Hashed embeddings are not semantic.** They capture lexical overlap
  (including bigrams) in a dense space; synonyms with no shared words
  will not match. That is the honest price of zero model downloads.
  The `embed()` seam is where a real embedding model plugs in.
- **Flat scan is exact but linear.** At 6,000 chunks a hybrid query
  takes ~5 ms; at a million chunks it would not. An HNSW or IVF index
  is the next step, at a small recall cost.
- **TF-IDF matrix is dense in memory.** Vocabulary × chunks float64.
  Fine at this scale, wasteful at web scale; a sparse matrix format
  would be the fix.
- **RRF ignores score magnitude.** A runaway sparse winner and a
  marginal one contribute the same rank points. The blend mode exists
  for corpora where scores are well behaved.

## Failure modes

- **Stopword-only or empty query** returns no hits instead of noise.
- **Unknown terms** are ignored by both retrievers; a query with no
  known terms returns an empty list, never random documents.
- **Chunk overlap ≥ chunk size** is rejected up front; it would loop
  or duplicate the whole corpus.
- **Hash collisions** in the dense index add small noise to scores;
  signed hashing keeps collisions zero-mean, and fusion with the
  sparse side limits the damage.
- **Duplicate chunks from overlap** can crowd the top-k; evaluation
  dedupes by document, and callers can do the same for display.

## Layout

```text
ragsearch/core.py     chunking, TF-IDF, dense index, fusion, evaluation
ragsearch/cli.py      index / search / eval commands
ragsearch/api.py      standard-library HTTP API (/health, /search, /index)
ragsearch/cache.py    thread-safe LRU query cache with TTL
ragsearch/evaluate.py labelled-query loading and evaluation reports
ragsearch/citations.py cited answers: [n] markers, claim audits, guards
tests/                71 tests: chunking, fusion, recall, cache, API, CLI,
                      citations, reranking, metrics, free-tier, deploy
scripts/benchmark.py  indexing + query throughput, topic evaluation
examples/             5-document corpus and labelled queries
docs/                 architecture and failure modes
```

## Configuration

No environment variables are read and there is no `.env` file to
create. Chunk size, overlap, dense dimension, fusion mode and `k` are
constructor or CLI arguments; the HTTP API binds `127.0.0.1:8000` by
default (see [SECURITY.md](SECURITY.md) before exposing it).

## Cited answers

`CitationBuilder.from_hits(engine.search(...))` turns hits into numbered
sources; `build_answer(sentences)` attaches inline `[n]` markers and
flags sentences no source supports — including invented numbers and
negation flips that pass a pure word-overlap check. Each sentence gets
an audit with coverage and reasons, answers export to JSON, and
`verify(text)` checks markers in an existing answer. Support is
lexical, not entailment; see [docs/CITATIONS.md](docs/CITATIONS.md).
Demo: `python3 examples/cited_answer_demo.py`.

## Zero-cost mode

Persistent disk query cache and offline extractive answers with
citations — see [docs/FREE_TIER.md](docs/FREE_TIER.md). No embedding
or LLM API is required.

## License

MIT. See [LICENSE](LICENSE).
