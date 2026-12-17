# Changelog

All notable changes to this project are recorded here. Versions follow
semantic versioning once the API stabilises; until then, minor bumps
may change internals.

## Unreleased

### Added

- HTTP API (`ragsearch/api.py`, standard library only): `/health`,
  `/search` (GET and POST), `/index`, `/stats`, with input validation
  and bounded request size.
- Thread-safe LRU query cache (`ragsearch/cache.py`) with optional
  TTL, hit-rate statistics and normalised cache keys. Re-indexing
  clears the cache.
- Evaluation helpers (`ragsearch/evaluate.py`): labelled-query loading
  from JSON and reports that carry query count and corpus size next to
  recall@k and MRR.
- Project docs: `docs/ARCHITECTURE.md`, `docs/FAILURE_MODES.md`,
  `CONTRIBUTING.md`, `SECURITY.md`.
- `pyproject.toml` packaging metadata and a `Makefile`
  (`test`, `bench`, `demo`, `serve`).

## 0.1.0

### Added

- Hybrid search engine: overlapping chunking, TF-IDF sparse retrieval,
  hashed-embedding dense index, reciprocal rank fusion and linear
  blend.
- Recall@k and MRR evaluation over labelled queries.
- CLI: `index`, `search` and `eval` over folders of `.txt`/`.md`
  files, with JSON index persistence.
- Example corpus, labelled queries and a benchmark script reporting
  measured indexing and query throughput.
