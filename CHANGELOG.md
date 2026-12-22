# Changelog

All notable changes to this project are recorded here. Versions follow
semantic versioning once the API stabilises; until then, minor bumps
may change internals.

## Unreleased

### Added

- Cited answers (`ragsearch/citations.py`, docs/CITATIONS.md): numbered
  sources with inline `[n]` markers, per-claim audits with coverage and
  unsupported reasons, number and negation guards against invented
  figures/flipped meaning, multi-source citation, `from_hits` search
  integration, `verify()` for existing answers, JSON export and
  Markdown rendering with escaped titles/encoded URLs. Offline,
  standard library only.
- CI workflow (`.github/workflows/ci.yml`): tests on Python 3.10 and
  3.12 plus a CLI smoke test, with least-privilege permissions,
  per-ref concurrency cancellation and a job timeout.
- `.gitignore` for caches, build output, generated `index.json` and
  `.env`.
- Edge-case tests for engine/search argument validation, re-indexing,
  chunk offsets and malformed labelled-query files.

### Fixed

- `scripts/benchmark.py` imported `evaluate` from the package, which
  resolves to the submodule instead of the scoring function; the
  benchmark crashed after the search phase. It now imports from
  `ragsearch.core`, with a regression test.
- `SearchEngine` validates chunk size, overlap and dense dimension at
  construction; `search()` validates `k`, fusion mode and `alpha`
  before the empty-query shortcut, so bad calls fail loudly.
- `load_queries` rejects a bare string for `relevant` instead of
  reading it as one document id per character.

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
