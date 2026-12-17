# Failure Modes

Known limits, stated plainly so nobody has to discover them in
production. Each entry says what breaks, why, and what to do instead.

## Retrieval quality

- **Hashed embeddings are lexical, not semantic.** A query about
  "cars" will not match a document about "automobiles" unless terms
  overlap. Fix: replace `DenseIndex.embed()` with a hosted embedding
  model; retrieval and fusion stay unchanged.
- **Stopword-only or empty queries return no hits.** Tokenization
  removes stopwords, so "what is it" has nothing to match. This is
  deliberate; callers should treat an empty result as "ask a more
  specific question", not as an error.
- **Very short documents chunk into one piece.** Ranking then depends
  on a handful of terms and IDF estimates get noisy on tiny corpora.
  Evaluation numbers on five documents prove plumbing, not quality.

## Scale

- **Flat scan is linear.** Every query multiplies against every
  chunk. Fine for thousands of chunks; at hundreds of thousands, move
  the dense matrix into an approximate nearest-neighbour index and the
  TF-IDF matrix into a sparse format.
- **TF-IDF matrix is dense in memory.** Vocabulary × chunks floats.
  A large vocabulary over a large corpus is the first memory wall.
- **Indexing is rebuild-only.** There is no incremental add or delete;
  `index()` and `POST /index` rebuild both indexes from scratch.
  Acceptable for batch corpora, wrong for streaming updates.

## API and cache

- **No auth, rate limiting or TLS in the HTTP API.** It is a local /
  behind-a-proxy service. See SECURITY.md before exposing it.
- **Request bodies are capped at 5 MB** and `k` at 50, so one caller
  cannot ask for unbounded work. Large corpora should be indexed from
  disk through the CLI, not uploaded over HTTP.
- **Cache can serve stale hits until TTL or re-index.** Re-indexing
  through the same service clears the cache. If another process
  rebuilds the corpus, this process will not know; set a TTL or
  restart it.
- **Cached payloads are shared objects.** Callers must not mutate hit
  lists returned from the cache.

## Evaluation

- **Recall@k is capped by the number of relevant documents.** With
  250 relevant documents per query, recall@10 cannot exceed 0.04 even
  with perfect ranking. Read MRR and recall@1 alongside it.
- **Labels decide the ceiling.** Unlabelled relevant documents count
  as misses. Small or biased label sets produce confident-looking
  numbers that do not generalise.
