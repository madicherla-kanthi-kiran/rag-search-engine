# Security

## Scope

This is a local-first search library with a small HTTP API. It stores
no credentials, makes no outbound network calls and reads only the
files a caller points it at.

## Running the API

The HTTP API in `ragsearch/api.py` has **no authentication, no rate
limiting and no TLS**. Treat it as a trusted-network component:

- Bind to `127.0.0.1` (the default) or put it behind a reverse proxy
  that terminates TLS and enforces auth and rate limits.
- Anyone who can reach `POST /index` can replace the corpus. Do not
  expose it to untrusted callers.
- Request bodies are capped at 5 MB and result count `k` at 50 to
  bound per-request work, but that is not a substitute for rate
  limiting.

## Input handling

- Corpus files are read as UTF-8 with undecodable bytes ignored; they
  are indexed as text and never executed.
- Queries are tokenized to lowercase alphanumeric terms. There is no
  query language, so there is nothing to inject into.
- Index files written by the CLI are plain JSON containing the corpus
  text. Treat them with the same care as the corpus itself.

## Reporting a problem

Open a GitHub issue with a minimal reproduction. If the issue exposes
data from a private corpus, describe the shape of the input instead of
attaching the corpus.
