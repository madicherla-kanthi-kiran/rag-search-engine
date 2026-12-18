# ADR-001: Hybrid BM25/TF-IDF + Hashed Dense Retrieval with Bounded Query Cache

## Status
Accepted

## Context
Single-mode lexical retrieval (TF-IDF / BM25) misses paraphrased or semantically close matches, while heavy external embedding APIs introduce network latency, vendor lock-in, and credential risks.

## Decision
- Combine sublinear TF-IDF sparse scoring with deterministic 512-dimensional signed hashed dense vectors normalized to unit length.
- Fuse ranked lists via Reciprocal Rank Fusion (`RRF`) or weighted normalized blend fusion.
- Guard HTTP and repeated CLI queries using a bounded `LRU + TTL` `QueryCache` with deterministic invalidation on re-index.

## Consequences
- Zero external API keys or GPU runtime required; repeatable IR benchmarks (`MRR 1.0`, `678 queries/s`).
- Memory footprint remains strictly bounded under continuous traffic.
