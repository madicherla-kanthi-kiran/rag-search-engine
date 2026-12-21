"""Diversify hybrid-search results with MMR and score them properly.

Run from the repository root:  python examples/rerank_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ragsearch import SearchEngine, evaluate_extended, mmr_rerank

DOCS = {
    "k8s": "kubernetes pods services deployments scaling clusters nodes",
    "k8s-2": "kubernetes pods restart policy probes scaling replicas",
    "db": "postgres indexes queries transactions backups replication",
    "ml": "neural networks training gradient descent model evaluation",
}


def main() -> None:
    engine = SearchEngine()
    engine.index(DOCS)
    hits = engine.search("kubernetes scaling pods", k=4)
    print("relevance order :", [h.doc_id for h in hits])
    print("MMR diversified :", [h.doc_id for h in mmr_rerank(hits, lambda_=0.5)])
    scores = evaluate_extended(engine, [
        ("kubernetes scaling", {"k8s", "k8s-2"}),
        ("postgres backups", {"db"}),
    ], ks=(1, 3))
    print("extended metrics:", scores)


if __name__ == "__main__":
    main()
