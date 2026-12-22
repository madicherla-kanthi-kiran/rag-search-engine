"""Cited-answer demo (Perplexity/NotebookLM pattern), offline, no keys.

Run: python3 examples/cited_answer_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragsearch.citations import CitationBuilder, Source  # noqa: E402

builder = CitationBuilder()
builder.add(Source("TF-IDF notes", "examples/corpus/tfidf.txt",
                   "TF-IDF weights rare terms higher than common terms."))
builder.add(Source("Rank fusion notes", "examples/corpus/rank-fusion.txt",
                   "Reciprocal rank fusion merges ranked lists without scores."))
builder.add(Source("Accuracy report", "reports/accuracy.txt",
                   "The model reached 70% accuracy on the test set."))

answer = builder.build_answer([
    "TF-IDF weights rare terms higher than common terms.",
    "Rank fusion merges ranked lists without needing raw scores.",
    "The model reached 90% accuracy on the test set.",  # invented number
    "This engine guarantees a job offer.",              # no source at all
])
print(answer.render_markdown())
print(f"coverage: {answer.coverage:.0%} of sentences supported")
for audit in answer.audits:
    if not audit.supported:
        print(f"unsupported: {audit.sentence!r} -> {'; '.join(audit.reasons)}")

# Verify markers in an existing (e.g. model-written) answer.
check = builder.verify("Fusion merges lists[2]. Accuracy was 90%[9].")
print(f"verify: valid={check.valid} unknown={check.unknown_numbers}")
