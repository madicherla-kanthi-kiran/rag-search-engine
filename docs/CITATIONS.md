# Cited answers

`ragsearch/citations.py` turns retrieved sources into an answer where
every sentence either carries an inline `[n]` marker resolving to a
numbered source list, or is flagged as unsupported. Fully offline, no
API keys, standard library only.

```python
from ragsearch import CitationBuilder, SearchEngine

engine = SearchEngine()
engine.index({"tfidf.txt": "TF-IDF weights rare terms higher ..."})
builder = CitationBuilder.from_hits(engine.search("rare terms", k=3))

answer = builder.build_answer([
    "TF-IDF weights rare terms higher.",
    "This engine guarantees a job offer.",   # no source -> flagged
])
print(answer.render_markdown())
print(answer.coverage)        # share of sentences with support
print(answer.to_dict())       # JSON-serialisable, audits included
```

Sources can also be registered by hand (`Source(title, locator,
snippet)`); duplicate locators reuse the first number, and a duplicate
carrying a snippet fills an empty first snippet.

## How support is decided

A source supports a claim when all of these hold:

1. **Lexical coverage** — at least `min_overlap` (default 0.34) of the
   claim's content words appear in the source title/snippet.
2. **Number guard** — every number in the claim appears in the source
   (`70%` in the source does not support a `90%` claim, however many
   other words match). `1,000`, `1000.0` and `1000` compare equal.
3. **Negation guard** — neither side negates what the other asserts.
   Scope is the three content words after a negation word, so a source
   saying "merges lists *without raw scores*" still supports "merges
   lists", but flags "merges lists *with raw scores*".

`build_answer(sentences, max_sources=2)` cites up to two ranked sources
per sentence. `build_answer_from_text(text)` splits prose into
sentences first (decimals like `8.5` do not split). Every sentence gets
a `ClaimAudit` — chosen sources, best coverage, and the exact reasons
when unsupported — so a UI can show *why*, not just a red flag.

## Verifying an existing answer

For hand-written or model-written text, `builder.verify(text)` checks
the markers already present: unknown numbers (`[9]` with three
sources) and sentences with no marker at all both make
`check.valid` false.

## Rendering

`render_markdown()` lists every registered source;
`render_markdown(only_cited=True, include_snippets=True)` lists only
cited ones with their snippets as blockquotes. Titles are escaped and
URL locators percent-encoded, so source metadata cannot break (or
inject) Markdown.

## Honest limits

- Support is **lexical, not entailment**. A source sharing the claim's
  words but meaning something else can pass; a true paraphrase with no
  shared words fails. Treat "supported" as "worth trusting after a
  glance", and "unsupported" as "check before publishing".
- The negation scope (three words) is a heuristic; long-distance or
  double negation will fool it.
- Numbers must match exactly after normalisation; "about seventy
  percent" does not match `70%`.
- Only the snippet/title is checked. Register the chunk text you
  actually retrieved (`from_hits` does this), not a whole document,
  or coverage becomes meaningless.
