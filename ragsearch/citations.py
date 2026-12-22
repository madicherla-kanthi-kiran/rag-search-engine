"""Perplexity/NotebookLM-style cited answers, fully offline and original.

Pattern borrowed (not code): every factual sentence carries an inline
``[n]`` marker that resolves to a numbered source list, and claims with
no supporting source are flagged instead of silently presented as fact.

No network, no API keys. Sources are supplied by the caller (e.g. hits
from :class:`ragsearch.core.SearchEngine` or documents the user loaded).

Support is lexical, not semantic: a claim is "supported" when enough of
its content words appear in a source title/snippet, every number in the
claim appears in that source, and neither side negates what the other
asserts. That catches the
common failure modes (invented figures, flipped "not") without claiming
the source truly entails the claim -- see ``docs/CITATIONS.md``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Iterable
from urllib.parse import quote, urlparse

if TYPE_CHECKING:  # duck-typed at runtime; avoids a hard import cycle
    from .core import Hit

_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on",
    "for", "and", "or", "with", "that", "this", "it", "as", "by", "at",
    "from", "be", "has", "have", "will", "can",
}

_NEGATIONS = {
    "not", "no", "never", "without", "cannot", "cant", "doesnt", "dont",
    "isnt", "arent", "wasnt", "werent", "wont", "unable", "fails", "fail",
}

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?%?")
_MARKER = re.compile(r"\[(\d+)\]")


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 2}


def _numbers(text: str) -> set[str]:
    """Normalised numbers in *text*: ``1,000``/``1000.0``/``90%`` -> comparable."""
    out = set()
    for raw in _NUMBER.findall(text):
        value = raw.rstrip("%").replace(",", "")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        out.add(value.lstrip("0") or "0")
    return out


def _negated_terms(text: str) -> set[str]:
    """Content words in the scope of a negation (next 3 after not/without).

    Scope matters: a source saying "merges lists without raw scores"
    negates *raw scores*, not the merging -- so a plain claim about
    merging stays supported, while "merges with raw scores" is flagged.
    """
    words = [w.replace("'", "") for w in re.findall(r"[a-z']+", text.lower())]
    negated: set[str] = set()
    for i, word in enumerate(words):
        if word in _NEGATIONS:
            following = [w for w in words[i + 1:i + 5]
                         if w not in _STOP and len(w) > 2]
            negated.update(following[:3])
    return negated


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences; decimals like ``8.5`` do not split."""
    text = " ".join(text.split())
    if not text:
        return []
    parts, start = [], 0
    for i, ch in enumerate(text):
        if ch not in ".!?":
            continue
        if ch == "." and 0 < i < len(text) - 1 \
                and text[i - 1].isdigit() and text[i + 1].isdigit():
            continue  # decimal point, not a sentence end
        rest = text[i + 1:]
        if rest and not rest[0].isspace():
            continue
        if rest.strip() and not (rest.strip()[0].isupper()
                                 or rest.strip()[0].isdigit()
                                 or rest.strip()[0] in "\"'("):
            continue
        parts.append(text[start:i + 1].strip())
        start = i + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


@dataclass(frozen=True)
class Source:
    """One citable source. ``locator`` is a URL or a local doc/chunk id."""

    title: str
    locator: str
    snippet: str = ""

    def __post_init__(self) -> None:
        title, locator = self.title.strip(), self.locator.strip()
        if not title:
            raise ValueError("source title must not be empty")
        if not locator:
            raise ValueError("source locator must not be empty")
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "locator", locator)
        object.__setattr__(self, "snippet", self.snippet.strip())

    @property
    def is_url(self) -> bool:
        return urlparse(self.locator).scheme in {"http", "https"}

    def to_dict(self) -> dict:
        return {"title": self.title, "locator": self.locator,
                "snippet": self.snippet}


@dataclass(frozen=True)
class ClaimAudit:
    """Per-sentence support verdict, kept so callers can show their work."""

    sentence: str
    source_numbers: tuple[int, ...] = ()
    coverage: float = 0.0          # best lexical coverage, 0..1
    supported: bool = False
    reasons: tuple[str, ...] = ()  # why unsupported, when it is

    def to_dict(self) -> dict:
        return {
            "sentence": self.sentence,
            "source_numbers": list(self.source_numbers),
            "coverage": round(self.coverage, 4),
            "supported": self.supported,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class CitationCheck:
    """Result of verifying markers already present in a piece of text."""

    cited_numbers: tuple[int, ...] = ()
    unknown_numbers: tuple[int, ...] = ()
    uncited_sentences: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.unknown_numbers and not self.uncited_sentences

    def to_dict(self) -> dict:
        return {
            "cited_numbers": list(self.cited_numbers),
            "unknown_numbers": list(self.unknown_numbers),
            "uncited_sentences": list(self.uncited_sentences),
            "valid": self.valid,
        }


@dataclass
class CitedAnswer:
    text: str
    sources: list[Source]
    unsupported: list[str] = field(default_factory=list)
    audits: list[ClaimAudit] = field(default_factory=list)

    @property
    def fully_supported(self) -> bool:
        return not self.unsupported

    @property
    def cited_numbers(self) -> tuple[int, ...]:
        seen: list[int] = []
        for n in _MARKER.findall(self.text):
            if int(n) not in seen:
                seen.append(int(n))
        return tuple(seen)

    @property
    def coverage(self) -> float:
        """Share of audited sentences that found support (1.0 if none)."""
        if not self.audits:
            return 1.0 if self.fully_supported else 0.0
        return sum(a.supported for a in self.audits) / len(self.audits)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "sources": [s.to_dict() for s in self.sources],
            "unsupported": list(self.unsupported),
            "audits": [a.to_dict() for a in self.audits],
            "coverage": round(self.coverage, 4),
            "fully_supported": self.fully_supported,
        }

    def render_markdown(self, *, only_cited: bool = False,
                        include_snippets: bool = False) -> str:
        lines = [self.text.strip(), "", "## Sources"]
        cited = set(self.cited_numbers)
        shown = 0
        for i, src in enumerate(self.sources, 1):
            if only_cited and i not in cited:
                continue
            shown += 1
            title = src.title.replace("[", "\\[").replace("]", "\\]")
            if src.is_url:
                locator = quote(src.locator, safe=":/?#@!$&'*+,;=~%")
                lines.append(f"{i}. [{title}]({locator})")
            else:
                lines.append(f"{i}. {title} (`{src.locator}`)")
            if include_snippets and src.snippet:
                lines.append(f"   > {src.snippet}")
        if not shown:
            lines.append("(none cited)")
        if self.unsupported:
            lines += ["", "## Unsupported claims (no source found)"]
            lines += [f"- {claim}" for claim in self.unsupported]
        return "\n".join(lines) + "\n"


class CitationBuilder:
    """Register sources once, cite them by stable 1-based numbers."""

    def __init__(self, sources: Iterable[Source] = ()) -> None:
        self._sources: list[Source] = []
        self._index: dict[str, int] = {}
        self.add_many(sources)

    @classmethod
    def from_hits(cls, hits: Iterable["Hit"]) -> "CitationBuilder":
        """Build from search hits: locator ``doc_id#chunk_id``, hit text
        as the snippet a claim must be covered by."""
        builder = cls()
        for hit in hits:
            builder.add(Source(
                title=hit.doc_id,
                locator=f"{hit.doc_id}#{hit.chunk_id}",
                snippet=hit.text,
            ))
        return builder

    def __len__(self) -> int:
        return len(self._sources)

    def add(self, source: Source) -> int:
        """Add a source; duplicates (same locator) reuse the first number.

        A duplicate that carries a snippet fills an empty first snippet,
        so re-adding a richer copy improves support checks in place.
        """
        key = source.locator.strip().lower()
        if key in self._index:
            n = self._index[key]
            existing = self._sources[n - 1]
            if not existing.snippet and source.snippet:
                self._sources[n - 1] = replace(existing, snippet=source.snippet)
            return n
        self._sources.append(source)
        self._index[key] = len(self._sources)
        return len(self._sources)

    def add_many(self, sources: Iterable[Source]) -> list[int]:
        return [self.add(s) for s in sources]

    @property
    def sources(self) -> list[Source]:
        return list(self._sources)

    def cite(self, sentence: str, *numbers: int) -> str:
        """Append ``[n]`` markers to a sentence, validating the numbers."""
        unique: list[int] = []
        for n in numbers:
            if isinstance(n, bool) or not isinstance(n, int) \
                    or not 1 <= n <= len(self._sources):
                raise ValueError(f"citation [{n}] has no registered source")
            if n not in unique:
                unique.append(n)
        marks = "".join(f"[{n}]" for n in unique)
        sentence = sentence.strip()
        if marks and sentence.endswith((".", "!", "?")):
            return f"{sentence[:-1]}{marks}{sentence[-1]}"
        return f"{sentence}{marks}"

    def support_scores(self, claim: str) -> list[tuple[int, float]]:
        """``(source_number, coverage)`` for every source, best first."""
        claim_tokens = _tokens(claim)
        if not claim_tokens:
            return [(i, 0.0) for i in range(1, len(self._sources) + 1)]
        scores = []
        for i, src in enumerate(self._sources, 1):
            covered = claim_tokens & _tokens(f"{src.title} {src.snippet}")
            scores.append((i, len(covered) / len(claim_tokens)))
        return sorted(scores, key=lambda pair: (-pair[1], pair[0]))

    def _guard_reasons(self, claim: str, source: Source) -> tuple[str, ...]:
        """Hard mismatches that disqualify a source however lexical it is."""
        reasons = []
        missing = _numbers(claim) - _numbers(f"{source.title} {source.snippet}")
        if missing:
            reasons.append(
                "number(s) not in source: " + ", ".join(sorted(missing)))
        claim_negated = _negated_terms(claim)
        source_negated = _negated_terms(source.snippet)
        asserted = _tokens(claim) - claim_negated
        if asserted & source_negated or \
                (claim_negated - source_negated) & _tokens(source.snippet):
            reasons.append("negation mismatch with source")
        return tuple(reasons)

    def sources_for(self, claim: str, min_overlap: float = 0.34,
                    max_sources: int = 2) -> list[int]:
        """Ranked source numbers supporting *claim* (possibly empty)."""
        if not 0.0 <= min_overlap <= 1.0:
            raise ValueError("min_overlap must be between 0 and 1")
        if max_sources < 1:
            raise ValueError("max_sources must be at least 1")
        chosen = []
        for n, score in self.support_scores(claim):
            if score < min_overlap or len(chosen) >= max_sources:
                break
            if self._guard_reasons(claim, self._sources[n - 1]):
                continue
            chosen.append(n)
        return chosen

    def best_source_for(self, claim: str, min_overlap: float = 0.34) -> int | None:
        """Return the source number whose snippet best covers the claim.

        Lexical coverage only (share of claim content-words present in the
        snippet/title). Below ``min_overlap`` -- or when the best lexical
        matches fail the number/negation guards -- the claim is
        unsupported.
        """
        chosen = self.sources_for(claim, min_overlap=min_overlap,
                                  max_sources=1)
        return chosen[0] if chosen else None

    def audit_claim(self, claim: str, min_overlap: float = 0.34,
                    max_sources: int = 1) -> ClaimAudit:
        """Full verdict for one claim, with reasons when unsupported."""
        claim = claim.strip()
        scores = self.support_scores(claim)
        best = scores[0][1] if scores else 0.0
        chosen = self.sources_for(claim, min_overlap=min_overlap,
                                  max_sources=max_sources)
        if chosen:
            return ClaimAudit(claim, tuple(chosen), best, True)
        reasons: list[str] = []
        if not self._sources:
            reasons.append("no sources registered")
        elif not _tokens(claim):
            reasons.append("no content words to match")
        elif best < min_overlap:
            reasons.append(
                f"best coverage {best:.2f} below {min_overlap:.2f}")
        else:  # lexically close, but every close source failed a guard
            for n, score in scores:
                if score >= min_overlap:
                    reasons.extend(self._guard_reasons(
                        claim, self._sources[n - 1]))
            reasons = list(dict.fromkeys(reasons)) or ["unsupported"]
        return ClaimAudit(claim, (), best, False, tuple(reasons))

    def build_answer(self, sentences: list[str],
                     min_overlap: float = 0.34,
                     max_sources: int = 1) -> CitedAnswer:
        """Auto-cite each sentence; flag sentences no source supports."""
        cited, unsupported, audits = [], [], []
        for sentence in sentences:
            if not sentence.strip():
                continue
            audit = self.audit_claim(sentence, min_overlap=min_overlap,
                                     max_sources=max_sources)
            audits.append(audit)
            if audit.supported:
                cited.append(self.cite(sentence, *audit.source_numbers))
            else:
                unsupported.append(sentence.strip())
                cited.append(sentence.strip())
        return CitedAnswer(" ".join(cited), self.sources, unsupported, audits)

    def build_answer_from_text(self, text: str,
                               min_overlap: float = 0.34,
                               max_sources: int = 1) -> CitedAnswer:
        """Split *text* into sentences, then cite/flag each one."""
        return self.build_answer(split_sentences(text),
                                 min_overlap=min_overlap,
                                 max_sources=max_sources)

    def verify(self, text: str) -> CitationCheck:
        """Check markers already in *text* against the registered sources.

        Flags unknown numbers (``[9]`` with only 3 sources) and sentences
        carrying no marker at all -- the two ways a hand-written or
        model-written answer silently breaks its citation contract.
        """
        cited: list[int] = []
        for raw in _MARKER.findall(text):
            if int(raw) not in cited:
                cited.append(int(raw))
        unknown = tuple(n for n in cited if not 1 <= n <= len(self._sources))
        uncited = tuple(
            s for s in split_sentences(text) if not _MARKER.search(s))
        return CitationCheck(tuple(cited), unknown, uncited)
