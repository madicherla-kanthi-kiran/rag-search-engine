import json
import unittest

from ragsearch import SearchEngine, split_sentences
from ragsearch.citations import CitationBuilder, Source


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.b = CitationBuilder()
        self.b.add(Source("TF-IDF notes", "corpus/tfidf.txt",
                          "TF-IDF weights rare terms higher than common terms."))
        self.b.add(Source("Rank fusion", "https://example.com/fusion",
                          "Reciprocal rank fusion merges ranked lists without scores."))

    def test_duplicate_locator_reuses_number(self):
        self.assertEqual(self.b.add(Source("Copy", "CORPUS/TFIDF.TXT")), 1)
        self.assertEqual(len(self.b.sources), 2)

    def test_cite_places_marker_before_punctuation(self):
        self.assertEqual(self.b.cite("Rare terms weigh more.", 1),
                         "Rare terms weigh more[1].")

    def test_cite_rejects_unknown_number(self):
        with self.assertRaises(ValueError):
            self.b.cite("Nope.", 9)

    def test_build_answer_cites_and_flags_unsupported(self):
        ans = self.b.build_answer([
            "TF-IDF weights rare terms higher.",
            "Rank fusion merges ranked lists.",
            "Quantum computers cure every disease instantly.",
        ])
        self.assertIn("[1]", ans.text)
        self.assertIn("[2]", ans.text)
        self.assertFalse(ans.fully_supported)
        self.assertEqual(len(ans.unsupported), 1)

    def test_render_markdown_sources_and_links(self):
        md = self.b.build_answer(["TF-IDF weights rare terms higher."]).render_markdown()
        self.assertIn("## Sources", md)
        self.assertIn("[Rank fusion](https://example.com/fusion)", md)
        self.assertIn("`corpus/tfidf.txt`", md)


class DeepenedCitationTests(unittest.TestCase):
    def setUp(self):
        self.b = CitationBuilder([
            Source("Accuracy report", "reports/acc.txt",
                   "The model reached 70% accuracy on the test set."),
            Source("Fusion notes", "notes/fusion.txt",
                   "Rank fusion merges ranked lists without raw scores."),
            Source("Query cache", "notes/cache.txt",
                   "The cache merges ranked lists for repeated queries."),
        ])

    def test_source_rejects_empty_title_or_locator(self):
        with self.assertRaises(ValueError):
            Source("  ", "x.txt")
        with self.assertRaises(ValueError):
            Source("Title", " ")

    def test_duplicate_with_snippet_fills_empty_first(self):
        b = CitationBuilder([Source("Doc", "a.txt")])
        self.assertEqual(b.add(Source("Doc copy", "A.TXT", "rare terms weigh more")), 1)
        self.assertEqual(b.sources[0].snippet, "rare terms weigh more")
        self.assertEqual(len(b), 1)

    def test_cite_dedupes_and_rejects_bool(self):
        self.assertEqual(self.b.cite("Fusion merges lists.", 2, 2), "Fusion merges lists[2].")
        with self.assertRaises(ValueError):
            self.b.cite("Nope.", True)

    def test_invented_number_is_unsupported_despite_overlap(self):
        ans = self.b.build_answer(["The model reached 90% accuracy on the test set."])
        self.assertFalse(ans.fully_supported)
        self.assertIn("90", ans.audits[0].reasons[0])

    def test_matching_number_is_supported(self):
        ans = self.b.build_answer(["The model reached 70% accuracy."])
        self.assertTrue(ans.fully_supported)
        self.assertIn("[1]", ans.text)

    def test_negation_flip_is_unsupported(self):
        ans = self.b.build_answer(
            ["Rank fusion notes say fusion merges ranked lists with raw scores."])
        # source says "without raw scores": lexical match, flipped meaning
        self.assertFalse(ans.fully_supported)
        self.assertTrue(any("negation" in r for r in ans.audits[0].reasons))

    def test_multi_source_citation_ranked(self):
        ans = self.b.build_answer(
            ["Fusion merges ranked lists."], max_sources=2)
        self.assertEqual(ans.audits[0].source_numbers, (2, 3))
        self.assertIn("[2][3]", ans.text)

    def test_audit_reasons_and_coverage(self):
        ans = self.b.build_answer([
            "The model reached 70% accuracy.",
            "Quantum computers cure every disease instantly.",
            "   ",
        ])
        self.assertEqual(len(ans.audits), 2)  # blank sentence skipped
        self.assertEqual(ans.coverage, 0.5)
        self.assertTrue(ans.audits[1].reasons)
        json.dumps(ans.to_dict())  # JSON-serialisable

    def test_no_sources_registered_reason(self):
        audit = CitationBuilder().audit_claim("Anything at all here.")
        self.assertFalse(audit.supported)
        self.assertEqual(audit.reasons, ("no sources registered",))

    def test_invalid_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            self.b.sources_for("x", min_overlap=1.5)
        with self.assertRaises(ValueError):
            self.b.sources_for("x", max_sources=0)

    def test_verify_flags_unknown_and_uncited(self):
        check = self.b.verify("Fusion merges lists[2]. Accuracy was 90%[9]. No marker here.")
        self.assertFalse(check.valid)
        self.assertEqual(check.unknown_numbers, (9,))
        self.assertEqual(check.uncited_sentences, ("No marker here.",))
        self.assertTrue(self.b.verify("Fusion merges lists[2].").valid)

    def test_split_sentences_keeps_decimals(self):
        self.assertEqual(
            split_sentences("CGPA is 8.5 today. Fusion merges lists! Really?"),
            ["CGPA is 8.5 today.", "Fusion merges lists!", "Really?"])
        self.assertEqual(split_sentences("  "), [])

    def test_build_answer_from_text(self):
        ans = self.b.build_answer_from_text(
            "The model reached 70% accuracy. Aliens built the cache.")
        self.assertIn("[1]", ans.text)
        self.assertEqual(len(ans.unsupported), 1)

    def test_render_only_cited_and_snippets_escapes_title(self):
        b = CitationBuilder([
            Source("Report [draft]", "https://example.com/a b(1)", "rare terms"),
            Source("Unused", "unused.txt", "nothing"),
        ])
        md = b.build_answer(["Rare terms here."]).render_markdown(
            only_cited=True, include_snippets=True)
        self.assertIn("Report \\[draft\\]", md)
        self.assertIn("https://example.com/a%20b%281%29", md)
        self.assertNotIn("Unused", md)
        self.assertIn("> rare terms", md)

    def test_from_hits_end_to_end(self):
        engine = SearchEngine()
        engine.index({
            "tfidf.txt": "TF-IDF weights rare terms higher than common terms.",
            "fusion.txt": "Reciprocal rank fusion merges ranked lists.",
        })
        hits = engine.search("rare terms weights", k=2)
        builder = CitationBuilder.from_hits(hits)
        self.assertTrue(all("#" in s.locator for s in builder.sources))
        ans = builder.build_answer(["TF-IDF weights rare terms higher."])
        self.assertTrue(ans.fully_supported)


if __name__ == "__main__":
    unittest.main()
