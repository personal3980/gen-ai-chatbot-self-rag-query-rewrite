"""Offline behavioral tests: no API keys, network calls, or paid requests."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from config import PDF_DIR, Services
from ingest import chunks, document_records
from rag import Answer, Chatbot, Queries, Rank, REFUSAL, Review, validate_answer


PASSAGE = {"parent_id": "policy-1", "parent_text": "Employees have 12 days of leave.",
           "source": "test.pdf", "page": 1, "score": 0.9}


class FakeServices:
    embedding_model = "text-embedding-3-small"
    namespace = "test"

    def __init__(self, supported=True):
        self.supported = supported
        self.query_limits = []
        self.index = self

    def embed(self, queries):
        return [[0.1] for _ in queries]

    def search(self, **kwargs):
        self.query_limits.append(kwargs["top_k"])
        return [SimpleNamespace(metadata=PASSAGE, score=0.9)]

    def structured(self, instruction, payload, schema):
        if schema is Queries:
            return Queries(queries=["annual leave policy"])
        if schema is Rank:
            return Rank(parent_ids=["policy-1", "invented-id", "policy-1"])
        if schema is Answer:
            return Answer(answerable=True, answer="12 days", source_ids=["policy-1"])
        return Review(supported=self.supported, answers_question=True, feedback="Check leave policy.")


class PipelineTests(unittest.TestCase):
    def make_bot(self, supported=True):
        bot = Chatbot.__new__(Chatbot)
        bot.services = FakeServices(supported)
        bot.corpus = "test-corpus"
        return bot

    def test_document_api_preserves_vectors_metadata_and_filters(self):
        services = Services.__new__(Services)
        services.namespace = "test"
        services.vector_field = "embedding"
        services.index = Mock()
        services.upsert([{"id": "child-1", "values": [0.1], "metadata": PASSAGE}])
        stored = services.index.documents.upsert.call_args.kwargs["documents"][0]
        self.assertEqual(stored["embedding"], [0.1])
        self.assertEqual(stored["parent_text"], PASSAGE["parent_text"])
        match = Mock(score=0.9)
        match.to_dict.return_value = {**PASSAGE, "_id": "internal-child-id"}
        services.index.documents.search.return_value = SimpleNamespace(matches=[match])
        results = services.search([0.1], 8, {"corpus_id": {"$eq": "test"}})
        self.assertEqual(results[0].metadata["source"], "test.pdf")
        self.assertNotIn("_id", results[0].metadata)
        self.assertEqual(services.index.documents.search.call_args.kwargs["filter"],
                         {"corpus_id": {"$eq": "test"}})

    def test_actual_pdfs_have_parent_child_metadata(self):
        paths = list(PDF_DIR.glob("*.pdf"))
        self.assertEqual(len(paths), 2)
        for path in paths:
            records = document_records(path)
            self.assertTrue(records)
            self.assertEqual(len(records), len({record["id"] for record in records}))
            for record in records:
                metadata = record["metadata"]
                self.assertIn(metadata["child_text"], metadata["parent_text"])
                self.assertGreaterEqual(metadata["page"], 1)
                self.assertLess(len(str(metadata).encode()), 40000)

    def test_chunks_cover_text(self):
        text = "abcdefghijklmnopqrstuvwxyz"
        pieces = list(chunks(text, 10, 2))
        covered = set()
        for offset, piece in pieces:
            covered.update(range(offset, offset + len(piece)))
        self.assertEqual(covered, set(range(len(text))))
        with self.assertRaises(ValueError):
            list(chunks(text, 10, 10))

    def test_rejects_fabricated_or_missing_citations(self):
        for text, ids in [("12 days", ["policy-1"]), ("12 [fake]", ["fake"]),
                          ("12 [policy-1]", [])]:
            self.assertFalse(validate_answer(Answer(answerable=True, answer=text, source_ids=ids), [PASSAGE]))

    def test_success_returns_only_real_deduplicated_sources(self):
        result = self.make_bot().ask("How much leave?")
        self.assertEqual(len(result["trace"]), 1)
        self.assertIn("[policy-1]", result["answer"])
        self.assertEqual([source["parent_id"] for source in result["sources"]], ["policy-1"])

    def test_failed_review_retries_then_abstains(self):
        bot = self.make_bot(False)
        result = bot.ask("How much leave?")
        self.assertEqual(result["answer"], REFUSAL)
        self.assertEqual(len(result["trace"]), 3)
        self.assertEqual(sorted(set(bot.services.query_limits)), [8, 12, 16])
        self.assertEqual(result["sources"], [])

    def test_no_matches_abstains(self):
        bot = self.make_bot()
        with patch.object(bot.services, "search", return_value=[]):
            result = bot.ask("What is the weather?")
        self.assertEqual(result["answer"], REFUSAL)
        self.assertEqual(len(result["trace"]), 3)


if __name__ == "__main__":
    unittest.main()
