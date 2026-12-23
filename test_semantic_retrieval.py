import unittest
from unittest.mock import Mock

from semantic_retrieval import rank_embeddings, semantic_retrieve


class TestSemanticRetrieval(unittest.TestCase):

    def setUp(self):
        self.records = [
            {"id": "A", "embedding": [0.0, 1.0]},
            {"id": "B", "embedding": [1.0, 0.0]},
            {"id": "C", "embedding": [-1.0, 0.0]}
        ]

        self.query_vector = [1.0, 0.0]

    def test_ranking(self):
        results = rank_embeddings(
            self.query_vector, self.records
        )

        self.assertEqual(
            [result["id"] for result in results],
            ["B", "A", "C"]
        )

    def test_scores(self):
        results = rank_embeddings(
            self.query_vector, self.records
        )

        self.assertEqual(
            [result["score"] for result in results],
            [1.0, 0.0, -1.0]
        )

    def test_top_k(self):
        results = rank_embeddings(
            self.query_vector, self.records, top_k=2
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["id"], "B")

    def test_invalid_top_k(self):
        self.assertEqual(
            rank_embeddings(
                self.query_vector, self.records, top_k=0
            ),
            []
        )

    def test_empty_records(self):
        self.assertEqual(
            rank_embeddings(self.query_vector, []), []
        )

    def test_record_preservation(self):
        rank_embeddings(self.query_vector, self.records)

        for record in self.records:
            self.assertNotIn("score", record)

    def test_semantic_retrieve(self):
        model = Mock()
        vector = Mock()
        vector.tolist.return_value = self.query_vector

        model.query_embed.return_value = iter([vector])

        results = semantic_retrieve(
            "Test query", self.records, model, top_k=1
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "B")

    def test_empty_query(self):
        model = Mock()

        self.assertEqual(
            semantic_retrieve("   ", self.records, model),
            []
        )

        model.query_embed.assert_not_called()