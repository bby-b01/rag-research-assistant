import unittest
from unittest.mock import Mock

from embedding import embed_chunks, embed_query


class TestEmbedding(unittest.TestCase):

    def setUp(self):
        self.model = Mock()

        self.vector = Mock()
        self.vector.tolist.return_value = [0.6, 0.8]

    def test_embed_chunks(self):
        chunks = [
            {
                "chunk_id": "DOC-001-TEXT-C001",
                "page": None,
                "text": "Test document"
            }
        ]

        self.model.passage_embed.return_value = iter([self.vector])

        records = embed_chunks(chunks, self.model)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["embedding"], [0.6, 0.8])
        self.assertEqual(
            records[0]["chunk_id"], "DOC-001-TEXT-C001"
        )
        self.assertEqual(records[0]["text"], "Test document")
        self.assertIsNone(records[0]["page"])
        self.assertNotIn("embedding", chunks[0])

        self.model.passage_embed.assert_called_once_with(
            ["Test document"]
        )

    def test_empty_chunks(self):
        self.assertEqual(embed_chunks([], self.model), [])
        self.model.passage_embed.assert_not_called()

    def test_embedding_count_mismatch(self):
        self.model.passage_embed.return_value = iter([])

        with self.assertRaises(ValueError):
            embed_chunks([{"text": "Test"}], self.model)

    def test_embed_query(self):
        self.model.query_embed.return_value = iter([self.vector])

        result = embed_query("  Test query  ", self.model)

        self.assertEqual(result, [0.6, 0.8])
        self.model.query_embed.assert_called_once_with("Test query")

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            embed_query("", self.model)

        self.model.query_embed.assert_not_called()

    def test_whitespace_query(self):
        with self.assertRaises(ValueError):
            embed_query("   ", self.model)

        self.model.query_embed.assert_not_called()