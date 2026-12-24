import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from vector_index import VectorIndex


class TestVectorIndex(unittest.TestCase):

    def setUp(self):
        self.index = VectorIndex(2, "synthetic-test")

        self.records = [
            {"chunk_id": "A", "id": "DOC-001", "page": 1,
             "embedding": [1.0, 0.0]},
            {"chunk_id": "B", "id": "DOC-001", "page": 2,
             "embedding": [0.0, 1.0]},
            {"chunk_id": "C", "id": "DOC-002", "page": 2,
             "embedding": [-1.0, 0.0]}
        ]

        for record in self.records:
            self.index.add_record(record)

    def test_invalid_configuration(self):
        for dimensions in [0, -1, "2", True]:
            with self.subTest(dimensions=dimensions):
                with self.assertRaises(ValueError):
                    VectorIndex(dimensions, "model")

        with self.assertRaises(ValueError):
            VectorIndex(2, "")

    def test_add_and_lookup(self):
        self.assertEqual(len(self.index), 3)
        self.assertEqual(
            self.index.get_record("A"), self.records[0]
        )

    def test_missing_lookup(self):
        with self.assertRaises(KeyError):
            self.index.get_record("UNKNOWN")

    def test_empty_index(self):
        index = VectorIndex(2, "synthetic-test")
        self.assertEqual(len(index), 0)
        self.assertEqual(index.search([1.0, 0.0]), [])

    def test_duplicate_record(self):
        with self.assertRaises(ValueError):
            self.index.add_record(self.records[0])

        self.assertEqual(len(self.index), 3)

    def test_invalid_record(self):
        with self.assertRaises(ValueError):
            self.index.add_record({
                "embedding": [1.0, 0.0]
            })

    def test_invalid_vectors(self):
        invalid_vectors = [
            [],
            [1.0],
            [0.0, 0.0],
            ["invalid", 1.0],
            [float("nan"), 1.0],
            [float("inf"), 1.0],
            "invalid"
        ]

        for vector in invalid_vectors:
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    self.index.add_record({
                        "chunk_id": "INVALID",
                        "embedding": vector
                    })

    def test_record_preservation(self):
        self.records[0]["embedding"][0] = 99.0
        retrieved = self.index.get_record("A")
        retrieved["embedding"][0] = 50.0

        results = self.index.search([1.0, 0.0])
        results[0]["embedding"][0] = 25.0

        self.assertEqual(
            self.index.get_record("A")["embedding"],
            [1.0, 0.0]
        )

    def test_search_ranking(self):
        results = self.index.search([1.0, 0.0])

        self.assertEqual(
            [r["chunk_id"] for r in results],
            ["A", "B", "C"]
        )

        self.assertEqual(
            [r["score"] for r in results],
            [1.0, 0.0, -1.0]
        )

    def test_top_k(self):
        self.assertEqual(
            len(self.index.search([1.0, 0.0], top_k=1)),
            1
        )

        self.assertEqual(
            self.index.search([1.0, 0.0], top_k=0),
            []
        )

    def test_metadata_filter(self):
        results = self.index.search(
            [1.0, 0.0],
            filters={"id": "DOC-001", "page": 2}
        )

        self.assertEqual(
            [r["chunk_id"] for r in results],
            ["B"]
        )

    def test_filter_no_matches(self):
        self.assertEqual(
            self.index.search(
                [1.0, 0.0],
                filters={"id": "UNKNOWN"}
            ),
            []
        )

        self.assertEqual(
            self.index.search(
                [1.0, 0.0],
                filters={"missing_field": None}
            ),
            []
        )

    def test_invalid_query_vector(self):
        with self.assertRaises(ValueError):
            self.index.search([1.0])

        with self.assertRaises(ValueError):
            self.index.search([0.0, 0.0])

    def test_model_compatibility(self):
        self.index.validate_compatibility(
            "synthetic-test", 2
        )

        with self.assertRaises(ValueError):
            self.index.validate_compatibility(
                "different-model", 2
            )

        with self.assertRaises(ValueError):
            self.index.validate_compatibility(
                "synthetic-test", 384
            )

    def test_save_and_load(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"

            self.index.save(path)
            restored = VectorIndex.load(path)

            self.assertEqual(len(restored), 3)
            self.assertEqual(restored.dimensions, 2)
            self.assertEqual(
                restored.model_name, "synthetic-test"
            )
            self.assertEqual(
                restored.search([1.0, 0.0]),
                self.index.search([1.0, 0.0])
            )

    def test_missing_index_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing.json"

            with self.assertRaises(FileNotFoundError):
                VectorIndex.load(path)

    def test_invalid_json(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text("Invalid JSON", encoding="utf-8")

            with self.assertRaises(ValueError):
                VectorIndex.load(path)

    def test_unsupported_schema(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"

            path.write_text(
                json.dumps({"schema_version": 999}),
                encoding="utf-8"
            )

            with self.assertRaises(ValueError):
                VectorIndex.load(path)

    def test_invalid_saved_records(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"

            payload = {
                "schema_version": 1,
                "dimensions": 2,
                "model_name": "synthetic-test",
                "records": "invalid"
            }

            path.write_text(
                json.dumps(payload), encoding="utf-8"
            )

            with self.assertRaises(ValueError):
                VectorIndex.load(path)

    def test_invalid_restored_vector(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"

            payload = {
                "schema_version": 1,
                "dimensions": 2,
                "model_name": "synthetic-test",
                "records": [
                    {
                        "chunk_id": "A",
                        "embedding": [1.0]
                    }
                ]
            }

            path.write_text(
                json.dumps(payload), encoding="utf-8"
            )

            with self.assertRaises(ValueError):
                VectorIndex.load(path)