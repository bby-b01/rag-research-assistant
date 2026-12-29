import unittest

from evaluation_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k
)


class TestEvaluationMetrics(unittest.TestCase):

    def test_known_scores(self):
        retrieved = ["X", "A", "B"]
        relevant = {"A", "B", "C", "D"}

        self.assertAlmostEqual(
            precision_at_k(retrieved, relevant, 3), 2 / 3
        )
        self.assertAlmostEqual(
            recall_at_k(retrieved, relevant, 3), 0.5
        )
        self.assertAlmostEqual(
            reciprocal_rank_at_k(retrieved, relevant, 3), 0.5
        )

    def test_perfect_retrieval(self):
        retrieved = ["A", "B", "C"]
        relevant = {"A", "B", "C"}

        self.assertEqual(precision_at_k(retrieved, relevant, 3), 1.0)
        self.assertEqual(recall_at_k(retrieved, relevant, 3), 1.0)
        self.assertEqual(reciprocal_rank_at_k(retrieved, relevant, 3), 1.0)

    def test_no_matches(self):
        retrieved = ["X", "Y", "Z"]
        relevant = {"A", "B"}

        self.assertEqual(precision_at_k(retrieved, relevant, 3), 0.0)
        self.assertEqual(recall_at_k(retrieved, relevant, 3), 0.0)
        self.assertEqual(reciprocal_rank_at_k(retrieved, relevant, 3), 0.0)

    def test_cutoff(self):
        retrieved = ["X", "Y", "A"]
        relevant = {"A"}

        self.assertEqual(precision_at_k(retrieved, relevant, 2), 0.0)
        self.assertEqual(recall_at_k(retrieved, relevant, 2), 0.0)
        self.assertEqual(reciprocal_rank_at_k(retrieved, relevant, 2), 0.0)

    def test_duplicate_ids(self):
        retrieved = ["A", "A", "B"]
        relevant = {"A", "B"}

        self.assertAlmostEqual(
            precision_at_k(retrieved, relevant, 3), 2 / 3
        )
        self.assertEqual(recall_at_k(retrieved, relevant, 3), 1.0)

    def test_fewer_than_k(self):
        retrieved = ["A"]
        relevant = {"A", "B"}

        self.assertAlmostEqual(
            precision_at_k(retrieved, relevant, 3), 1 / 3
        )
        self.assertEqual(recall_at_k(retrieved, relevant, 3), 0.5)

    def test_no_relevant_ids(self):
        with self.assertRaises(ValueError):
            recall_at_k(["A", "B"], set(), 2)

    def test_invalid_k(self):
        for metric in [
            precision_at_k,
            recall_at_k,
            reciprocal_rank_at_k
        ]:
            for k in [0, -1]:
                with self.subTest(metric=metric.__name__, k=k):
                    with self.assertRaises(ValueError):
                        metric(["A"], {"A"}, k)


if __name__ == "__main__":
    unittest.main()