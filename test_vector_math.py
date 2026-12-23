import unittest

from vector_math import (
    dot_product,
    magnitude,
    normalize,
    cosine_similarity
)


class TestVectorMath(unittest.TestCase):

    def test_dot_product(self):
        self.assertAlmostEqual(
            dot_product([3.0, 4.0], [4.0, 3.0]), 24.0
        )

    def test_empty_vectors(self):
        with self.assertRaises(ValueError):
            dot_product([], [])

    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            dot_product([1.0, 2.0], [1.0])

    def test_magnitude(self):
        self.assertAlmostEqual(magnitude([3.0, 4.0]), 5.0)

    def test_zero_magnitude(self):
        self.assertEqual(magnitude([0.0, 0.0]), 0.0)

    def test_normalization(self):
        vector = [3.0, 4.0]
        normalized = normalize(vector)

        self.assertEqual(normalized, [0.6, 0.8])
        self.assertAlmostEqual(magnitude(normalized), 1.0)
        self.assertEqual(vector, [3.0, 4.0])

    def test_normalize_zero_vector(self):
        with self.assertRaises(ValueError):
            normalize([0.0, 0.0])

    def test_cosine_similarity(self):
        self.assertAlmostEqual(
            cosine_similarity([3.0, 4.0], [4.0, 3.0]), 0.96
        )

    def test_identical_vectors(self):
        self.assertAlmostEqual(
            cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0
        )

    def test_orthogonal_vectors(self):
        self.assertAlmostEqual(
            cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0
        )

    def test_opposite_vectors(self):
        self.assertAlmostEqual(
            cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0
        )

    def test_scaled_vectors(self):
        self.assertAlmostEqual(
            cosine_similarity([3.0, 4.0], [6.0, 8.0]), 1.0
        )

    def test_zero_vector_similarity(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1.0, 0.0], [0.0, 0.0])