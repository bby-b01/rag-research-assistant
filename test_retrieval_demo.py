import unittest
from copy import deepcopy

from retrieval_demo import documents, tokenize, relevance_score, retrieve


class TestRetrieval(unittest.TestCase):

    def test_tokenize(self):
        result = tokenize("PWM, pwm! Duty CYCLE.")
        self.assertEqual(result, {"pwm", "duty", "cycle"})

    def test_relevance_score(self):
        result = relevance_score(
            "PWM duty cycle",
            documents[2]["text"]
        )
        self.assertEqual(result, 3)

    def test_ranking(self):
        results = retrieve("digital circuits", documents)

        self.assertEqual(results[0]["id"], "DOC-002")
        self.assertEqual(results[0]["score"], 2)
        self.assertEqual(results[1]["id"], "DOC-001")
        self.assertEqual(results[1]["score"], 1)
        self.assertEqual(len(results), 2)

    def test_top_k(self):
        results = retrieve("digital circuits", documents, top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "DOC-002")

    def test_unrelated_query(self):
        results = retrieve("quantum entanglement", documents)
        self.assertEqual(results, [])

    def test_empty_query(self):
        results = retrieve("", documents)
        self.assertEqual(results, [])

    def test_invalid_top_k(self):
        self.assertEqual(retrieve("PWM", documents, top_k=0), [])
        self.assertEqual(retrieve("PWM", documents, top_k=-1), [])

    def test_document_preservation(self):
        original = deepcopy(documents)

        retrieve("PWM", documents)

        self.assertEqual(documents, original)


if __name__ == "__main__":
    unittest.main()