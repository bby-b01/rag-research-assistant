import json

from pathlib import Path
from time import perf_counter
from statistics import mean
from hashlib import sha256

from fastembed import TextEmbedding

from embedding import (
    create_embedding_model,
    embed_query,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSIONS
)
from vector_index import VectorIndex
from evaluation_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k
)

K_VALUES = (1, 3, 5)

def retrieve_case(
    case: dict,
    index: VectorIndex,
    model: TextEmbedding,
    top_k: int = 5
) -> tuple[list[dict], float]:

    start = perf_counter()

    question = case["question"]

    query_vector = embed_query(question, model)

    results = index.search(query_vector, top_k=top_k)

    elapsed_ms = (perf_counter() - start) * 1000

    return results, elapsed_ms

def load_cases(path: Path, index: VectorIndex) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))

    if not cases:
        raise ValueError("Evaluation dataset is empty")

    for case in cases:
        relevant_ids = case["relevant_chunk_ids"]

        if case["answerable"] != bool(relevant_ids):
            raise ValueError(
                f"Inconsistent evaluation case: {case['id']}"
            )

        for chunk_id in relevant_ids:
            try:
                index.get_record(chunk_id)
            except KeyError as error:
                raise ValueError(
                    f"Expected chunk not found: {chunk_id}"
                ) from error

    return cases


def score_results(
    case: dict,
    results: list[dict],
    k: int
) -> dict | None:

    if not case["answerable"]:
        return None

    retrieved_ids = [
        result["chunk_id"] for result in results
    ]

    relevant_ids = set(case["relevant_chunk_ids"])

    return {
        "precision": precision_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "recall": recall_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "reciprocal_rank": reciprocal_rank_at_k(
            retrieved_ids, relevant_ids, k
        )
    }

def main():
    index_path = Path("indexes/engineering.json")
    cases_path = Path("evaluation_cases.json")
    output_path = Path(
        "evaluation_results/retrieval_baseline.json"
    )

    index = VectorIndex.load(index_path)

    index.validate_compatibility(
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DIMENSIONS
    )

    cases = load_cases(cases_path, index)
    model = create_embedding_model()

    metrics_by_k = {
        k: [] for k in K_VALUES
    }

    case_results = []
    latencies = []

    for case in cases:
        results, elapsed_ms = retrieve_case(
            case, index, model, top_k=max(K_VALUES)
        )

        latencies.append(elapsed_ms)

        scores = {}

        for k in K_VALUES:
            metrics = score_results(case, results, k)

            if metrics is not None:
                metrics_by_k[k].append(metrics)
                scores[str(k)] = metrics

        retrieved_ids = [
            result["chunk_id"] for result in results
        ]

        case_results.append({
            "id": case["id"],
            "question": case["question"],
            "answerable": case["answerable"],
            "retrieved_chunk_ids": retrieved_ids,
            "retrieval_ms": elapsed_ms,
            "metrics": scores
        })

        print(f"\n{case['id']}: {case['question']}")
        print("Retrieved:", retrieved_ids)
        print(f"Retrieval time: {elapsed_ms:.2f} ms")

    summary = {}

    print("\nRETRIEVAL EVALUATION")
    print("K | Precision | Recall | MRR")

    for k, metrics in metrics_by_k.items():
        summary[str(k)] = {
            "precision": mean(
                item["precision"] for item in metrics
            ),
            "recall": mean(
                item["recall"] for item in metrics
            ),
            "mrr": mean(
                item["reciprocal_rank"] for item in metrics
            )
        }

        values = summary[str(k)]

        print(
            f"{k} | "
            f"{values['precision']:.4f} | "
            f"{values['recall']:.4f} | "
            f"{values['mrr']:.4f}"
        )

    report = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "dimensions": EMBEDDING_DIMENSIONS,
        "indexed_chunks": len(index),
        "index_sha256": sha256(
            index_path.read_bytes()
        ).hexdigest(),
        "dataset_sha256": sha256(
            cases_path.read_bytes()
        ).hexdigest(),
        "total_questions": len(cases),
        "answerable_questions": sum(
            case["answerable"] for case in cases
        ),
        "mean_retrieval_ms": mean(latencies),
        "summary": summary,
        "cases": case_results
    }

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(f"\nMean retrieval time: {mean(latencies):.2f} ms")
    print("Report saved:", output_path)


if __name__ == "__main__":
    main()
