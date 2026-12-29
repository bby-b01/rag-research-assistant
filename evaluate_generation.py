import json

from pathlib import Path
from hashlib import sha256
from time import perf_counter
from statistics import mean

from embedding import (
    create_embedding_model,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSIONS
)
from generation import GENERATION_MODEL_NAME
from vector_index import VectorIndex
from rag import answer_from_results
from prompting import build_context
from evaluate_retrieval import load_cases, retrieve_case


TOP_K = 3


def evaluate_case(case, index, model):
    results, retrieval_ms = retrieve_case(
        case, index, model, top_k=TOP_K
    )

    retrieved_ids = [
        result["chunk_id"] for result in results
    ]

    relevant_ids = set(case["relevant_chunk_ids"])

    record = {
        "id": case["id"],
        "question": case["question"],
        "expected_answer": case["expected_answer"],
        "answerable": case["answerable"],
        "retrieved_chunk_ids": retrieved_ids,
        "evidence": build_context(results),
        "retrieval_ms": retrieval_ms
    }

    start = perf_counter()

    try:
        response = answer_from_results(
            case["question"], results
        )

        record["response"] = response
        record["error"] = None

        record["abstention_correct"] = (
            response["insufficient_evidence"]
            == (not case["answerable"])
        )

        if case["answerable"]:
            cited_ids = set(response["citations"])

            record["gold_citation_coverage"] = (
                len(cited_ids & relevant_ids)
                / len(relevant_ids)
            )
        else:
            record["gold_citation_coverage"] = None

    except (ValueError, RuntimeError) as error:
        record["response"] = None
        record["error"] = str(error)
        record["abstention_correct"] = False

        record["gold_citation_coverage"] = (
            0.0 if case["answerable"] else None
        )

    record["generation_ms"] = (
        perf_counter() - start
    ) * 1000

    record["total_ms"] = (
        retrieval_ms + record["generation_ms"]
    )

    return record


def main():
    index_path = Path("indexes/engineering.json")
    cases_path = Path("evaluation_cases.json")
    output_path = Path(
        "evaluation_results/generation_baseline.json"
    )

    index = VectorIndex.load(index_path)

    index.validate_compatibility(
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DIMENSIONS
    )

    cases = load_cases(cases_path, index)
    model = create_embedding_model()

    records = []

    for case in cases:
        record = evaluate_case(case, index, model)
        records.append(record)

        print(f"\n{record['id']}: {record['question']}")
        print("Expected:", record["expected_answer"])

        response = record["response"]

        if response is None:
            print("ERROR:", record["error"])
        else:
            print("Answer:", response["answer"])
            print("Citations:", response["citations"])
            print(
                "Insufficient evidence:",
                response["insufficient_evidence"]
            )

        print(
            "Correct abstention decision:",
            record["abstention_correct"]
        )

        print(
            "Gold citation coverage:",
            record["gold_citation_coverage"]
        )

        print(
            f"Total latency: {record['total_ms']:.2f} ms"
        )

    completed = [
        record for record in records
        if record["error"] is None
    ]

    citation_coverage = [
        record["gold_citation_coverage"]
        for record in records
        if record["answerable"]
    ]

    summary = {
        "total_questions": len(records),
        "completed_questions": len(completed),
        "failed_questions": len(records) - len(completed),
        "abstention_decision_accuracy": mean(
            record["abstention_correct"]
            for record in records
        ),
        "mean_gold_citation_coverage": mean(
            citation_coverage
        ),
        "mean_retrieval_ms": mean(
            record["retrieval_ms"] for record in records
        ),
        "mean_generation_ms": mean(
            record["generation_ms"] for record in records
        ),
        "mean_total_ms": mean(
            record["total_ms"] for record in records
        )
    }

    report = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "generation_model": GENERATION_MODEL_NAME,
        "top_k": TOP_K,
        "indexed_chunks": len(index),
        "index_sha256": sha256(
            index_path.read_bytes()
        ).hexdigest(),
        "dataset_sha256": sha256(
            cases_path.read_bytes()
        ).hexdigest(),
        "summary": summary,
        "cases": records
    }

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nGENERATION EVALUATION")
    print(json.dumps(summary, indent=2))
    print("Report saved:", output_path)


if __name__ == "__main__":
    main()