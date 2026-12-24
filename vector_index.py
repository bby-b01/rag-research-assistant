import json
import math
from pathlib import Path
from copy import deepcopy
from semantic_retrieval import rank_embeddings

class VectorIndex:

    def __init__(self, dimensions: int, model_name: str):
        if type(dimensions) is not int or dimensions <= 0:
            raise ValueError("Dimensions must be a positive integer")

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model name must be a nonempty string")

        self.dimensions = dimensions
        self.model_name = model_name
        self._records = {}

    def __len__(self) -> int:
        return len(self._records)

    def add_record(self, record: dict) -> None:
        if not isinstance(record, dict):
            raise ValueError("Record must be a dictionary")

        chunk_id = record.get("chunk_id")
        embedding = record.get("embedding")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Chunk ID must be a nonempty string")

        self._validate_vector(embedding)

        if chunk_id in self._records:
            raise ValueError("Chunk ID already exists")

        self._records[chunk_id] = deepcopy(record)

    def get_record(self, chunk_id: str) -> dict:
        return deepcopy(self._records[chunk_id])

    def search(
        self,
        query_vector: list[float],
        top_k: int = 3,
        filters: dict | None = None
    ) -> list[dict]:

        self._validate_vector(query_vector)

        records = self._filter_records(filters)

        results = rank_embeddings(query_vector, records, top_k)

        return deepcopy(results)

    def _filter_records(self, filters: dict | None = None) -> list[dict]:
        records = list(self._records.values())

        if not filters:
            return records

        return [
            record for record in records
            if all(
                key in record and record[key] == value
                for key, value in filters.items()
            )
        ]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "schema_version": 1,
            "model_name": self.model_name,
            "dimensions": self.dimensions,
            "records": list(self._records.values())
        }

        content = json.dumps(payload, indent=2, allow_nan=False)
        path.write_text(content, encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "VectorIndex":
        path = Path(path)

        payload = json.loads(path.read_text(encoding="utf-8"))

        if not isinstance(payload, dict):
            raise ValueError("Invalid index file")

        if payload.get("schema_version") != 1:
            raise ValueError("Unsupported index schema version")

        dimensions = payload.get("dimensions")
        model_name = payload.get("model_name")
        records = payload.get("records")

        if not isinstance(records, list):
            raise ValueError("Index records must be a list")

        index = cls(dimensions, model_name)

        for record in records:
            index.add_record(record)

        return index

    def _validate_vector(self, vector: list[float]) -> None:
        if not isinstance(vector, list):
            raise ValueError("Vector must be a list")

        if len(vector) != self.dimensions:
            raise ValueError("Vector dimensions do not match index dimensions")

        if not all(
            type(value) in (int, float) and math.isfinite(value)
            for value in vector
        ):
            raise ValueError("Vector must contain finite numeric values")

        if not any(value != 0 for value in vector):
            raise ValueError("Vector cannot be zero")

    def validate_compatibility(
        self,
        model_name: str,
        dimensions: int
    ) -> None:

        if self.model_name != model_name:
            raise ValueError("Embedding model does not match index model")

        if self.dimensions != dimensions:
            raise ValueError("Embedding dimensions do not match index dimensions")
