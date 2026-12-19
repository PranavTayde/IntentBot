import json
from functools import lru_cache
from pathlib import Path

import faiss

from rag.embeddings import generate_embedding


BASE_DIR = Path(__file__).resolve().parent
FAISS_STORE_DIR = BASE_DIR / "faiss_store"


@lru_cache(maxsize=4)
def _load_store(index_path_str: str, metadata_path_str: str):
    index = faiss.read_index(index_path_str)
    with open(metadata_path_str, "r", encoding="utf-8") as file:
        documents = json.load(file)
    return index, documents


def retrieve_context(query: str, top_k: int = 3):

    index_path = FAISS_STORE_DIR / "loan.index"
    metadata_path = FAISS_STORE_DIR / "metadata.json"

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "FAISS index not found. Run ingestion first."
        )

    index, documents = _load_store(str(index_path), str(metadata_path))

    if index.ntotal == 0:
        return []

    query_vector = generate_embedding(query).reshape(1, -1)
    faiss.normalize_L2(query_vector)

    k = min(top_k, index.ntotal)
    scores, indices = index.search(query_vector, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append({
            "text": documents[idx]["text"],
            "source": documents[idx]["source"],
            "score": float(score),
        })

    return results