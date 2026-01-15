from typing import List, Dict, Any
import numpy as np

from .embeddings import get_embedder, embed_texts, load_index
from .config import settings

def retrieve(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    index, metadata = load_index(settings.INDEX_DIR)
    embedder = get_embedder()

    q_vec = embed_texts(embedder, [query])
    scores, ids = index.search(q_vec, top_k)

    results = []
    for rank, idx in enumerate(ids[0]):
        if idx == -1:
            continue
        chunk = metadata["chunks"][idx]
        results.append({
            "rank": rank + 1,
            "score": float(scores[0][rank]),
            "doc_id": chunk["doc_id"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
        })
    return results
