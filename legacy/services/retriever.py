import faiss
import numpy as np

from services.embedding_service import embed


def retrieve(index, chunks, query, top_k, scope=None):
    if index is None:
        return []
    active = index
    selected = chunks
    if scope is not None:
        positions = [i for i, chunk in enumerate(chunks) if chunk["document_id"] in scope]
        if not positions:
            return []
        selected = [chunks[i] for i in positions]
        active = faiss.IndexFlatIP(index.d)
        active.add(index.reconstruct_batch(np.asarray(positions, dtype=np.int64)))
    vector = np.ascontiguousarray(embed([query]), dtype=np.float32)
    similarities, indices = active.search(vector, min(len(selected), top_k))
    return [selected[i] | {"score": max(-1.0, min(1.0, float(score)))}
            for score, i in zip(similarities[0], indices[0])
            if i >= 0]

