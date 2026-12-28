import hashlib
import json
import os
from uuid import uuid4

import faiss
import numpy as np

from config import EMBEDDING_MODEL, STORAGE
from services.embedding_service import embed
from services.text_splitter import make_chunks


def snapshot_path(documents, settings):
    signature = [
        1, EMBEDDING_MODEL, settings["size"], settings["overlap"],
        sorted((doc["id"], doc["name"]) for doc in documents),
    ]
    digest = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    return STORAGE / "vectorstore" / f"{digest}.faiss"


def open_index(documents, settings, *, build=False):
    chunks = make_chunks(documents, settings)
    if not chunks:
        return None, chunks
    path = snapshot_path(documents, settings)
    try:
        index = faiss.read_index(str(path))
        if index.ntotal == len(chunks) and index.metric_type == faiss.METRIC_INNER_PRODUCT:
            return index, chunks
    except RuntimeError:
        pass
    if not build:
        return None, chunks
    vectors = np.ascontiguousarray(embed([chunk["text"] for chunk in chunks]), dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        faiss.write_index(index, str(temporary))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return index, chunks


def prune(documents, settings):
    current = snapshot_path(documents, settings)
    for path in current.parent.glob("*.faiss"):
        if path != current or not documents:
            try:
                path.unlink()
            except OSError:
                pass

