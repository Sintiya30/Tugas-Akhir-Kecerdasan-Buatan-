from functools import lru_cache
from threading import RLock

from config import EMBEDDING_MODEL

_LOCK = RLock()


@lru_cache(maxsize=1)
def model():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        return SentenceTransformer(EMBEDDING_MODEL, device="cpu", local_files_only=True)
    except OSError:
        return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed(texts):
    try:
        with _LOCK:
            return model().encode(
                list(texts), normalize_embeddings=True, convert_to_numpy=True,
                show_progress_bar=False,
            )
    except Exception:
        raise RuntimeError(
            "Model embedding gagal dimuat atau dijalankan. Periksa koneksi untuk unduhan pertama dan ruang penyimpanan."
        ) from None

