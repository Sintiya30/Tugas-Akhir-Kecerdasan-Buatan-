import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
STORAGE = Path(os.getenv("DOCUCHAT_STORAGE", str(ROOT / "storage"))).resolve()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MAX_MB = 20
DEFAULTS = {
    "model": os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite",
    "size": int(os.getenv("CHUNK_SIZE") or 1000),
    "overlap": int(os.getenv("CHUNK_OVERLAP") or 200),
    "top_k": int(os.getenv("TOP_K") or 5),
    "temperature": float(os.getenv("TEMPERATURE") or 0.2),
}
TEAM = [name.strip() for name in os.getenv("DOCUCHAT_TEAM", "").split(";") if name.strip()]

