from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field, SecretStr

from config import API_KEY


class Evidence(BaseModel):
    source: int = Field(description="Source number from the supplied context.")
    quote: str = Field(description="Exact contiguous verbatim quotation from that source.")


class GroundedAnswer(BaseModel):
    found: bool
    answer: str
    evidence: list[Evidence]


class Query(BaseModel):
    query: str


class Judgment(BaseModel):
    faithfulness: int = Field(ge=0, le=2)
    relevance: int = Field(ge=0, le=2)
    explanation: str


def invoke(settings, system, data, schema=None, *, deterministic=False):
    if not API_KEY:
        raise RuntimeError("Isi GEMINI_API_KEY di berkas .env, lalu jalankan ulang aplikasi.")
    try:
        model = ChatGoogleGenerativeAI(
            model=settings["model"], api_key=SecretStr(API_KEY), vertexai=False,
            temperature=0 if deterministic else settings["temperature"], timeout=45, max_retries=0,
        )
        runnable = model.with_structured_output(schema, method="json_schema") if schema else model
        result = runnable.invoke([SystemMessage(content=system), HumanMessage(content=data)])
        if schema and not isinstance(result, schema):
            raise ValueError("Invalid structured response")
        return result
    except Exception as exc:
        detail = str(exc).lower()
        if "free tier is not available" in detail or "billing must be enabled" in detail:
            message = "Proyek Gemini ini tidak memiliki akses free tier. Gunakan proyek yang memiliki akses generasi atau periksa status billing di Google AI Studio."
        elif any(word in detail for word in ("429", "resource_exhausted", "quota", "rate limit")):
            message = "Kuota atau batas permintaan Gemini tercapai. Periksa kuota proyek atau coba lagi nanti."
        elif any(word in detail for word in ("api_key_invalid", "api key not valid", "401", "403", "permission_denied")):
            message = "API key Gemini tidak valid atau akses proyek ditolak. Periksa key dan izin proyek."
        elif "404" in detail or "not_found" in detail:
            message = "Model Gemini tidak ditemukan atau belum tersedia untuk proyek ini. Periksa ID model di Settings."
        elif any(word in detail for word in ("timeout", "connection", "network", "503", "deadline")):
            message = "Gemini tidak dapat dijangkau. Periksa koneksi internet dan coba lagi."
        else:
            message = "Permintaan Gemini gagal atau respons tidak sesuai format. Periksa model di Settings dan coba lagi."
        raise RuntimeError(message) from None


def probe(settings):
    invoke(settings, "Reply with OK.", "Connection check.", deterministic=True)

