from io import BytesIO
from itertools import islice

import streamlit as st
from docx import Document

from components.ui import document_labels, evidence, heading, hits_table
from config import API_KEY
from database.database import connect
from services.knowledge_base import index_state
from services.rag_pipeline import run

heading("RAG Explorer", "Periksa transformasi dokumen dan lihat konteks yang benar-benar dipakai Gemini.")
st.graphviz_chart("""
digraph RAG {
  graph [rankdir=LR, bgcolor=transparent, pad=0.15]
  node [shape=box, style="rounded,filled", fillcolor="#e5efff", color="#2563eb", fontname=Inter]
  edge [color="#7194cb"]
  Upload -> Extraction -> Cleaning -> Chunking -> Embedding -> FAISS
  Pertanyaan -> "Query embedding" -> Retrieval -> Konteks -> Gemini -> Jawaban
  FAISS -> Retrieval
}
""")
docs, current, index, chunks = index_state()
if not docs:
    st.info("Unggah dokumen untuk memeriksa ekstraksi dan chunking.")
    st.page_link("pages/documents.py", label="Buka Knowledge Base")
    st.stop()

by_id = {doc["id"]: doc for doc in docs}
labels = document_labels(docs)
selected = st.selectbox("Dokumen untuk inspeksi", list(by_id), format_func=labels.__getitem__)
doc = by_id[selected]
original, extracted, chunked = st.tabs(["Dokumen asli", "Ekstraksi teks", "Text chunking"])
with original:
    with connect() as db:
        row = db.execute("SELECT original FROM documents WHERE id=?", (selected,)).fetchone()
    if row is not None:
        st.download_button("Unduh dokumen asli", row["original"], doc["name"],
                           mime="application/octet-stream", on_click="ignore")
        if doc["name"].lower().endswith(".pdf"):
            import pymupdf

            with pymupdf.open(stream=row["original"], filetype="pdf") as pdf:
                page = st.number_input("Halaman dokumen asli", 1, len(pdf), 1)
                original_page = pdf[page - 1]
                scale = min(1.5, 1100 / max(original_page.rect.width, original_page.rect.height, 1))
                st.image(original_page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png"))
        elif doc["name"].lower().endswith(".txt"):
            data = row["original"]
            codec = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            st.code(data.decode(codec), language=None, wrap_lines=True, height=220)
        else:
            word = Document(BytesIO(row["original"]))
            with st.container(height=260):
                for block in islice(word.iter_inner_content(), 100):
                    if hasattr(block, "text"):
                        st.text(block.text)
                    else:
                        st.table([[cell.text for cell in line.cells] for line in islice(block.rows, 30)])
            st.caption("Pratinjau hingga 100 blok DOCX dan 30 baris per tabel. Unduh berkas untuk tata letak Word.")
with extracted:
    part = st.selectbox("Bagian hasil ekstraksi", range(len(doc["sections"])),
                        format_func=lambda i: f"Halaman {i + 1}" if doc["pages"] else "Teks dokumen")
    st.code(doc["sections"][part][1] or "Tidak ada teks.", language=None, wrap_lines=True, height=240)
with chunked:
    items = [item for item in chunks if item["document_id"] == selected]
    first, second = st.columns(2)
    first.metric("Embedding tersimpan", index.ntotal if index is not None else 0)
    second.metric("Dimensi embedding", index.d if index is not None else "—")
    st.caption(f'{len(items)} chunk pada dokumen ini · ukuran {current["size"]} karakter · overlap hingga {current["overlap"]}')
    position = st.selectbox("Chunk", range(len(items)), format_func=lambda i: f"Chunk {i + 1}")
    if position is not None:
        item = items[position]
        st.caption(item["id"])
        st.code(item["text"], language=None, wrap_lines=True, height=230)

with st.form("explore"):
    question = st.text_input("Pertanyaan demonstrasi", max_chars=4000)
    only = st.checkbox("Cari hanya di dokumen yang sedang diperiksa")
    generate = st.checkbox("Sertakan jawaban Gemini", value=bool(API_KEY), disabled=not API_KEY)
    if not API_KEY:
        st.caption("Retrieval dapat didemonstrasikan tanpa API key Gemini.")
    submitted = st.form_submit_button("Jalankan pipeline", type="primary", icon=":material/play_arrow:")
if submitted:
    st.session_state.pop("trace", None)
    with st.spinner("Menjalankan pipeline RAG…", show_time=True):
        try:
            st.session_state["trace"] = run(
                question, [selected] if only else None, generate=generate, keep_retrieval_on_error=True,
            )
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
if result := st.session_state.get("trace"):
    st.subheader("Retrieval")
    st.text(f'Query: {result["query"]} · Top-{result["top_k"]} · {result["seconds"]:.2f} detik')
    st.caption("Similarity adalah cosine similarity (−1 hingga 1), dihitung FAISS melalui inner product pada vektor unit. Nilai lebih tinggi berarti lebih mirip secara semantik.")
    hits_table(result["hits"])
    st.subheader("Konteks untuk Gemini")
    if result["context"]:
        if not result["sent"]:
            st.caption("Pratinjau konteks dari retrieval lokal.")
        st.code(result["context"], language="json", wrap_lines=True, height=260)
    else:
        st.info("Belum ada potongan teks yang dikirim.")
    st.subheader("Jawaban akhir")
    if result.get("generation_error"):
        st.warning(result["generation_error"])
    elif result["answer"] is None:
        st.caption("Aktifkan jawaban Gemini untuk menjalankan tahap generasi.")
    else:
        st.text(result["answer"])
    evidence(result)

