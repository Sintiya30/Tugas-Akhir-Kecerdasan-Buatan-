import streamlit as st

from components.ui import heading, local_time
from config import MAX_MB
from database.database import connect, documents
from services.knowledge_base import add, remove

heading("Knowledge Base", "Unggah dan kelola dokumen yang menjadi sumber jawaban.")
with st.container(border=True):
    st.subheader("Unggah dokumen")
    generation = st.session_state.get("upload_generation", 0)
    uploads = st.file_uploader(
        f"PDF, DOCX, atau TXT · maksimal {MAX_MB} MB per berkas", type=["pdf", "docx", "txt"],
        accept_multiple_files=True, key=f"uploads_{generation}",
    )
    if flash := st.session_state.pop("upload_report", []):
        for okay, name, message in flash:
            (st.success if okay else st.error)(f"{name} · {message}")
    if st.button("Proses dokumen", type="primary", disabled=not uploads, icon=":material/upload:"):
        progress = st.progress(0, text="Menyiapkan dokumen…")
        report = []
        for number, file in enumerate(uploads, 1):
            progress.progress((number - 1) / len(uploads), text=f"Memproses {number}/{len(uploads)}…")
            try:
                add(file.name, file.getvalue())
            except (ValueError, RuntimeError) as exc:
                report.append((False, file.name, str(exc)))
            else:
                report.append((True, file.name, "Dokumen terindeks."))
        progress.progress(1.0, text="Pemrosesan selesai.")
        st.session_state["upload_report"] = report
        st.session_state["upload_generation"] = generation + 1
        st.rerun()

with connect() as db:
    docs = documents(db)
st.subheader(f"Dokumen tersimpan · {len(docs)}")
if not docs:
    st.info("Dokumen yang berhasil diproses akan muncul di sini.")

for doc in sorted(docs, key=lambda item: item["added"], reverse=True):
    doc_id = doc["id"]
    with st.expander(doc["name"]):
        page_count = f'{doc["pages"]} halaman' if doc["pages"] else "Halaman tidak tersedia"
        st.text(f'{doc["size"] / 1024:,.1f} KB · {page_count} · {local_time(doc["added"])}')
        if doc["pages"]:
            section = st.selectbox("Halaman pratinjau", range(len(doc["sections"])), format_func=lambda i: i + 1,
                                   key=f"preview_{doc_id}")
        else:
            section = 0
        st.code(doc["sections"][section][1] or "Halaman ini tidak memiliki teks.", language=None,
                wrap_lines=True, height=220)
        if st.checkbox("Konfirmasi penghapusan dokumen", key=f"confirm_{doc_id}"):
            if st.button("Hapus dokumen", key=f"delete_{doc_id}", icon=":material/delete:"):
                with st.spinner("Memperbarui indeks…"):
                    try:
                        remove(doc_id)
                    except (RuntimeError, ValueError) as exc:
                        st.error(str(exc))
                    else:
                        st.rerun()

