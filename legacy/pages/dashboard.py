import streamlit as st

from components.ui import check_connection
from database.database import connect
from services.knowledge_base import index_state

st.html("""
<section class="docuchat-hero">
  <div>
    <h1>Dashboard</h1>
    <p>Pantau dokumen, indeks pencarian, dan percakapan.</p>
  </div>
  <div class="docuchat-stack" aria-hidden="true"><i></i><i></i><i></i></div>
</section>
""")
docs, current, index, chunks = index_state()
with connect() as db:
    chats = db.execute("SELECT count(*) FROM chats").fetchone()[0]

for column, label, value in zip(
    st.columns(4), ("Dokumen", "Halaman PDF", "Text chunk", "Percakapan"),
    (len(docs), sum(doc["pages"] or 0 for doc in docs), len(chunks), chats),
):
    column.metric(label, value)
st.caption("Nomor dan jumlah halaman tersedia untuk PDF. DOCX dan TXT diproses sebagai teks mengalir.")

left, right = st.columns(2)
with left.container(border=True):
    st.subheader("Koneksi AI")
    check_connection(current)
with right.container(border=True):
    st.subheader("Indeks FAISS")
    if index is not None:
        st.badge(f"Siap · {index.ntotal} vektor · {index.d} dimensi", color="green")
    elif docs:
        st.warning("Snapshot indeks belum tersedia.")
        if st.button("Bangun kembali indeks"):
            with st.spinner("Membangun indeks…"):
                try:
                    index_state(build=True)
                except (RuntimeError, ValueError) as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
    else:
        st.badge("Menunggu dokumen", color="blue")

if not docs:
    with st.container(border=True):
        st.subheader("Mulai dengan satu dokumen")
        st.write("Unggah PDF, DOCX, atau TXT untuk membuat indeks dan mulai bertanya.")
        st.page_link("pages/documents.py", label="Buka Knowledge Base", icon=":material/arrow_forward:")

