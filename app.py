import hashlib

import streamlit as st

from rag import MAX_MB, answer, build_index

st.set_page_config(page_title="RAG Chatbot", page_icon=":material/forum:", layout="centered")
st.html("""
<style>
.stApp, [data-testid="stHeader"], [data-testid="stBottomBlockContainer"] { background:#f5f8fc; }
[data-testid="stSidebar"] { border-right:1px solid #dce6f4; }
.stMainBlockContainer { max-width:860px; padding-top:3.5rem; }
[data-testid="stChatMessage"] { background:#fff; border:1px solid #dce6f4; border-radius:16px; }
h1 { letter-spacing:-.05em; color:#142c52; }
@media(max-width:600px) { .stMainBlockContainer { padding-inline:1rem; } }
</style>
""")
st.session_state.setdefault("upload_version", 0)
st.session_state.setdefault("history", [])


def replace_documents():
    st.session_state.upload_version += 1
    for key in ("signature", "corpus", "upload_errors"):
        st.session_state.pop(key, None)
    st.session_state.history = []


with st.sidebar:
    st.header("Dokumen PDF")
    uploads = st.file_uploader(
        f"Unggah PDF · maksimum {MAX_MB} MB per berkas", type="pdf",
        accept_multiple_files=True, key=f'pdfs_{st.session_state.upload_version}',
    )
    st.caption("Saat kamu bertanya, Gemini menerima pesan, riwayat terbaru, dan sebagian atau seluruh teks PDF aktif.")
    files = [(file.name, file.getvalue()) for file in uploads]
    signature = tuple((name, hashlib.sha256(data).digest()) for name, data in files)
    if signature != st.session_state.get("signature"):
        st.session_state.signature = signature
        st.session_state.history = []
        st.session_state.corpus = None
        st.session_state.upload_errors = []
        if files:
            bar = st.progress(0, text="0% · Memeriksa PDF")

            def update_progress(percent, label):
                bar.progress(percent, text=f"{percent}% · {label}")

            try:
                st.session_state.corpus, st.session_state.upload_errors = build_index(files, update_progress)
            except RuntimeError as exc:
                st.session_state.upload_errors = [str(exc)]
            if not st.session_state.corpus:
                bar.empty()
    elif st.session_state.get("corpus"):
        st.progress(100, text="100% · PDF siap ditanyakan")
    corpus = st.session_state.get("corpus")
    for error in st.session_state.get("upload_errors", []):
        st.warning(error)
    if corpus:
        st.caption("PDF aktif")
        for name in corpus[2]:
            st.text(name)
    if files and not corpus and st.button("Coba proses lagi"):
        st.session_state.pop("signature", None)
        st.rerun()
    st.button("Ganti dokumen", icon=":material/upload_file:", on_click=replace_documents, disabled=not files)
    if st.button("Hapus percakapan", icon=":material/delete:", disabled=not st.session_state.history):
        st.session_state.history = []
        st.rerun()


def show_message(role, text):
    with st.chat_message(role):
        st.text(text)


st.title("RAG Chatbot")
st.caption("Ngobrol langsung atau unggah PDF untuk membahas isinya.")
if not corpus and not st.session_state.history:
    st.info("Kamu bisa langsung bertanya tanpa mengunggah dokumen.")

for role, text, _ in st.session_state.history:
    show_message(role, text)

question = st.chat_input("Tulis pesan atau pertanyaan…", max_chars=2000)
if question and question.strip():
    question = question.strip()
    with st.spinner("Menyusun jawaban…", show_time=True):
        try:
            reply, sources = answer(corpus, question, st.session_state.history)
        except RuntimeError as exc:
            st.error(str(exc))
            show_message("user", question)
        else:
            st.session_state.history.extend([("user", question, ()), ("assistant", reply, sources)])
            st.rerun()

