import json

import streamlit as st

from components.ui import document_labels, evidence, heading
from database.database import connect, documents, now, turns
from services.rag_pipeline import run

heading("AI Chat", "Ajukan pertanyaan dalam Bahasa Indonesia atau Inggris dan telusuri sumber jawabannya.")
with connect() as db:
    chats = {row["id"]: row["title"] for row in db.execute("SELECT * FROM chats ORDER BY id DESC")}
    doc_names = document_labels(documents(db))

with st.sidebar:
    st.divider()
    st.subheader("Percakapan")
    if st.button("Percakapan baru", icon=":material/add:", key="new_chat"):
        st.session_state.chat_select = None
    if target := st.session_state.pop("target_chat", None):
        st.session_state.chat_select = target
    if st.session_state.get("chat_select") not in chats:
        st.session_state.chat_select = None
    chat_id = st.selectbox(
        "Riwayat chat", [None, *chats],
        format_func=lambda item: chats.get(item, "Percakapan baru"),
        key="chat_select",
    )
    if chat_id and st.checkbox("Konfirmasi hapus percakapan", key=f"confirm_chat_{chat_id}"):
        if st.button("Hapus riwayat", icon=":material/delete:"):
            with connect() as db:
                db.execute("DELETE FROM chats WHERE id=?", (chat_id,))
            st.rerun()

with connect() as db:
    history = turns(db, chat_id) if chat_id else []
selected = st.multiselect(
    "Sumber jawaban", list(doc_names), format_func=doc_names.__getitem__,
    placeholder="Semua dokumen", help="Kosongkan pilihan untuk memakai semua dokumen.", key="chat_scope",
)
if not doc_names:
    with st.container(border=True):
        st.subheader("Belum ada sumber untuk percakapan")
        st.page_link("pages/documents.py", label="Unggah dokumen", icon=":material/upload:")
elif not history:
    with st.container(border=True):
        st.subheader("Apa yang ingin Anda cari?")
        st.write("Mulai dengan meminta ringkasan, mencari definisi, atau membandingkan isi dokumen.")

for turn in history:
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        result = turn["result"]
        st.text(result["answer"])
        with st.expander("Salin jawaban"):
            st.code(result["answer"], language=None, wrap_lines=True)
        evidence(result)
        st.caption(f'{result["seconds"]:.2f} detik')

regenerate = False
if history:
    left, right = st.columns(2)
    regenerate = left.button("Buat ulang jawaban terakhir", icon=":material/refresh:")
    right.download_button(
        "Ekspor percakapan", json.dumps(history, ensure_ascii=False, indent=2),
        file_name=f"docuchat-chat-{chat_id}.json", mime="application/json",
        icon=":material/download:", on_click="ignore",
    )

question = st.chat_input("Tanyakan sesuatu tentang dokumen…", max_chars=4000, disabled=not doc_names)
if question or regenerate:
    if regenerate:
        previous = history[-1]
        question, scope, prior = previous["question"], previous["scope"], history[:-1]
    else:
        scope, prior = selected or None, history
    with st.spinner("Menelusuri sumber dan menyusun jawaban…", show_time=True):
        try:
            result = run(question, scope, prior)
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
        else:
            with connect() as db:
                if chat_id is None:
                    chat_id = db.execute("INSERT INTO chats(title,created) VALUES (?,?)",
                                         (question.strip()[:65], now())).lastrowid
                    st.session_state["target_chat"] = chat_id
                encoded = json.dumps(result, ensure_ascii=False)
                if regenerate:
                    db.execute("UPDATE turns SET result=? WHERE id=? AND chat_id=?",
                               (encoded, previous["id"], chat_id))
                else:
                    db.execute("INSERT INTO turns(chat_id,question,scope,result) VALUES (?,?,?,?)",
                               (chat_id, question.strip(), json.dumps(scope), encoded))
            st.rerun()

