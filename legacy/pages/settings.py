import streamlit as st

from components.ui import check_connection, heading
from config import EMBEDDING_MODEL
from database.database import connect, settings
from services.knowledge_base import save_settings

heading("Settings", "Atur model Gemini, retrieval, dan tampilan aplikasi.")
with connect() as db:
    current = settings(db)
if st.session_state.pop("settings_saved", False):
    st.success("Pengaturan tersimpan.")
with st.form("settings"):
    st.subheader("Gemini")
    model = st.text_input("ID model", current["model"], max_chars=120)
    temperature = st.slider("Temperature", 0.0, 2.0, float(current["temperature"]), 0.05)
    st.caption("Temperature berlaku pada model yang menerima pengaturan sampling.")
    st.subheader("Indeks dan retrieval")
    left, middle, right = st.columns(3)
    size = left.number_input("Chunk size", 100, 4000, current["size"], step=50)
    overlap = middle.number_input("Chunk overlap", 0, 3999, current["overlap"], step=50)
    top_k = right.number_input("Top-K", 1, 20, current["top_k"])
    st.caption(f"{EMBEDDING_MODEL} · perubahan ukuran atau overlap memicu re-indexing.")
    saved = st.form_submit_button("Simpan pengaturan", type="primary")
if saved:
    with st.spinner("Menyimpan pengaturan dan memperbarui indeks bila perlu…", show_time=True):
        try:
            save_settings(dict(model=model.strip(), temperature=temperature, size=size, overlap=overlap,
                               top_k=top_k))
        except (RuntimeError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.session_state["settings_saved"] = True
            st.rerun()
check_connection(current)
st.subheader("Tampilan")


def apply_theme():
    st.session_state["appearance"] = st.session_state["theme_option"]


themes = ["Terang", "Gelap"]
st.radio("Tema", themes, index=themes.index(st.session_state.get("appearance", "Terang")),
         horizontal=True, key="theme_option", on_change=apply_theme)

