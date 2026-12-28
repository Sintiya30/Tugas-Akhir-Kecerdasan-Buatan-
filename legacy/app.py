import sqlite3

import streamlit as st

from config import ROOT

st.set_page_config(page_title="DocuChat AI", page_icon=":material/forum:", layout="wide")

with st.sidebar:
    st.html("""
    <div class="docuchat-brand">
      <span class="docuchat-brand-icon" aria-hidden="true"></span>
      <div><strong>DocuChat AI</strong><small>Intelligent Document Assistant</small></div>
    </div>
    """)

pages = [
    st.Page("pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/chatbot.py", title="AI Chat", icon=":material/forum:"),
    st.Page("pages/documents.py", title="Knowledge Base", icon=":material/folder_open:"),
    st.Page("pages/rag_explorer.py", title="RAG Explorer", icon=":material/account_tree:"),
    st.Page("pages/evaluation.py", title="Evaluation", icon=":material/analytics:"),
    st.Page("pages/settings.py", title="Settings", icon=":material/settings:"),
    st.Page("pages/about.py", title="About", icon=":material/info:"),
]
page = st.navigation(pages)
theme = st.session_state.get("appearance", "Terang")
css = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")
dark = (ROOT / "assets" / "dark.css").read_text(encoding="utf-8") if theme == "Gelap" else ""
st.html(f"<style>{css}{dark}</style>")
try:
    page.run()
except (sqlite3.Error, OSError):
    st.error("Penyimpanan lokal tidak dapat diakses. Periksa izin folder storage dan ruang disk.")

