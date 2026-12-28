from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st

from config import API_KEY
from services.llm_service import probe


def local_time(timestamp):
    return datetime.fromisoformat(timestamp).astimezone(ZoneInfo("Asia/Jakarta")).strftime("%d/%m/%Y %H:%M WIB")


def heading(title, description):
    st.title(title)
    st.caption(description)


def document_labels(docs):
    counts = Counter(doc["name"] for doc in docs)
    return {
        doc["id"]: doc["name"] if counts[doc["name"]] == 1 else f'{doc["name"]} · {doc["id"][:8]}'
        for doc in docs
    }


def source_name(item):
    suffix = f' · hlm. {item["page"]}' if item["page"] else ""
    return item["name"] + suffix


def evidence(result):
    if result["sources"]:
        with st.expander("Sumber dan kutipan"):
            for source in result["sources"]:
                st.text(f'[{source["source"]}] {source_name(source)}')
                st.text(source["quote"])


def hits_table(hits):
    if not hits:
        st.info("Tidak ada chunk yang ditemukan.")
    for number, hit in enumerate(hits, 1):
        with st.expander(f'{number}. {source_name(hit)} · {hit["score"]:.4f}'):
            st.caption(hit["id"])
            st.text(hit["text"])


def ai_status(settings):
    if not API_KEY:
        return "Key belum diatur"
    return st.session_state.get("probe", {}).get(settings["model"], "Belum diuji")


def check_connection(settings):
    if st.button("Uji koneksi Gemini", disabled=not API_KEY, icon=":material/network_check:"):
        with st.spinner("Menghubungi Gemini…"):
            try:
                probe(settings)
                status = "Terhubung"
            except RuntimeError as exc:
                st.error(str(exc))
                status = "Gagal"
        st.session_state.setdefault("probe", {})[settings["model"]] = status
    st.caption(ai_status(settings))

