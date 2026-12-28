import csv
import io
import json

import streamlit as st

from components.ui import document_labels, evidence, heading, hits_table, local_time
from database.database import connect, documents, now
from services.evaluation_service import assess

heading("Evaluation", "Ukur retrieval dan kualitas jawaban dengan pertanyaan serta label dari penguji.")
with connect() as db:
    names = document_labels(documents(db))
with st.form("test"):
    question = st.text_input("Pertanyaan pengujian", max_chars=4000)
    expected = st.text_area("Expected answer · opsional", max_chars=8000)
    labels = st.multiselect("Dokumen relevan menurut penguji · opsional", list(names),
                            format_func=names.__getitem__)
    submitted = st.form_submit_button("Jalankan evaluasi", type="primary", disabled=not names)
if not names:
    st.info("Unggah dokumen untuk mulai menguji.")
if submitted:
    with st.spinner("Menghasilkan jawaban dan menghitung metrik…", show_time=True):
        try:
            case = assess(question.strip(), expected.strip(), set(labels))
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
        else:
            with connect() as db:
                db.execute("INSERT INTO evaluations (created,payload) VALUES (?,?)",
                           (now(), json.dumps(case, ensure_ascii=False)))
with st.expander("Cara membaca metrik"):
    st.markdown("""
- **Semantic similarity** adalah cosine similarity embedding jawaban aktual dan jawaban acuan. Rentangnya −1 hingga 1.
- **Recall@K** adalah jumlah dokumen relevan berlabel yang ditemukan di K chunk pertama, dibagi jumlah seluruh dokumen berlabel. Dokumen berulang dihitung sekali.
- **Faithfulness** mengukur dukungan konteks atas klaim jawaban. **Answer relevance** mengukur seberapa langsung jawaban menjawab pertanyaan. Gemini menilai keduanya memakai rubrik 0, 1, 2 yang dinormalisasi ke 0, 0,5, 1. Penilai memakai konteks aktual dan hasilnya bersifat estimasi.
- **Response time** mengukur waktu dari persiapan retrieval hingga jawaban siap, termasuk pembangunan indeks bila diperlukan. Waktu penilaian terpisah.
""")
with connect() as db:
    rows = [dict(row) | {"case": json.loads(row["payload"])}
            for row in db.execute("SELECT * FROM evaluations ORDER BY id DESC")]
if rows:
    st.subheader("Riwayat pengujian")
    by_id = {row["id"]: row for row in rows}
    selected = st.selectbox("Pilih hasil", list(by_id),
                            format_func=lambda i: f'#{i} · {by_id[i]["case"]["question"]}')
    case = by_id[selected]["case"]
    result = case["result"]
    labels = ("Semantic similarity", f'Recall@{result["top_k"]}', "Faithfulness", "Answer relevance")
    for column, label, value in zip(st.columns(4), labels, case["metrics"].values()):
        column.metric(label, "Belum tersedia" if value is None else f"{value:.3f}")
    st.caption(f'{result["seconds"]:.2f} detik · {result["model"]} · {local_time(by_id[selected]["created"])}')
    for message in case["notes"].values():
        st.text(message)
    if case["expected"]:
        st.markdown("**Jawaban acuan**")
        st.text(case["expected"])
    st.markdown("**Jawaban chatbot**")
    if result["answer"] is not None:
        st.text(result["answer"])
    evidence(result)
    st.markdown("**Retrieved documents**")
    hits_table(result["hits"])

    def safe(value):
        if isinstance(value, str) and (value.lstrip()[:1] in ("=", "+", "-", "@")
                                      or value.startswith(("\t", "\n", "\r"))):
            return "'" + value
        return value

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["id", "timestamp", "question", "expected", "answer", "model", "embedding_model",
                     "top_k", "seconds", *case["metrics"], "labels", "retrieved", "notes"])
    for row in rows:
        case = row["case"]
        result = case["result"]
        writer.writerow(map(safe, [
            row["id"], row["created"], case["question"], case["expected"], result["answer"],
            result["model"], case["embedding_model"], result["top_k"], result["seconds"],
            *case["metrics"].values(), json.dumps(case["labels"]), json.dumps(result["hits"], ensure_ascii=False),
            json.dumps(case["notes"], ensure_ascii=False),
        ]))
    st.download_button("Ekspor hasil ke CSV", buffer.getvalue().encode("utf-8-sig"),
                       "docuchat-evaluation.csv", "text/csv", on_click="ignore", icon=":material/download:")

