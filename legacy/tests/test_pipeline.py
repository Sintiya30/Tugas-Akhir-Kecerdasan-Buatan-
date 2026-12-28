import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from docx import Document

from database.database import connect, now, turns
from services import evaluation_service, knowledge_base, llm_service, rag_pipeline
from services.document_loader import extract
from services.llm_service import Evidence, GroundedAnswer, Judgment, Query


def deterministic_vectors(texts):
    return np.array([[1.0, 0.0] if "buku" in text.lower() else [0.0, 1.0] for text in texts],
                    dtype=np.float32)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("database.database.STORAGE", directory))
        self.enterContext(patch("services.vector_store.STORAGE", directory))
        self.embeddings = self.enterContext(patch("services.vector_store.embed", deterministic_vectors))
        self.enterContext(patch("services.retriever.embed", deterministic_vectors))

    def seed(self):
        knowledge_base.add("library.txt", b"Maksimal tiga buku selama 14 hari.")
        knowledge_base.add("lab.txt", b"Sesi laboratorium 90 menit.")
        docs, _, _, _ = knowledge_base.index_state()
        return {doc["name"]: doc["id"] for doc in docs}

    def test_extract_pdf_docx_txt(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((72, 72), "Page one")
            pdf.new_page().insert_text((72, 72), "Page two")
            extracted = extract("pages.pdf", pdf.tobytes())
        self.assertEqual(extracted["pages"], 2)
        self.assertEqual(extracted["sections"][1], (2, "Page two"))
        doc = Document()
        doc.add_paragraph("Paragraf")
        doc.add_table(rows=1, cols=1).cell(0, 0).text = "Tabel"
        raw = io.BytesIO()
        doc.save(raw)
        self.assertEqual(extract("notes.docx", raw.getvalue())["sections"], [(None, "Paragraf\nTabel")])
        self.assertEqual(extract("notes.txt", "isi".encode("utf-16"))["sections"], [(None, "isi")])

    def test_reject_bad_inputs_and_scan(self):
        for name, raw in [("../unsafe.txt", b"abc"), ("C:unsafe.txt", b"abc"),
                          ("empty.txt", b" "), ("binary.txt", b"\x00abc"), ("test.csv", b"abc")]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                extract(name, raw)
        with pymupdf.open() as pdf:
            pdf.new_page()
            with self.assertRaisesRegex(ValueError, "OCR"):
                extract("scan.pdf", pdf.tobytes())

    def test_real_faiss_reload_scope_reindex_and_delete(self):
        ids = self.seed()
        with patch("services.vector_store.embed", side_effect=AssertionError("unexpected re-embedding")):
            _, settings, index, chunks = knowledge_base.index_state(build=True)
            self.assertEqual((index.ntotal, index.d), (2, 2))
            hits = rag_pipeline.retrieve(index, chunks, "buku", 1)
            self.assertEqual(hits[0]["name"], "library.txt")
            self.assertAlmostEqual(hits[0]["score"], 1.0)
            restricted = rag_pipeline.retrieve(index, chunks, "buku", 3, [ids["lab.txt"]])
            self.assertEqual([hit["name"] for hit in restricted], ["lab.txt"])
        with self.assertRaisesRegex(ValueError, "sudah"):
            knowledge_base.add("renamed.txt", b"Maksimal tiga buku selama 14 hari.")
        update = settings | {"size": 12, "overlap": 2}
        with patch("services.vector_store.embed", side_effect=RuntimeError("offline")):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                knowledge_base.save_settings(update)
        self.assertEqual(knowledge_base.index_state()[1], settings)
        knowledge_base.save_settings(update)
        self.assertGreater(knowledge_base.index_state()[2].ntotal, 2)
        knowledge_base.remove(ids["library.txt"])
        self.assertEqual([doc["name"] for doc in knowledge_base.index_state()[0]], ["lab.txt"])
        knowledge_base.remove(ids["lab.txt"])
        self.assertIsNone(knowledge_base.index_state()[2])

    def test_context_and_verbatim_grounding_with_history(self):
        ids = self.seed()
        answer = GroundedAnswer(found=True, answer="Tiga buku [1].",
                                evidence=[Evidence(source=1, quote="tiga buku")])
        prior = [{"question": "Batas pinjaman?", "result": {"answer": "Tiga buku."}}]
        with patch("services.rag_pipeline.invoke", side_effect=[Query(query="maksimal buku"), answer]) as llm:
            result = rag_pipeline.run("And how many?", [ids["library.txt"]], prior)
        self.assertEqual(result["query"], "maksimal buku")
        self.assertTrue(result["found"])
        self.assertEqual(result["sources"][0]["quote"], "tiga buku")
        sent = json.loads(llm.call_args.args[2])
        self.assertEqual(sent["sources"], json.loads(result["context"]))
        self.assertEqual(sent["history"][0]["question"], "Batas pinjaman?")
        invalid = answer.model_copy(update={"evidence": [Evidence(source=1, quote="Lima buku")]})
        with patch("services.rag_pipeline.invoke", return_value=invalid):
            result = rag_pipeline.run("buku", [ids["library.txt"]])
        self.assertFalse(result["found"])
        self.assertEqual(result["sources"], [])

    def test_empty_or_deleted_scope_has_no_llm_call(self):
        with patch("services.rag_pipeline.invoke") as llm:
            self.assertFalse(rag_pipeline.run("Kapan buka?")["found"])
            self.seed()
            self.assertFalse(rag_pipeline.run("Kapan buka?", ["removed"])["found"])
        llm.assert_not_called()

    def test_explorer_runs_local_retrieval_without_gemini(self):
        self.seed()
        with patch("services.rag_pipeline.invoke") as llm:
            result = rag_pipeline.run("Berapa jumlah buku?", generate=False)
        llm.assert_not_called()
        self.assertEqual(result["hits"][0]["name"], "library.txt")
        self.assertIsNotNone(result["context"])
        self.assertIsNone(result["answer"])
        self.assertFalse(result["sent"])

    def test_metrics_and_missing_labels(self):
        ids = self.seed()
        answer = GroundedAnswer(found=True, answer="Tiga buku.", evidence=[Evidence(source=1, quote="tiga buku")])
        judge = Judgment(faithfulness=2, relevance=1, explanation="Penilaian uji")
        with (patch("services.rag_pipeline.invoke", return_value=answer),
              patch("services.evaluation_service.invoke", return_value=judge),
              patch("services.evaluation_service.embed", deterministic_vectors)):
            case = evaluation_service.assess("Batas buku?", "Tiga buku", {ids["library.txt"], "missing"})
            missing = evaluation_service.assess("Batas buku?", "", set())
        self.assertEqual(case["metrics"], dict(semantic_similarity=1.0, recall_at_k=0.5,
                                               faithfulness=1.0, answer_relevance=0.5))
        self.assertIsNone(missing["metrics"]["recall_at_k"])
        self.assertIsNone(missing["metrics"]["semantic_similarity"])

    def test_evaluation_keeps_recall_when_gemini_is_unavailable(self):
        ids = self.seed()
        with patch("services.rag_pipeline.invoke", side_effect=RuntimeError("Gemini ditolak.")):
            case = evaluation_service.assess("Batas buku?", "Tiga buku", {ids["library.txt"]})
        self.assertEqual(case["metrics"]["recall_at_k"], 1.0)
        self.assertIsNone(case["metrics"]["faithfulness"])
        self.assertIsNone(case["result"]["answer"])
        self.assertEqual(case["notes"]["generation"], "Gemini ditolak.")

    def test_chat_persistence_and_cascade(self):
        with connect() as db:
            chat = db.execute("INSERT INTO chats(title,created) VALUES (?,?)", ("Draft", now())).lastrowid
            db.execute("INSERT INTO turns(chat_id,question,scope,result) VALUES (?,?,?,?)",
                       (chat, "Question", "null", '{"answer":"Answer"}'))
        with connect() as db:
            self.assertEqual(turns(db, chat)[0]["result"], {"answer": "Answer"})
            db.execute("DELETE FROM chats WHERE id=?", (chat,))
            self.assertEqual(turns(db, chat), [])

    def test_gemini_errors_do_not_disclose_key(self):
        with (patch("services.llm_service.API_KEY", "test-secret"),
              patch("services.llm_service.ChatGoogleGenerativeAI", side_effect=RuntimeError("429 test-secret"))):
            with self.assertRaisesRegex(RuntimeError, "Kuota") as caught:
                llm_service.probe({"model": "gemini-example", "temperature": 0.2})
        self.assertNotIn("test-secret", str(caught.exception))


if __name__ == "__main__":
    unittest.main()

