import unittest
from unittest.mock import patch

import numpy as np
import pymupdf

import rag


def sample_pdf():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Perpustakaan buka pukul 08.00.")
        pdf.new_page().insert_text((72, 72), "Durasi peminjaman adalah 14 hari.")
        return pdf.tobytes()


def vectors(texts):
    return np.asarray([[1, 0] if "peminjaman" in text else [0, 1] for text in texts], dtype=np.float32)


class RagTest(unittest.TestCase):
    def test_pdf_retrieval_and_source_ids(self):
        with patch.object(rag, "embed", vectors):
            corpus, errors = rag.build_index([("panduan.pdf", sample_pdf())])
            self.assertFalse(errors)
            hits = rag.retrieve(corpus, "Berapa durasi peminjaman?")
            self.assertEqual(hits[0]["page"], 2)
            result = rag.Answer(mode="pdf", answer="14 hari [2].", source_ids=[2, 2, 99])
            with patch.object(rag, "ask_gemini", return_value=result):
                answer, sources = rag.answer(corpus, "Berapa durasi peminjaman?")
            self.assertEqual(answer, "14 hari.")
            self.assertEqual(sources, [{"name": "panduan.pdf", "page": 2, "quote": "Durasi peminjaman adalah 14 hari."}])
            result.answer = "99 hari."
            result.source_ids = [0, -1, 99]
            with patch.object(rag, "ask_gemini", return_value=result):
                self.assertNotIn("99 hari", str(rag.answer(corpus, "Berapa durasi peminjaman?")))

    def test_invalid_and_duplicate_pdfs(self):
        data = sample_pdf()
        with patch.object(rag, "embed", vectors):
            corpus, errors = rag.build_index([("valid.pdf", data), ("copy.pdf", data), ("bad.pdf", b"bad")])
        self.assertEqual(corpus[2], ["valid.pdf"])
        self.assertEqual(len(errors), 2)

    def test_empty_streamlit_page(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file("app.py", default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.chat_input[0].disabled)

    def test_upload_chat_clear_and_replace(self):
        from streamlit.testing.v1 import AppTest

        result = rag.Answer(mode="pdf", answer="14 hari [2].", source_ids=[2])
        with patch.object(rag, "embed", vectors), patch.object(rag, "ask_gemini", return_value=result):
            app = AppTest.from_file("app.py", default_timeout=20).run()
            app.file_uploader[0].upload("panduan.pdf", sample_pdf(), "application/pdf").run()
            self.assertFalse(app.chat_input[0].disabled)
            app.chat_input[0].set_value("Berapa durasi peminjaman?").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.chat_message), 2)
            self.assertFalse(app.expander)
            self.assertEqual(app.chat_message[1].text[0].value, "14 hari.")
            self.assertFalse(any("halaman 2" in item.value for item in app.text))
            next(button for button in app.button if button.label == "Hapus percakapan").click().run()
            self.assertFalse(app.chat_message)
            next(button for button in app.button if button.label == "Ganti dokumen").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.chat_input[0].disabled)


    def test_fast_upload_and_overview(self):
        from streamlit.testing.v1 import AppTest

        result = rag.Answer(mode="pdf", answer="Perlu verifikasi", source_ids=[])
        with patch.object(rag, "embed", side_effect=AssertionError), patch.object(rag, "ask_gemini", return_value=result) as ask:
            app = AppTest.from_file("app.py", default_timeout=20).run()
            app.file_uploader[0].upload("test.pdf", sample_pdf(), "application/pdf").run()
            self.assertEqual(app.get("progress")[0].value, 100)
            self.assertFalse(app.info)
            app.chat_input[0].set_value("nah coba baca pdf itu").run()
            self.assertFalse(app.exception)
            self.assertEqual(ask.call_args.args[0], "nah coba baca pdf itu")
            self.assertIn("Perpustakaan", app.chat_message[1].text[0].value)
            self.assertFalse(app.expander)
            result.mode = "pdf"
            result.answer = "14 hari."
            result.source_ids = [2]
            reply, sources = rag.answer(app.session_state.corpus, "baca pdf ini")
            self.assertEqual(sources[0]["page"], 2)
            self.assertEqual(reply, "14 hari.")

    def test_batch_progress(self):
        with pymupdf.open() as pdf:
            for n in range(65):
                pdf.new_page().insert_text((72, 72), f"Materi {n}")
            data = pdf.tobytes()
        updates = []
        with patch.object(rag, "embed", vectors):
            corpus, errors = rag.build_index([("test.pdf", data)], lambda pct, label: updates.append(pct))
            self.assertEqual(corpus[0].ntotal, 65)
            self.assertEqual(len(rag.retrieve(corpus, "Materi")), 5)
        self.assertEqual(updates, sorted(set(updates)))
        self.assertTrue(any(40 < value < 99 for value in updates))
        self.assertEqual(updates[-1], 100)
        updates.clear()
        rag.build_index([("bad.pdf", b"bad")], lambda pct, label: updates.append(pct))
        self.assertNotIn(100, updates)

    def test_natural_chat(self):
        from streamlit.testing.v1 import AppTest

        general = rag.Answer(mode="umum", answer="Halo!", source_ids=[])
        doc = rag.Answer(mode="pdf", answer="Panduan perpustakaan.", source_ids=[1])
        with patch.object(rag, "ask_gemini", side_effect=[general, doc, general]) as ask:
            app = AppTest.from_file("app.py", default_timeout=20).run()
            app.chat_input[0].set_value("hai").run()
            self.assertFalse(app.exception)
            self.assertEqual(ask.call_args.args[1], [])
            app.file_uploader[0].upload("test.pdf", sample_pdf(), "application/pdf").run()
            app.chat_input[0].set_value("coba ini apan").run()
            self.assertFalse(app.exception)
            self.assertEqual(ask.call_args.args[0], "coba ini apan")
            self.assertEqual(len(app.chat_message), 2)
            app.chat_input[0].set_value("kasih contoh dong").run()
            self.assertFalse(app.exception)
            self.assertEqual(ask.call_args.args[2][1][1], "Panduan perpustakaan.")
            self.assertTrue(any("Di luar isi PDF" in x.value for x in app.text))

    def test_assignment_typo_with_missing_sources(self):
        from streamlit.testing.v1 import AppTest

        with pymupdf.open() as pdf:
            for n in range(1, 8):
                page = pdf.new_page()
                text = f"Studi Kasus {n}: Kebun nomor {n}\n1. Fotosintesis: Jelaskan pengaruh cahaya."
                if n == 1:
                    text = "Nama : Contoh\nNIM : 123456\nGunakan materi Bab 2: Biologi Tumbuhan\n" + text
                page.insert_text((72, 72), text)
            data = pdf.tobytes()
        response = rag.Answer(mode="pdf", answer="Jawaban tanpa rujukan", source_ids=[])
        with patch.object(rag, "embed", side_effect=AssertionError), patch.object(rag, "ask_gemini", return_value=response):
            app = AppTest.from_file("app.py", default_timeout=20).run()
            app.file_uploader[0].upload("Tugas 3.pdf", data, "application/pdf").run()
            app.chat_input[0].set_value("ini tugasnay tentang apa").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.expander)
            reply = app.chat_message[1].text[0].value
            for term in ("Biologi Tumbuhan", "Kebun nomor 7", "Fotosintesis"):
                self.assertIn(term, reply)
            self.assertNotIn("123456", reply)
            self.assertNotIn("Jawaban tanpa rujukan", reply)
        with patch.object(rag, "ask_gemini", side_effect=RuntimeError("offline")):
            self.assertEqual(rag.answer(app.session_state.corpus, "ini tugasnay tentang apa")[0], reply)

    def test_missing_deadline_does_not_invent_details(self):
        corpus, _ = rag.build_index([("test.pdf", sample_pdf())])
        bad = rag.Answer(mode="pdf", answer="Kumpulkan hari Senin.", source_ids=[999])
        fixed = rag.Answer(mode="kurang_data", answer="Tenggat tidak tercantum.", source_ids=[])
        with patch.object(rag, "ask_gemini", side_effect=[bad, fixed]) as ask:
            self.assertEqual(rag.answer(corpus, "Kapan deadline tugas ini?"), (fixed.answer, []))
            self.assertEqual(ask.call_count, 2)

    def test_overviews_for_different_documents_offline(self):
        examples = [
            ("portofolio.pdf", "Profil Desainer Grafis\nPengalaman membuat poster.", ["Desainer Grafis"]),
            ("file_2026.pdf", "Panduan Perpustakaan\nPeminjaman maksimal 14 hari.", ["Perpustakaan"]),
            ("abc.pdf", "Biologi Tumbuhan\nBab 1: Fotosintesis\nBab 2: Penyerapan air",
             ["Biologi Tumbuhan", "Fotosintesis", "Penyerapan air"]),
        ]
        for name, text, topics in examples:
            with self.subTest(name=name), pymupdf.open() as doc:
                doc.new_page().insert_text((50, 50), text)
                corpus, errors = rag.build_index([(name, doc.tobytes())])
                self.assertFalse(errors)
                with patch.object(rag, "ask_gemini", side_effect=RuntimeError("offline")):
                    reply, _ = rag.answer(corpus, "ini tentang apa?")
                for topic in topics:
                    self.assertIn(topic, reply)
