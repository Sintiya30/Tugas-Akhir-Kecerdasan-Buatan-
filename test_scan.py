import unittest
from unittest.mock import patch

import pymupdf

import rag


def scanned_pdf(mixed=False):
    """Render the text to pixels before embedding it in a fresh document."""
    with pymupdf.open() as original, pymupdf.open() as pdf:
        page = original.new_page(width=480, height=240)
        page.insert_text(
            (32, 60),
            "Panduan Perpustakaan\nDurasi peminjaman buku adalah 14 hari.\n"
            "Library members can renew books online.",
            fontsize=17,
            lineheight=1.6,
        )
        image = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY)
        if mixed:
            pdf.new_page().insert_text((72, 72), "Jam layanan mulai pukul 08.00.")
        scan = pdf.new_page(width=page.rect.width, height=page.rect.height)
        scan.insert_image(scan.rect, pixmap=image)
        return pdf.tobytes(deflate=True)


class ScanTest(unittest.TestCase):
    def test_image_only_and_mixed_pdfs(self):
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                data = scanned_pdf(mixed)
                with pymupdf.open(stream=data, filetype="pdf") as pdf:
                    self.assertFalse(pdf[-1].get_text().strip())
                updates = []
                corpus, errors = rag.build_index(
                    [("scan.pdf", data)], lambda pct, label: updates.append((pct, label))
                )
                self.assertFalse(errors)
                self.assertTrue(any("OCR" in label for _, label in updates))
                self.assertEqual(updates[-1][0], 100)
                page = 2 if mixed else 1
                text = " ".join(c["text"] for c in corpus[1] if c["page"] == page)
                text = " ".join(text.lower().split())
                self.assertIn("peminjaman buku", text)
                self.assertIn("14 hari", text)
                self.assertIn("renew books", text)
                if mixed:
                    native = [c["text"] for c in corpus[1] if c["page"] == 1]
                    self.assertEqual(native, ["Jam layanan mulai pukul 08.00."])

    def test_scanned_question_without_gemini(self):
        from streamlit.testing.v1 import AppTest

        with patch.object(rag, "ask_gemini", side_effect=RuntimeError("offline")):
            app = AppTest.from_file("app.py", default_timeout=30).run()
            app.file_uploader[0].upload("scan.pdf", scanned_pdf(), "application/pdf").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertFalse(app.info)
            self.assertEqual(app.get("progress")[0].value, 100)
            app.chat_input[0].set_value("Berapa lama durasi peminjaman buku?").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertFalse(app.expander)
            self.assertEqual(len(app.chat_message), 2)
            self.assertIn("14 hari", app.chat_message[1].text[0].value.lower())

    def test_native_header_with_scan(self):
        with pymupdf.open(stream=scanned_pdf(), filetype="pdf") as pdf:
            pdf[0].insert_text((20, 20), "Arsip Sekolah")
            data = pdf.tobytes()
        corpus, errors = rag.build_index([("arsip.pdf", data)])
        self.assertFalse(errors)
        text = " ".join(c["text"] for c in corpus[1])
        self.assertIn("Arsip Sekolah", text)
        self.assertIn("14 hari", text)

    def test_bad_scan_does_not_drop_other_pages(self):
        with patch.object(rag, "_ocr_text", side_effect=RuntimeError("OCR")):
            corpus, errors = rag.build_index([("arsip.pdf", scanned_pdf(mixed=True))])
            self.assertIn("halaman 2", errors[0])
            self.assertIn("08.00", corpus[1][0]["text"])
        with pymupdf.open() as pdf:
            pdf.new_page(width=240, height=100)
            corpus, errors = rag.build_index([("kosong.pdf", pdf.tobytes())])
        self.assertIsNone(corpus)
        self.assertIn("OCR", errors[0])

    def test_local_recovery_after_bad_response_and_retry_error(self):
        corpus, _ = rag.build_index([("scan.pdf", scanned_pdf())])
        invalid = rag.Answer(mode="pdf", answer="30 hari", source_ids=[888])
        with patch.object(rag, "ask_gemini", side_effect=[invalid, RuntimeError("busy")]):
            reply, _ = rag.answer(corpus, "Berapa lama pinjam buku?")
            self.assertIn("14 hari", reply)
            self.assertNotIn("30 hari", reply)
        with patch.object(rag, "ask_gemini", return_value=None):
            reply, _ = rag.answer(corpus, "ini tentang apa?")
            self.assertIn("Perpustakaan", reply)
            self.assertIn("14 hari", reply)

    def test_long_document_without_embedding_or_gemini(self):
        with pymupdf.open() as doc:
            for n in range(48):
                line = "Pengumpulan pada 15 Januari 2027." if n == 13 else f"Pelajaran {n}"
                doc.new_page().insert_text((30, 60), line)
            data = doc.tobytes()
        with patch.object(rag, "embed", side_effect=RuntimeError("offline")), \
                patch.object(rag, "ask_gemini", side_effect=RuntimeError("offline")):
            corpus, errors = rag.build_index([("panjang.pdf", data)])
            self.assertFalse(errors)
            reply, refs = rag.answer(corpus, "Kapan deadline tugasnya?")
            self.assertIn("15 Januari 2027", reply)
            self.assertEqual(refs[0]["page"], 14)
