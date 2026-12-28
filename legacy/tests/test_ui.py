import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from services.knowledge_base import add
from services.llm_service import Evidence, GroundedAnswer
from tests.test_pipeline import deterministic_vectors

APP = Path(__file__).resolve().parents[1] / "app.py"


class TestStreamlit(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("database.database.STORAGE", directory))
        self.enterContext(patch("services.vector_store.STORAGE", directory))

    def test_all_pages_render(self):
        with patch("services.vector_store.embed", deterministic_vectors):
            add("demo.txt", b"Tiga buku untuk peserta.")
        for name in ("dashboard", "chatbot", "documents", "rag_explorer", "evaluation", "settings", "about"):
            with self.subTest(page=name):
                app = AppTest.from_file(str(APP), default_timeout=20).run()
                if name != "dashboard":
                    app.switch_page(f"pages/{name}.py").run()
                self.assertFalse(app.exception, str(app.exception))

    def test_settings_and_theme(self):
        app = AppTest.from_file(str(APP), default_timeout=20).run()
        app.switch_page("pages/settings.py").run()
        next(item for item in app.number_input if item.label == "Top-K").set_value(3)
        next(item for item in app.button if item.label == "Simpan pengaturan").click().run()
        self.assertFalse(app.exception, str(app.exception))
        self.assertEqual(next(item for item in app.number_input if item.label == "Top-K").value, 3)
        app.radio[0].set_value("Gelap").run()
        self.assertFalse(app.exception, str(app.exception))
        self.assertEqual(app.session_state["appearance"], "Gelap")

    def test_chat_send_regenerate_and_delete(self):
        with patch("services.vector_store.embed", deterministic_vectors):
            add("demo.txt", b"Tiga buku untuk peserta.")
        response = GroundedAnswer(found=True, answer="Tiga buku [1].",
                                  evidence=[Evidence(source=1, quote="Tiga buku")])
        with (patch("services.retriever.embed", deterministic_vectors),
              patch("services.rag_pipeline.invoke", return_value=response) as gemini):
            app = AppTest.from_file(str(APP), default_timeout=20).run()
            app.switch_page("pages/chatbot.py").run()
            app.chat_input[0].set_value("Berapa buku?").run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertEqual(len(app.chat_message), 2)
            self.assertIsNotNone(app.selectbox(key="chat_select").value)
            next(item for item in app.button if item.label == "Buat ulang jawaban terakhir").click().run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertEqual(len(app.chat_message), 2)
            self.assertEqual(gemini.call_count, 2)
            next(item for item in app.checkbox if item.label == "Konfirmasi hapus percakapan").check().run()
            next(item for item in app.button if item.label == "Hapus riwayat").click().run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertEqual(len(app.chat_message), 0)

