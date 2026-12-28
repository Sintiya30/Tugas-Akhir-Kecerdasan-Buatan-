import streamlit as st

from components.ui import heading
from config import TEAM

heading("About", "DocuChat AI · Intelligent Document Assistant")
st.markdown("""
### Tujuan penelitian

Mendemonstrasikan bagaimana pemilihan potongan dokumen memengaruhi ketepatan jawaban, dukungan sumber, dan waktu respons dalam tugas kelompok Informatika.

### Retrieval-Augmented Generation

RAG mencari kutipan dari kumpulan dokumen lalu menambahkan kutipan tersebut ke konteks model generatif. Chatbot konvensional umumnya menjawab memakai bobot model dan riwayat percakapan. Di DocuChat AI, pengguna dapat mengubah kumpulan dokumen dan memeriksa sumber jawaban.

### Arsitektur dan teknologi

Streamlit menampilkan antarmuka. PyMuPDF dan python-docx mengekstrak teks. LangChain menangani chunking dan panggilan Gemini. Sentence Transformers menghasilkan embedding multilingual di CPU dan FAISS menyimpan indeks lokal. SQLite menyimpan dokumen asli, pengaturan, percakapan, dan evaluasi.

### Kelebihan dan keterbatasan

- Kutipan membantu pengguna memeriksa sumber. Pengetahuan aplikasi dapat diperbarui lewat unggahan.
- OCR untuk PDF scan perlu dilakukan sebelum unggah. DOCX dan TXT tidak mempunyai rujukan halaman.
- Kualitas jawaban dipengaruhi ekstraksi, segmentasi, retrieval, model, dan ketersediaan informasi. Kutipan dapat diperiksa secara verbatim, sementara dukungannya terhadap setiap klaim tetap perlu ditinjau.
- Gemini memerlukan koneksi, akses model, dan kuota proyek.

### Anggota kelompok
""")
if TEAM:
    for name in TEAM:
        st.text(name)
else:
    st.info("Atur DOCUCHAT_TEAM di .env dengan nama yang dipisahkan titik koma, lalu jalankan ulang aplikasi.")

