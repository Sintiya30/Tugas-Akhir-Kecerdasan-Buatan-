# DocuChat AI — Intelligent Document Assistant

DocuChat AI adalah aplikasi tugas kelompok Informatika untuk bertanya dalam Bahasa Indonesia atau Inggris berdasarkan PDF, DOCX, dan TXT. Aplikasi mencari potongan teks dengan FAISS sebelum mengirim konteks ke Gemini. RAG Explorer memperlihatkan dokumen, chunk, skor pencarian, dan konteks yang dipakai. Evaluation menyimpan hasil uji dan menyediakan ekspor CSV.

## Persyaratan

- Windows 10 atau 11 64-bit dan Python 3.12 64-bit. Instal Python dari [python.org](https://www.python.org/downloads/windows/) dan pastikan perintah `py -3.12 --version` tersedia.
- Gunakan ruang kosong beberapa GB untuk dependensi dan cache model. GPU bersifat opsional, dan aplikasi memakai CPU.
- Koneksi internet dibutuhkan untuk instalasi, unduhan model embedding pertama, dan panggilan Gemini.
- Buat key melalui [Google AI Studio](https://aistudio.google.com/apikey). Ketersediaan model dan kuota bergantung pada proyek.

## Instalasi dan menjalankan di Windows

Dari PowerShell di folder yang berisi `app.py`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Isi `GEMINI_API_KEY` di `.env`. Jika `GEMINI_MODEL` kosong, aplikasi memakai `gemini-3.5-flash-lite`. Bila proyek memakai model berbeda, isi ID model yang tersedia dari [katalog Gemini](https://aistudio.google.com/docs/models) atau atur melalui Settings. Pengaturan yang disimpan lewat UI mengungguli nilai awal dari `.env`. Untuk About, isi `DOCUCHAT_TEAM` dengan nama yang dipisahkan titik koma.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka [127.0.0.1:8501](http://127.0.0.1:8501). Perintah memakai interpreter virtual environment secara langsung sehingga aktivasi PowerShell bersifat opsional. Jika diinginkan, jalankan `.\.venv\Scripts\Activate.ps1` untuk mengaktifkan environment. Setelah mengubah `.env`, hentikan Streamlit dengan Ctrl+C dan jalankan ulang.

## Panduan penggunaan

1. Buka **Knowledge Base**, seret satu atau beberapa PDF, DOCX, atau TXT berukuran maksimal 20 MB per berkas, kemudian pilih **Proses dokumen**. Unggahan pertama dapat menunggu unduhan embedding multilingual.
2. Buka baris dokumen untuk melihat metadata dan pratinjau teks. Berkas dengan isi byte identik akan ditolak. Perubahan koleksi memperbarui indeks secara otomatis.
3. Di **Dashboard**, pilih **Uji koneksi Gemini**. Statistik halaman menghitung halaman PDF yang benar-benar tersedia.
4. Di **AI Chat**, pilih sumber atau kosongkan pilihan untuk memakai semua dokumen. Jawaban dapat disalin dari blok **Salin jawaban** lewat ikon salin. Tinjau **Sumber dan kutipan** untuk memeriksa bukti dan halaman. Regenerasi menggunakan pertanyaan serta pilihan sumber pada giliran terakhir. Ekspor menyimpan satu percakapan sebagai JSON.
5. Di **RAG Explorer**, tinjau dokumen asli, teks hasil ekstraksi dan pembersihan, chunk, dan dimensi embedding. Jalankan pertanyaan untuk melihat ranking, konteks aktual, jawaban, dan durasi. Pilihan **Sertakan jawaban Gemini** dapat dimatikan untuk mendemonstrasikan retrieval secara lokal.
6. Di **Evaluation**, isi pertanyaan serta, bila tersedia, jawaban acuan dan label dokumen relevan. Jalankan uji dan unduh hasil CSV.
7. Atur ID model, temperature, chunk size, overlap, dan Top-K di **Settings**. Default adalah 1000 karakter, overlap 200, Top-5, dan temperature 0,2. Perubahan chunking membangun ulang indeks. Tema berlaku pada sesi browser aktif.

## Arsitektur RAG

```mermaid
flowchart TD
    A[Unggahan PDF DOCX TXT] --> B[Ekstraksi dan pembersihan]
    A --> DB[(SQLite)]
    B --> C[Chunking LangChain dengan metadata]
    C --> D[Sentence Transformers multilingual]
    D --> E[(Snapshot FAISS lokal)]
    Q[Pertanyaan dan riwayat terbaru] --> R[Resolusi pertanyaan lanjutan]
    R --> S[Embedding query]
    E --> T[Top-K cosine similarity dengan filter dokumen]
    S --> T
    T --> U[Konteks JSON berisi chunk terpilih]
    U --> G[Gemini melalui LangChain]
    G --> H[Validasi kutipan verbatim]
    H --> I[Jawaban dan sumber]
    H --> DB
```

Embedding dinormalisasi, sehingga inner product FAISS setara dengan cosine similarity. Skor menunjukkan kemiripan semantik dan dapat dipakai untuk membandingkan urutan hasil dalam satu pencarian. Skor bukan probabilitas kebenaran. Riwayat hingga empat giliran membantu menyelesaikan rujukan dalam pertanyaan lanjutan. LangChain meminta respons terstruktur dengan sumber bernomor dan kutipan. Aplikasi memeriksa keberadaan setiap kutipan di chunk yang dirujuk dan menampilkan respons ketidaktersediaan saat konteks atau bukti tidak memadai. Isi dokumen diberi batas sebagai data tidak tepercaya dalam prompt.

SQLite menyimpan berkas asli, teks ekstraksi, pengaturan, percakapan dan evaluasi. Indeks FAISS tersimpan di `storage/vectorstore`. Metadata chunk dibuat secara deterministik dari dokumen dan pengaturan. Snapshot yang sesuai dipakai ulang ketika aplikasi dijalankan. Aplikasi dirancang untuk satu kelompok dengan penyimpanan lokal bersama. Penghapusan sumber mengeluarkannya dari pencarian berikutnya. Kutipan yang sudah tersimpan di riwayat chat atau evaluasi tetap dapat diperiksa. Gemini menerima pertanyaan, riwayat terbatas, dan potongan hasil retrieval.

## Skenario pengujian dan demo kelas

Unggah kedua berkas bertanda **DATA SINTETIS** dalam folder `examples`.

| Skenario | Pertanyaan atau tindakan | Hasil yang diperiksa |
| --- | --- | --- |
| Dasar | Berapa lama mahasiswa dapat meminjam buku? | 14 hari kalender dengan kutipan perpustakaan. |
| Lanjutan | Berapa lama perpanjangannya? | Tujuh hari dengan syarat buku belum dipesan. |
| Bahasa Inggris | How long is one computer session? | 90 minutes dengan kutipan laboratorium. |
| Filter | Pilih laboratorium dan tanyakan denda buku. | Informasi tidak tersedia dalam sumber terpilih. |
| Duplikasi | Unggah ulang salah satu berkas dengan nama berbeda. | Isi identik ditolak. |
| Evaluasi | Uji durasi pinjam dan beri label perpustakaan sebagai dokumen relevan. | Tinjau hasil perhitungan aktual dan ekspor CSV. |
| Lifecycle | Ubah ukuran chunk, hapus satu sumber, lalu muat ulang aplikasi. | Bandingkan jumlah chunk dan cari dari koleksi yang tersisa. |

Untuk presentasi, tampilkan Dashboard sebelum dan setelah unggah, jalankan pertanyaan lanjutan di AI Chat, lalu telusuri chunk dan konteksnya di RAG Explorer. Akhiri dengan satu pertanyaan yang diketahui jawabannya dan satu di luar koleksi. Perlihatkan kondisi metrik yang tidak dapat dihitung apabila label atau acuan kosong.

### Pengujian otomatis

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

Tes menggunakan SQLite, ekstraksi dokumen, FAISS, dan Streamlit AppTest sungguhan. Embedding deterministik serta respons Gemini tiruan dipakai pada tes otomatis untuk mengisolasi logika dan menghindari panggilan berbayar. Uji koneksi dan tanyakan salah satu pertanyaan demo untuk memeriksa Gemini menggunakan proyek sendiri.

## Metrik evaluasi

- **Semantic similarity** dihitung sebagai cosine similarity antara embedding jawaban aktual dan acuan. Metrik memerlukan keduanya.
- **Recall@K** dihitung pada tingkat dokumen. Pembilangnya adalah dokumen berlabel yang muncul di K chunk hasil pencarian. Penyebutnya adalah jumlah semua dokumen berlabel. Tanpa label, skor kosong.
- **Faithfulness** dan **answer relevance** memakai penilaian Gemini dengan rubrik 0, 1, 2 lalu dibagi dua. Penilaian memeriksa dukungan klaim berdasarkan konteks dan kecocokan jawaban dengan pertanyaan. Hasil adalah estimasi model dan memerlukan jawaban substantif.
- **Response time** diukur dengan jam monoton dari awal pipeline hingga hasil RAG selesai. Waktu kerja penilai dipisahkan. Kegagalan saat menghitung metrik dicatat pada hasil bila pipeline utama berhasil.

## Troubleshooting

| Gejala | Tindakan |
| --- | --- |
| `py -3.12` tidak tersedia | Instal Python 3.12 64-bit, buka PowerShell baru, dan cek `py -0p`. |
| PDF tidak memiliki teks | Lakukan OCR hingga teks dapat diseleksi, lalu unggah ulang. PDF berpassword perlu dibuka dan disimpan tanpa password terlebih dahulu. |
| TXT ditolak | Simpan sebagai UTF-8 atau UTF-16 dengan BOM dan pastikan berisi teks. |
| Model embedding gagal dimuat | Periksa internet, ruang disk, dan akses ke Hugging Face. Unduhan awal menghasilkan cache untuk pemakaian berikutnya. |
| Key ditolak atau model tidak ditemukan | Periksa key dan proyek di AI Studio, coba ID yang tersedia untuk proyek tersebut, lalu jalankan ulang jika mengubah `.env`. |
| Free tier tidak tersedia untuk proyek | Periksa status akses generasi pada proyek di [Google AI Studio](https://aistudio.google.com/docs/troubleshooting#project-unavailable) atau gunakan key dari proyek yang sudah memiliki akses. RAG Explorer tetap dapat mendemonstrasikan retrieval lokal. |
| Kuota habis | Periksa kuota proyek Gemini atau coba lagi setelah kuota tersedia. Evaluasi jawaban bisa memerlukan panggilan penilaian tambahan. |
| Indeks belum tersedia | Pilih **Bangun kembali indeks** di Dashboard. Pastikan folder `storage` dapat ditulis. |
| Port 8501 dipakai | Jalankan Streamlit dengan tambahan `--server.port 8502`. |
| Tab menampilkan Reconnecting | Buka tab baru di [127.0.0.1:8501](http://127.0.0.1:8501), sesuai alamat IPv4 yang dipakai server. Jika URL belum merespons, jalankan kembali perintah Streamlit dari folder proyek. |

## Struktur proyek

```text
app.py, config.py                Router, konfigurasi lingkungan
pages/                          Dashboard, AI Chat, Knowledge Base,
                                RAG Explorer, Evaluation, Settings, About
services/                       Ekstraksi, chunking, embedding, FAISS,
                                retrieval, Gemini, pipeline, evaluasi
database/                       Skema dan akses SQLite
components/, assets/            Komponen UI dan tema CSS
examples/                       Dua dokumen pengujian fiktif
storage/                        SQLite dan snapshot FAISS saat runtime
tests/                          Tes pipeline dan UI
.streamlit/                     Konfigurasi Streamlit
.env.example, requirements.txt  Konfigurasi dan dependensi
```

Referensi implementasi tersedia di [LangChain Gemini](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai), [Streamlit Navigation](https://docs.streamlit.io/develop/api-reference/navigation/st.navigation), [Sentence Transformers](https://sbert.net/docs/package_reference/sentence_transformer/model.html), [metrik FAISS](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances), dan [ekstraksi PyMuPDF](https://pymupdf.readthedocs.io/en/latest/recipes-text.html).

