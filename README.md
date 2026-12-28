# RAG Chatbot

Aplikasi Streamlit satu halaman untuk percakapan umum dan tanya jawab PDF dalam Bahasa Indonesia. Riwayat dan indeks hanya disimpan selama sesi browser.

## Instalasi di Windows

Gunakan Python 3.12 64-bit. Jalankan PowerShell dari folder proyek.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Isi `GEMINI_API_KEY` dengan key proyek yang memiliki akses generasi dari [Google AI Studio](https://aistudio.google.com/apikey). Sesuaikan `GEMINI_MODEL` bila proyek menggunakan model berbeda. Jalankan ulang server setelah mengubah `.env`.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka [127.0.0.1:8501](http://127.0.0.1:8501). Unggah satu atau beberapa PDF di sidebar. Pemrosesan dimulai otomatis. Ukuran maksimum 20 MB per berkas. PDF hasil scan diproses otomatis di komputer. Tunggu hingga progres mencapai 100%. Pada penggunaan pertama, Sentence Transformers mungkin perlu mengunduh model embedding.

Tanyakan sesuatu di bagian bawah. Bagian pendukung disimpan dalam sesi tanpa menampilkan panel sumber. **Hapus percakapan** mengosongkan riwayat sesi. **Ganti dokumen** mengosongkan unggahan, indeks, dan riwayat agar percakapan baru memakai sumber yang sesuai.

## Membaca hasil scan

Aplikasi menggunakan mesin Tesseract di PyMuPDF dengan data bahasa Indonesia dan Inggris dari [tessdata_fast 4.1.0](https://github.com/tesseract-ocr/tessdata_fast/tree/4.1.0). Saat memindahkan proyek, sertakan folder `tessdata` berisi ind.traineddata, eng.traineddata, dan LICENSE. Tidak perlu memasang aplikasi Tesseract terpisah.

OCR bekerja lokal pada halaman tanpa teks serta halaman dengan sedikit teks dan gambar besar. PDF biasa tetap dibaca langsung. Hasil bisa kurang tepat pada tulisan tangan, scan buram atau miring, dan tabel rumit. Periksa kembali angka penting. Bila suatu halaman tidak terbaca, halaman lain tetap bisa digunakan. OCR tidak mengubah PDF asli.

Saat Gemini tidak merespons, aplikasi dapat menyusun gambaran dari judul dan instruksi atau mencari kalimat terkait dalam teks PDF. Hasil lokal terbatas pada kata dan informasi yang terbaca. Percakapan umum tanpa dokumen tetap memerlukan Gemini. Jika indeks semantik gagal dibuat, aplikasi memakai pencarian kata.

## Cara kerja

PDF bersifat opsional. Pesan, maksimal lima putaran percakapan terakhir, dan sebagian atau seluruh teks dari PDF aktif, termasuk hasil OCR, dikirim ke Gemini saat bertanya. Mengubah pilihan dokumen memulai percakapan baru.

PyMuPDF mengambil teks per halaman. LangChain membagi teks menjadi potongan. Hingga 40 potongan dapat dipakai langsung tanpa memuat model pencarian. Untuk dokumen lebih panjang, aplikasi membuat indeks FAISS. Di atas 40 potongan, aplikasi memilih hasil pencarian, judul bagian, konteks sebelumnya, dan sampel dari awal hingga akhir. Ringkasan dokumen panjang dapat melewatkan detail.

Gemini menafsirkan maksud berdasarkan pertanyaan dan riwayat. Gemini memilih nomor bagian pendukung. Aplikasi memeriksa apakah nomor itu tersedia dan mengambil teks aslinya secara lokal. Ini tidak memverifikasi setiap klaim. Untuk permintaan gambaran umum, aplikasi bisa menyusun garis besar dari judul dan instruksi jika model tidak memberikan rujukan yang dapat digunakan atau layanan sedang bermasalah.

Alur lokal terdiri dari `app.py` dan `rag.py`. Source code versi sebelumnya disimpan di `legacy/`.

## Pengujian

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_rag test_scan
.\.venv\Scripts\python.exe -m pip check
```

Uji manual dengan PDF yang berisi fakta sederhana. Tanyakan fakta itu, lalu tanyakan informasi yang tidak tercantum dalam PDF. Periksa jawaban dan respons saat bukti tidak tersedia. Jika Gemini menolak akses generasi, periksa izin atau kuota proyek.
