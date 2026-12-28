import hashlib
import io
import re
from pathlib import PureWindowsPath
from zipfile import BadZipFile, ZipFile

import pymupdf
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from lxml.etree import XMLSyntaxError

from config import MAX_MB
from database.database import now


def clean(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract(name, raw):
    if not name or PureWindowsPath(name).name != name or ":" in name or any(ord(c) < 32 for c in name):
        raise ValueError("Nama berkas tidak valid.")
    suffix = PureWindowsPath(name).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt"}:
        raise ValueError("Format yang didukung adalah PDF, DOCX, dan TXT.")
    if not 0 < len(raw) <= MAX_MB * 1024**2:
        raise ValueError(f"Berkas harus berisi data dan berukuran maksimal {MAX_MB} MB.")
    pages = None
    try:
        if suffix == ".pdf":
            if b"%PDF-" not in raw[:1024]:
                raise ValueError("Berkas tidak memiliki header PDF yang valid.")
            with pymupdf.open(stream=raw, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise ValueError("PDF berpassword tidak dapat diproses.")
                pages = len(pdf)
                sections = [(number, page.get_text(sort=True)) for number, page in enumerate(pdf, 1)]
        elif suffix == ".docx":
            with ZipFile(io.BytesIO(raw)) as archive:
                if sum(info.file_size for info in archive.infolist()) > 100 * 1024**2:
                    raise ValueError("Ukuran isi DOCX setelah ekstraksi terlalu besar.")
            doc = Document(io.BytesIO(raw))
            blocks = []
            for item in doc.iter_inner_content():
                if hasattr(item, "text"):
                    blocks.append(item.text)
                else:
                    blocks.extend(" | ".join(cell.text for cell in row.cells) for row in item.rows)
            sections = [(None, "\n".join(blocks))]
        else:
            codec = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            source = raw.decode(codec)
            if "\x00" in source:
                raise ValueError("TXT harus berupa teks UTF-8 atau UTF-16 dengan BOM.")
            sections = [(None, source)]
    except UnicodeError:
        raise ValueError("TXT harus berupa teks UTF-8 atau UTF-16 dengan BOM.") from None
    except (pymupdf.FileDataError, BadZipFile, PackageNotFoundError, XMLSyntaxError,
            KeyError, OSError, RuntimeError):
        raise ValueError("Berkas rusak atau isi tidak sesuai dengan formatnya.") from None
    sections = [(page, clean(text)) for page, text in sections]
    if not any(text for _, text in sections):
        message = "PDF tidak memiliki teks terbaca. Untuk PDF hasil scan, lakukan OCR terlebih dahulu."
        raise ValueError(message if suffix == ".pdf" else "Isi dokumen kosong.")
    return {
        "id": hashlib.sha256(raw).hexdigest(), "name": name, "size": len(raw),
        "pages": pages, "sections": sections, "added": now(), "original": raw,
    }

