import json
from threading import RLock

from database.database import connect, documents, settings
from services.document_loader import extract
from services.vector_store import open_index, prune

LOCK = RLock()


def prune_committed(db):
    db.execute("BEGIN IMMEDIATE")
    prune(documents(db), settings(db))


def add(name, raw):
    doc = extract(name, raw)
    with LOCK, connect() as db:
        db.execute("BEGIN IMMEDIATE")
        existing = documents(db)
        if any(item["id"] == doc["id"] for item in existing):
            raise ValueError("Dokumen dengan isi berkas yang sama sudah diunggah.")
        current = settings(db)
        updated = existing + [doc]
        open_index(updated, current, build=True)
        db.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?)",
            (doc["id"], doc["name"], doc["size"], doc["pages"], json.dumps(doc["sections"]),
             doc["added"], raw),
        )
        db.commit()
        prune_committed(db)


def remove(doc_id):
    with LOCK, connect() as db:
        db.execute("BEGIN IMMEDIATE")
        updated = [doc for doc in documents(db) if doc["id"] != doc_id]
        current = settings(db)
        open_index(updated, current, build=True)
        db.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        db.commit()
        prune_committed(db)


def save_settings(updated):
    if not 0 <= updated["overlap"] < updated["size"] or not updated["model"].strip():
        raise ValueError("Isi ID model dan pilih overlap lebih kecil dari ukuran chunk.")
    with LOCK, connect() as db:
        db.execute("BEGIN IMMEDIATE")
        docs = documents(db)
        previous = settings(db)
        if any(previous[key] != updated[key] for key in ("size", "overlap")):
            open_index(docs, updated, build=True)
        db.execute("INSERT OR REPLACE INTO configuration VALUES (1,?)", (json.dumps(updated),))
        db.commit()
        prune_committed(db)


def index_state(build=False):
    with LOCK, connect() as db:
        db.execute("BEGIN IMMEDIATE")
        docs, current = documents(db), settings(db)
        index, chunks = open_index(docs, current, build=build)
    return docs, current, index, chunks

