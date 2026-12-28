import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from config import DEFAULTS, STORAGE

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, size INTEGER NOT NULL,
    pages INTEGER, sections TEXT NOT NULL, added TEXT NOT NULL, original BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS configuration (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chats (id INTEGER PRIMARY KEY, title TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY, chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    question TEXT NOT NULL, scope TEXT NOT NULL, result TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY, created TEXT NOT NULL, payload TEXT NOT NULL
);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    STORAGE.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(STORAGE / "docuchat.sqlite3", timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript(SCHEMA)
        with connection:
            yield connection
    finally:
        connection.close()


def settings(db):
    row = db.execute("SELECT payload FROM configuration WHERE id=1").fetchone()
    return DEFAULTS | (json.loads(row["payload"]) if row else {})


def documents(db):
    rows = db.execute("SELECT id,name,size,pages,sections,added FROM documents ORDER BY id")
    return [dict(row) | {"sections": json.loads(row["sections"])} for row in rows]


def turns(db, chat_id):
    rows = db.execute("SELECT * FROM turns WHERE chat_id=? ORDER BY id", (chat_id,))
    return [dict(row) | {"scope": json.loads(row["scope"]), "result": json.loads(row["result"])}
            for row in rows]

