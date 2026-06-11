"""SQLite persistence. A single .db file, easy to back up (copy) and deploy.
No ORM: the stdlib is enough and stays lightweight.

A single module-level connection, guarded by a lock (the app runs 1 worker).
The default journal mode (rollback) is kept on purpose: with WAL, copying the
lone .db file for backup could lose the latest writes. auto_vacuum=INCREMENTAL
so deleting thumbnails actually frees disk space.
"""
from __future__ import annotations
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone

DB_PATH = os.environ.get("DB_PATH", os.path.join("data", "lithonyme.db"))
_lock = threading.Lock()
_conn: sqlite3.Connection | None = None


def _connect() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        if _conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 0:
            _conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
            _conn.execute("VACUUM")    # required to enable it on an existing DB
    return _conn


def init():
    with _lock:
        conn = _connect()
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pebbles (
                    pk         INTEGER PRIMARY KEY AUTOINCREMENT,
                    id         TEXT NOT NULL,
                    name       TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    dhash      TEXT NOT NULL,
                    lab_l REAL, lab_a REAL, lab_b REAL,
                    hsv_h REAL, hsv_s REAL, hsv_v REAL,
                    elong REAL, circ REAL,
                    chips      TEXT NOT NULL,
                    thumb      BLOB NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_id ON pebbles(id)")


def insert(rec: dict, thumb: bytes) -> int:
    with _lock:
        conn = _connect()
        with conn:
            cur = conn.execute("""
                INSERT INTO pebbles
                  (id,name,created_at,dhash,lab_l,lab_a,lab_b,hsv_h,hsv_s,hsv_v,
                   elong,circ,chips,thumb)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                rec["id"], rec["name"], datetime.now(timezone.utc).isoformat(),
                rec["dhash"], rec["lab"][0], rec["lab"][1], rec["lab"][2],
                rec["hsv"][0], rec["hsv"][1], rec["hsv"][2],
                rec["elong"], rec["circ"], json.dumps(rec["chips"]),
                sqlite3.Binary(thumb),
            ))
            return cur.lastrowid


def _row_to_sig(row) -> dict:
    return {
        "pk": row["pk"], "id": row["id"], "name": row["name"],
        "created_at": row["created_at"], "dhash": row["dhash"],
        "lab": [row["lab_l"], row["lab_a"], row["lab_b"]],
        "elong": row["elong"], "circ": row["circ"],
        "chips": json.loads(row["chips"]),
    }


def all_signatures() -> list[dict]:
    """Everything but the thumbnail (for distance computation and listing)."""
    with _lock:
        rows = _connect().execute("""
            SELECT pk,id,name,created_at,dhash,lab_l,lab_a,lab_b,elong,circ,chips
            FROM pebbles
        """).fetchall()
    return [_row_to_sig(r) for r in rows]


def get_thumb(pk: int):
    with _lock:
        row = _connect().execute(
            "SELECT thumb FROM pebbles WHERE pk=?", (pk,)).fetchone()
    return bytes(row["thumb"]) if row else None


def delete(pk: int) -> bool:
    with _lock:
        conn = _connect()
        with conn:
            cur = conn.execute("DELETE FROM pebbles WHERE pk=?", (pk,))
            ok = cur.rowcount > 0
        if ok:
            conn.execute("PRAGMA incremental_vacuum")
    return ok


def count() -> int:
    with _lock:
        return _connect().execute(
            "SELECT COUNT(*) AS n FROM pebbles").fetchone()["n"]
