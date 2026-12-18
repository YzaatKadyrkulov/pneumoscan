"""Database connection and schema.

SQLite is used by default. All SQL in this package is ANSI-style with
named parameters and no SQLite-only functions in queries, so a PostgreSQL
backend can later be added by implementing ``connect()`` for a
``postgresql://`` DATABASE_URL (e.g. with psycopg) and adapting the
parameter style — the repository layer (history.py) stays the same.

The database file lives in the private data/ directory, which is never
served over HTTP and is excluded from Git.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import config

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS examinations (
    exam_id            TEXT PRIMARY KEY,
    created_at         TEXT NOT NULL,          -- ISO-8601, UTC
    file_name          TEXT NOT NULL,          -- sanitised display name only
    source             TEXT NOT NULL,          -- 'upload' | 'sample'
    image_width        INTEGER NOT NULL,
    image_height       INTEGER NOT NULL,
    image_size_bytes   INTEGER NOT NULL,
    image_format       TEXT NOT NULL,
    predicted_class    TEXT NOT NULL,          -- 'NORMAL' | 'PNEUMONIA'
    pneumonia_score    REAL NOT NULL,          -- raw sigmoid output
    class_score        REAL NOT NULL,          -- score of predicted class
    quality_level      TEXT NOT NULL,          -- 'good' | 'acceptable' | 'poor'
    quality_json       TEXT NOT NULL,
    gradcam_available  INTEGER NOT NULL,
    processing_seconds REAL NOT NULL,
    model_version      TEXT NOT NULL,
    report_path        TEXT,                   -- relative to data dir
    preview_dir        TEXT,                   -- relative to data dir
    reference_code     TEXT                    -- optional pseudonymous code
);
CREATE INDEX IF NOT EXISTS idx_exam_created ON examinations (created_at);
CREATE TABLE IF NOT EXISTS schema_info (version INTEGER NOT NULL);
"""


def _restrict_permissions(path: Path) -> None:
    """Owner-only access where the OS supports POSIX permissions."""
    try:
        os.chmod(path, 0o700 if path.is_dir() else 0o600)
    except OSError:
        pass


def ensure_storage() -> None:
    for d in (config.DATA_DIR, config.REPORTS_DIR, config.EXAM_IMAGES_DIR):
        d.mkdir(parents=True, exist_ok=True)
        _restrict_permissions(d)


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10, detect_types=0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def session(db_path: Path | None = None):
    """Transaction scope: commit on success, rollback on error, always close."""
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    path = Path(db_path or config.DB_PATH)
    with session(path) as conn:
        conn.executescript(SCHEMA)
        if conn.execute("SELECT COUNT(*) FROM schema_info").fetchone()[0] == 0:
            conn.execute("INSERT INTO schema_info (version) VALUES (?)", (SCHEMA_VERSION,))
    _restrict_permissions(path)
