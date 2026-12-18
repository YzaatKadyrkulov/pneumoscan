"""Repository for examination records (CRUD + statistics).

File paths are stored *relative* to the data directory and are always
resolved and checked to stay inside it before reading or deleting, so a
tampered database row cannot point the app at arbitrary files.
"""
from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import config
from database.db import SCHEMA, init_db, session

log = logging.getLogger(__name__)

COLUMNS = (
    "exam_id", "created_at", "file_name", "source", "image_width", "image_height",
    "image_size_bytes", "image_format", "predicted_class", "pneumonia_score", "class_score",
    "quality_level", "quality_json", "gradcam_available", "processing_seconds",
    "model_version", "report_path", "preview_dir", "reference_code",
)


@dataclass
class ExamRecord:
    exam_id: str
    created_at: str
    file_name: str
    source: str
    image_width: int
    image_height: int
    image_size_bytes: int
    image_format: str
    predicted_class: str
    pneumonia_score: float
    class_score: float
    quality_level: str
    quality_json: str
    gradcam_available: bool
    processing_seconds: float
    model_version: str
    report_path: str | None = None
    preview_dir: str | None = None
    reference_code: str | None = None

    @property
    def quality(self) -> dict:
        return json.loads(self.quality_json or "{}")


def safe_data_path(rel: str | None, base: Path | None = None) -> Path | None:
    """Resolve a stored relative path; return None if it escapes the data dir."""
    if not rel:
        return None
    base = (base or config.DATA_DIR).resolve()
    p = (base / rel).resolve()
    try:
        p.relative_to(base)
    except ValueError:
        log.warning("Rejected path outside data directory")
        return None
    return p


class HistoryRepository:
    def __init__(self, db_path: Path | None = None, data_dir: Path | None = None):
        self.db_path = Path(db_path or config.DB_PATH)
        self.data_dir = Path(data_dir or config.DATA_DIR)
        init_db(self.db_path)

    def _session(self):
        return session(self.db_path)

    # -- private files (PDF report, previews), paths relative to data_dir ---
    def write_file(self, rel: str, data: bytes) -> None:
        p = safe_data_path(rel, self.data_dir)
        if p is None:
            raise ValueError("path outside data directory")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def read_file(self, rel: str | None) -> bytes | None:
        p = safe_data_path(rel, self.data_dir)
        return p.read_bytes() if p and p.is_file() else None

    def _delete_files(self, rec: "ExamRecord") -> None:
        report = safe_data_path(rec.report_path, self.data_dir)
        if report and report.is_file():
            report.unlink()
        preview = safe_data_path(rec.preview_dir, self.data_dir)
        if preview and preview.is_dir() and preview != self.data_dir.resolve():
            shutil.rmtree(preview, ignore_errors=True)

    # -- write -----------------------------------------------------------
    def add(self, rec: ExamRecord) -> None:
        row = asdict(rec)
        row["gradcam_available"] = int(bool(rec.gradcam_available))
        cols = ", ".join(COLUMNS)
        params = ", ".join(f":{c}" for c in COLUMNS)
        with self._session() as conn:
            conn.execute(f"INSERT INTO examinations ({cols}) VALUES ({params})", row)

    def set_report_path(self, exam_id: str, rel_path: str) -> None:
        with self._session() as conn:
            conn.execute("UPDATE examinations SET report_path = :p WHERE exam_id = :id", {"p": rel_path, "id": exam_id})

    def delete(self, exam_id: str) -> bool:
        rec = self.get(exam_id)
        if rec is None:
            return False
        # Remove private files first, then the row.
        self._delete_files(rec)
        with self._session() as conn:
            conn.execute("DELETE FROM examinations WHERE exam_id = :id", {"id": exam_id})
        log.info("Examination record deleted: %s", exam_id)
        return True

    # -- read ------------------------------------------------------------
    @staticmethod
    def _row(r) -> ExamRecord:
        d = dict(r)
        d["gradcam_available"] = bool(d["gradcam_available"])
        return ExamRecord(**d)

    def get(self, exam_id: str) -> ExamRecord | None:
        with self._session() as conn:
            r = conn.execute("SELECT * FROM examinations WHERE exam_id = :id", {"id": exam_id}).fetchone()
        return self._row(r) if r else None

    def search(
        self,
        text: str = "",
        date_from: date | None = None,
        date_to: date | None = None,
        predicted_class: str | None = None,
        quality_level: str | None = None,
        limit: int = 500,
        offset: int = 0,
    ) -> list[ExamRecord]:
        where, p = self._filters(text, date_from, date_to, predicted_class, quality_level)
        p.update(limit=int(limit), offset=int(offset))
        sql = f"SELECT * FROM examinations {where} ORDER BY created_at DESC LIMIT :limit OFFSET :offset"
        with self._session() as conn:
            return [self._row(r) for r in conn.execute(sql, p).fetchall()]

    def count(self, **filters) -> int:
        where, p = self._filters(**filters) if filters else ("", {})
        with self._session() as conn:
            return int(conn.execute(f"SELECT COUNT(*) FROM examinations {where}", p).fetchone()[0])

    def recent(self, n: int = 5) -> list[ExamRecord]:
        return self.search(limit=n)

    def stats(self) -> dict:
        with self._session() as conn:
            by_class = dict(conn.execute(
                "SELECT predicted_class, COUNT(*) FROM examinations GROUP BY predicted_class").fetchall())
            by_quality = dict(conn.execute(
                "SELECT quality_level, COUNT(*) FROM examinations GROUP BY quality_level").fetchall())
            avg = conn.execute("SELECT AVG(processing_seconds) FROM examinations").fetchone()[0]
        return {
            "total": sum(by_class.values()),
            "by_class": by_class,
            "by_quality": by_quality,
            "avg_processing": float(avg) if avg is not None else None,
        }

    @staticmethod
    def _filters(text="", date_from=None, date_to=None, predicted_class=None, quality_level=None):
        clauses, p = [], {}
        text = (text or "").strip()
        if text:
            # LIKE wildcards in user input are escaped; parameters prevent injection.
            esc = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("(UPPER(exam_id) LIKE :q ESCAPE '\\' OR UPPER(file_name) LIKE :q ESCAPE '\\' "
                           "OR UPPER(COALESCE(reference_code, '')) LIKE :q ESCAPE '\\')")
            p["q"] = f"%{esc.upper()}%"
        if date_from:
            clauses.append("created_at >= :df")
            p["df"] = _utc_iso(datetime.combine(date_from, time.min))
        if date_to:
            clauses.append("created_at < :dt")
            p["dt"] = _utc_iso(datetime.combine(date_to + timedelta(days=1), time.min))
        if predicted_class:
            clauses.append("predicted_class = :cls")
            p["cls"] = predicted_class
        if quality_level:
            clauses.append("quality_level = :ql")
            p["ql"] = quality_level
        return ("WHERE " + " AND ".join(clauses)) if clauses else "", p


class SessionHistoryRepository(HistoryRepository):
    """History for the public demo mode: nothing is written to disk.

    Same SQL as HistoryRepository, but on a private in-memory SQLite database
    (one per browser session) and with files kept in a dict. The data exists only
    while the visitor's session is alive and is never visible to other visitors.
    """

    def __init__(self):  # noqa: D107 — deliberately does not call super().__init__ (no disk access)
        self.db_path = None
        self.data_dir = None
        self._uri = f"file:pneumoscan_{uuid.uuid4().hex}?mode=memory&cache=shared"
        # The keeper connection keeps the shared in-memory database alive.
        self._keeper = sqlite3.connect(self._uri, uri=True, check_same_thread=False)
        self._keeper.executescript(SCHEMA)
        self._keeper.commit()
        self._files: dict[str, bytes] = {}

    @contextmanager
    def _session(self):
        conn = sqlite3.connect(self._uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def write_file(self, rel: str, data: bytes) -> None:
        self._files[rel] = data

    def read_file(self, rel: str | None) -> bytes | None:
        return self._files.get(rel) if rel else None

    def _delete_files(self, rec: "ExamRecord") -> None:
        for key in [k for k in self._files if k == rec.report_path
                    or (rec.preview_dir and k.startswith(rec.preview_dir + "/"))]:
            del self._files[key]


def _utc_iso(local_naive: datetime) -> str:
    """Local calendar boundary → UTC ISO string comparable with created_at."""
    from utils.helpers import to_iso

    return to_iso(local_naive.astimezone())
