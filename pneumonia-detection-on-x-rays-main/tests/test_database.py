import json
from datetime import date, timedelta

import pytest

from database.history import ExamRecord, HistoryRepository, safe_data_path
from utils.helpers import is_valid_exam_id, new_exam_id, now_local, to_iso


def _rec(exam_id=None, cls="NORMAL", quality="good", name="scan.jpg", when=None):
    return ExamRecord(
        exam_id=exam_id or new_exam_id(), created_at=to_iso(when or now_local()), file_name=name, source="upload",
        image_width=100, image_height=100, image_size_bytes=1234, image_format="JPEG", predicted_class=cls,
        pneumonia_score=0.2 if cls == "NORMAL" else 0.9, class_score=0.8 if cls == "NORMAL" else 0.9,
        quality_level=quality, quality_json=json.dumps({"level": quality, "checks": []}), gradcam_available=True,
        processing_seconds=1.5, model_version="test",
    )


@pytest.fixture
def repo(tmp_path):
    return HistoryRepository(db_path=tmp_path / "t.db", data_dir=tmp_path)


def test_exam_id_format():
    assert is_valid_exam_id(new_exam_id())
    assert len({new_exam_id() for _ in range(200)}) == 200


def test_insert_get_and_stats(repo):
    r = _rec(cls="PNEUMONIA")
    repo.add(r)
    got = repo.get(r.exam_id)
    assert got.predicted_class == "PNEUMONIA" and got.gradcam_available is True and got.quality["level"] == "good"
    repo.add(_rec())
    s = repo.stats()
    assert s["total"] == 2 and s["by_class"] == {"NORMAL": 1, "PNEUMONIA": 1}


def test_search_and_filters(repo):
    old = now_local() - timedelta(days=10)
    a, b, c = _rec(name="alpha.png"), _rec(cls="PNEUMONIA", quality="poor"), _rec(when=old)
    for r in (a, b, c):
        repo.add(r)
    assert [r.exam_id for r in repo.search(text=a.exam_id[-6:])] == [a.exam_id]
    assert [r.exam_id for r in repo.search(text="ALPHA")] == [a.exam_id]
    assert {r.exam_id for r in repo.search(predicted_class="PNEUMONIA")} == {b.exam_id}
    assert {r.exam_id for r in repo.search(quality_level="poor")} == {b.exam_id}
    today = date.today()
    assert c.exam_id not in {r.exam_id for r in repo.search(date_from=today - timedelta(days=2))}
    assert {r.exam_id for r in repo.search(date_to=today - timedelta(days=5))} == {c.exam_id}
    assert repo.count(text="%") == 0 and repo.count(text="_") == 0  # wildcards are escaped
    assert repo.count(text="'; DROP TABLE examinations; --") == 0 and repo.count() == 3
    assert repo.search(limit=2)[0].created_at >= repo.search(limit=2)[1].created_at  # newest first


def test_delete_removes_files(repo, tmp_path):
    r = _rec()
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / f"{r.exam_id}.pdf").write_bytes(b"%PDF")
    (tmp_path / "exams" / r.exam_id).mkdir(parents=True)
    (tmp_path / "exams" / r.exam_id / "original.png").write_bytes(b"x")
    r.report_path, r.preview_dir = f"reports/{r.exam_id}.pdf", f"exams/{r.exam_id}"
    repo.add(r)
    assert repo.delete(r.exam_id) is True
    assert repo.get(r.exam_id) is None
    assert not (tmp_path / "reports" / f"{r.exam_id}.pdf").exists() and not (tmp_path / "exams" / r.exam_id).exists()
    assert repo.delete(r.exam_id) is False


def test_path_traversal_rejected(tmp_path):
    assert safe_data_path("../../etc/passwd", tmp_path) is None
    assert safe_data_path("reports/x.pdf", tmp_path) == (tmp_path / "reports" / "x.pdf").resolve()
    assert safe_data_path(None, tmp_path) is None


def test_duplicate_id_rejected(repo):
    r = _rec()
    repo.add(r)
    with pytest.raises(Exception):
        repo.add(r)


def test_session_repository_is_memory_only_and_isolated(tmp_path, monkeypatch):
    """Public demo mode: records and files never touch the disk and are private per session."""
    from database.history import SessionHistoryRepository
    monkeypatch.chdir(tmp_path)
    a, b = SessionHistoryRepository(), SessionHistoryRepository()
    from dataclasses import replace
    rec = replace(_rec("EX-20260101-AAAAAA"), report_path="reports/EX-20260101-AAAAAA.pdf",
                  preview_dir="exams/EX-20260101-AAAAAA")
    a.add(rec)
    a.write_file("reports/EX-20260101-AAAAAA.pdf", b"%PDF-test")
    a.write_file("exams/EX-20260101-AAAAAA/original.png", b"png")
    assert a.get(rec.exam_id) is not None and a.count() == 1
    assert b.count() == 0 and b.get(rec.exam_id) is None            # other visitor sees nothing
    assert a.read_file("reports/EX-20260101-AAAAAA.pdf") == b"%PDF-test"
    assert b.read_file("reports/EX-20260101-AAAAAA.pdf") is None
    assert list(tmp_path.iterdir()) == []                              # nothing written to disk
    assert a.delete(rec.exam_id) and a.count() == 0
    assert a.read_file("reports/EX-20260101-AAAAAA.pdf") is None
    assert a.read_file("exams/EX-20260101-AAAAAA/original.png") is None
