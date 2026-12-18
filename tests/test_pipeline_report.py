"""End-to-end: validation → quality → inference → Grad-CAM → PDF → history."""
import re

import pytest

from core.pipeline import run_analysis
from database.history import HistoryRepository, safe_data_path
from utils.validation import load_and_validate


@pytest.fixture
def repo(tmp_path):
    return HistoryRepository(db_path=tmp_path / "t.db", data_dir=tmp_path)


def test_full_analysis_saves_record_report_and_previews(repo, pneumonia_sample, tmp_path):
    li = load_and_validate(pneumonia_sample.path.read_bytes(), pneumonia_sample.name)
    res = run_analysis(li, source="sample", reference_code="TEST-01", repo=repo)
    assert not res.storage_errors
    assert res.prediction.predicted_class in ("NORMAL", "PNEUMONIA")
    assert res.processing_seconds > 0 and res.gradcam.cam is not None and res.overlay is not None

    # PDF
    assert res.pdf_bytes.startswith(b"%PDF") and len(res.pdf_bytes) > 20_000
    assert len(re.findall(rb"/Type /Page\b", res.pdf_bytes)) >= 2
    assert b"DejaVu" in res.pdf_bytes  # Cyrillic-capable font embedded

    # History
    rec = repo.get(res.exam_id)
    assert rec.predicted_class == res.prediction.predicted_class
    assert rec.class_score == pytest.approx(res.prediction.class_score)
    assert rec.reference_code == "TEST-01" and rec.file_name == pneumonia_sample.name
    assert safe_data_path(rec.report_path, tmp_path).read_bytes() == res.pdf_bytes
    assert (safe_data_path(rec.preview_dir, tmp_path) / "overlay.png").is_file()
    assert rec.model_version and rec.processing_seconds > 0

    assert repo.delete(res.exam_id)
    assert repo.count() == 0


def test_pdf_text_is_russian(repo, normal_sample):
    pypdf = pytest.importorskip("pypdf")
    import io
    li = load_and_validate(normal_sample.path.read_bytes(), normal_sample.name)
    res = run_analysis(li, repo=repo, save=False)
    text = "".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(res.pdf_bytes)).pages)
    for phrase in ("Номер исследования", "Качество изображения", "Результат модели", "Медицинский дисклеймер",
                   "Технические ограничения", res.exam_id):
        assert phrase in text
    assert "диагноз" in text  # disclaimer present


def test_storage_failure_does_not_lose_result(normal_sample, monkeypatch, tmp_path):
    class Broken(HistoryRepository):
        def add(self, rec):
            raise OSError("disk full")
    li = load_and_validate(normal_sample.path.read_bytes(), normal_sample.name)
    res = run_analysis(li, repo=Broken(db_path=tmp_path / "b.db", data_dir=tmp_path))
    assert res.prediction and res.pdf_bytes
    assert res.storage_errors == ["Результат не удалось сохранить в истории исследований."]


@pytest.mark.parametrize("exam_id", ["EX-20261219-0DDFEC", "EX-20261219-WWWWWWWWWWWWWWWWWWWW"])
def test_pdf_header_texts_do_not_overlap(exam_id):
    from reportlab.lib.pagesizes import A4
    from reports.pdf_generator import HEADER_H, header_layout
    items = header_layout(exam_id)
    assert {i["key"] for i in items} == {"title", "report_id", "subtitle", "disclaimer"}
    w, h = A4
    for it in items:
        x0, y0, x1, y1 = it["bbox"]
        assert x0 >= 18 * 72 / 25.4 - 0.01 and x1 <= w - 18 * 72 / 25.4 + 0.01, it["key"]   # inside page margins
        assert y0 >= h - HEADER_H and y1 <= h, it["key"]                                     # inside the band
        assert it["size"] >= 6.5, it["key"]                                                  # still readable
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            ax0, ay0, ax1, ay1 = a["bbox"]
            bx0, by0, bx1, by1 = b["bbox"]
            overlap = ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1
            assert not overlap, (a["key"], b["key"])
