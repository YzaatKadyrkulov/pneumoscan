"""End-to-end analysis: quality → inference → Grad-CAM → report → history.

Keeps the UI thin: pages call ``run_analysis`` and render the result.
Logging deliberately records only the examination ID and technical status —
never file names, image content or optional reference codes.
"""
from __future__ import annotations

import io
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime

from PIL import Image

import config
from core.explainability import GradCamResult, compute_gradcam, display_base, heatmap_image, overlay_image
from core.image_quality import QualityReport, assess_quality
from core.predictor import Prediction, get_predictor
from utils.helpers import new_exam_id, now_local, to_iso
from utils.validation import LoadedImage

log = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    exam_id: str
    created_at: datetime
    file_name: str
    source: str                     # "upload" | "sample"
    width: int
    height: int
    size_bytes: int
    image_format: str
    image_mode: str
    quality: QualityReport
    prediction: Prediction
    gradcam: GradCamResult
    processing_seconds: float
    base_image: Image.Image
    heatmap: Image.Image | None
    overlay: Image.Image | None
    reference_code: str | None = None
    pdf_bytes: bytes | None = None
    storage_errors: list[str] = field(default_factory=list)


def run_analysis(
    loaded: LoadedImage,
    source: str = "upload",
    reference_code: str | None = None,
    quality: QualityReport | None = None,
    repo=None,
    save: bool = True,
) -> AnalysisResult:
    t0 = time.perf_counter()
    created = now_local()
    exam_id = new_exam_id(created)

    quality = quality or assess_quality(loaded.image)
    predictor = get_predictor()
    prediction, batch = predictor.predict_image(loaded.image)
    cam = compute_gradcam(predictor, batch, prediction.predicted_class)

    base = display_base(loaded.image)
    heat = heatmap_image(cam.cam, base.size) if cam.cam is not None else None
    over = overlay_image(base, cam.cam) if cam.cam is not None else None

    result = AnalysisResult(
        exam_id=exam_id, created_at=created, file_name=loaded.filename, source=source,
        width=loaded.width, height=loaded.height, size_bytes=loaded.size_bytes,
        image_format=loaded.format, image_mode=loaded.mode, quality=quality,
        prediction=prediction, gradcam=cam, processing_seconds=0.0,
        base_image=base, heatmap=heat, overlay=over, reference_code=reference_code or None,
    )
    result.processing_seconds = time.perf_counter() - t0

    # The report is generated even if saving to history fails.
    from reports.pdf_generator import generate_pdf

    try:
        result.pdf_bytes = generate_pdf(result)
    except Exception:
        log.exception("PDF generation failed for %s", exam_id)
        result.storage_errors.append("Не удалось сформировать PDF-отчёт.")

    if save:
        _persist(result, repo)
    log.info("Analysis %s finished in %.2fs", exam_id, result.processing_seconds)
    return result


def _persist(result: AnalysisResult, repo=None) -> None:
    from database.db import ensure_storage
    from database.history import ExamRecord, HistoryRepository

    try:
        if repo is None:
            ensure_storage()
            repo = HistoryRepository()
        report_rel = preview_rel = None

        if result.pdf_bytes:
            report_rel = f"reports/{result.exam_id}.pdf"
            repo.write_file(report_rel, result.pdf_bytes)

        if config.STORE_PREVIEWS:
            preview_rel = f"exams/{result.exam_id}"
            repo.write_file(f"{preview_rel}/original.png", _small_png(result.base_image))
            if result.overlay is not None:
                repo.write_file(f"{preview_rel}/overlay.png", _small_png(result.overlay))
                repo.write_file(f"{preview_rel}/heatmap.png", _small_png(result.heatmap))

        p = result.prediction
        repo.add(ExamRecord(
            exam_id=result.exam_id, created_at=to_iso(result.created_at), file_name=result.file_name,
            source=result.source, image_width=result.width, image_height=result.height,
            image_size_bytes=result.size_bytes, image_format=result.image_format,
            predicted_class=p.predicted_class, pneumonia_score=p.pneumonia_score,
            class_score=p.class_score, quality_level=result.quality.level,
            quality_json=json.dumps(result.quality.to_dict(), ensure_ascii=False),
            gradcam_available=result.gradcam.cam is not None,
            processing_seconds=result.processing_seconds, model_version=config.MODEL_VERSION,
            report_path=report_rel, preview_dir=preview_rel, reference_code=result.reference_code,
        ))
    except Exception:
        log.exception("Saving examination %s failed", result.exam_id)
        result.storage_errors.append("Результат не удалось сохранить в истории исследований.")


def _small_png(img: Image.Image) -> bytes:
    im = img.copy()
    im.thumbnail((config.PREVIEW_MAX_SIDE, config.PREVIEW_MAX_SIDE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def image_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
