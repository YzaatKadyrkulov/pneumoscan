"""Results dashboard shared by the analysis page and the history page."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from html import escape

import numpy as np
import streamlit as st
from PIL import Image

import config
from components import ui
from core import model_card
from core.explainability import overlay_image
from utils.helpers import class_ru, fmt_bytes, fmt_datetime, fmt_pct, fmt_seconds


@dataclass
class ResultView:
    exam_id: str
    created_at: datetime
    file_name: str
    source: str
    width: int
    height: int
    size_bytes: int
    predicted_class: str
    class_score: float
    pneumonia_score: float
    quality: dict                     # QualityReport.to_dict()
    processing_seconds: float
    model_version: str
    base_image: Image.Image | None
    heatmap: Image.Image | None
    overlay: Image.Image | None
    cam: np.ndarray | None = None     # live results only: allows opacity control
    gradcam_message: str | None = None
    pdf_bytes: bytes | None = None


def from_analysis(r) -> ResultView:
    p = r.prediction
    return ResultView(
        r.exam_id, r.created_at, r.file_name, r.source, r.width, r.height, r.size_bytes,
        p.predicted_class, p.class_score, p.pneumonia_score, r.quality.to_dict(), r.processing_seconds,
        config.MODEL_VERSION, r.base_image, r.heatmap, r.overlay, r.gradcam.cam, r.gradcam.message, r.pdf_bytes,
    )


def render(view: ResultView, key: str) -> None:
    cls = view.predicted_class
    kind = "pn" if cls == "PNEUMONIA" else "nm"

    c1, c2, c3 = st.columns([1.25, 1, 1], gap="medium")
    with c1:
        ui.md(
            f'<div class="ps-result {kind}"><div class="k">Результат модели</div>'
            f'<div class="cls">{escape(class_ru(cls))}</div>'
            f'<div style="color:#64748B;font-size:.9rem;">Класс, предсказанный нейронной сетью</div>'
            f'<div style="margin-top:.9rem" class="k">Оценка уверенности модели</div>'
            f'<div style="font-size:1.5rem;font-weight:700;color:#173B63">{fmt_pct(view.class_score)}</div>'
            f'{ui.score_scale_html(view.pneumonia_score)}'
            f'<div style="font-size:.8rem;color:#64748B;margin-top:.4rem">Выход сигмоиды для класса «Пневмония»: '
            f'<b>{f"{view.pneumonia_score:.4f}".replace(".", ",")}</b></div></div>'
        )
    with c2:
        q = view.quality
        problems = [c for c in q.get("checks", []) if c["status"] != "ok"]
        body = f'<div style="margin-bottom:.5rem">{ui.quality_badge(q.get("level", ""))}</div>'
        body += ui.quality_checks_html(problems) if problems else \
            '<div class="ps-check"><div class="ps-dot ok"></div><div><span class="t">Все проверки пройдены</span>' \
            '<div class="m">Технических замечаний к изображению нет.</div></div></div>'
        ui.card("Качество изображения", body)
    with c3:
        ui.card("Сведения об исследовании", ui.kv_list([
            ("Номер", escape(view.exam_id)),
            ("Дата и время", fmt_datetime(view.created_at)),
            ("Время обработки", fmt_seconds(view.processing_seconds)),
            ("Файл", escape(view.file_name)),
            ("Источник", "пример из набора" if view.source == "sample" else "загрузка"),
            ("Размер", f"{view.width} × {view.height} пикс., {fmt_bytes(view.size_bytes)}"),
        ]))

    ui.note(model_card.SCORE_EXPLANATION)

    # --- Grad-CAM -------------------------------------------------------
    st.markdown("#### Объяснение модели: карта Grad-CAM")
    if view.overlay is None and view.cam is None:
        ui.note(view.gradcam_message or "Карта Grad-CAM для этого исследования недоступна.", warn=True)
    else:
        mode = st.segmented_control(
            "Режим просмотра", ["Наложение", "Исходный снимок", "Тепловая карта", "Сравнение"],
            default="Наложение", key=f"{key}_cam_mode", label_visibility="collapsed",
        ) or "Наложение"
        overlay = view.overlay
        if view.cam is not None and mode in ("Наложение", "Сравнение"):
            opacity = st.slider("Прозрачность тепловой карты", 0.1, 0.9, 0.45, 0.05, key=f"{key}_opacity")
            overlay = overlay_image(view.base_image, view.cam, opacity)
        left, right = st.columns([3, 2], gap="large")
        with left:
            if mode == "Сравнение":
                a, b = st.columns(2)
                a.image(view.base_image, caption="Исходный снимок", width="stretch")
                b.image(overlay, caption="Наложение Grad-CAM", width="stretch")
            else:
                img = {"Исходный снимок": view.base_image, "Тепловая карта": view.heatmap}.get(mode, overlay)
                st.image(img, caption=mode, width="stretch")
        with right:
            ui.md('<div class="ps-card"><h4>Как читать карту</h4>'
                  '<div class="ps-cbar"></div><div class="ps-scale-lbl" style="margin-top:.3rem">'
                  '<span>слабое влияние</span><span>сильное влияние</span></div>'
                  f'<p style="font-size:.9rem;margin:.8rem 0 .4rem 0">{escape(model_card.GRADCAM_NOTE)}</p>'
                  f'<p style="font-size:.84rem;color:#64748B;margin:0">Метод Grad-CAM, последний свёрточный слой '
                  f'<code>{config.GRADCAM_LAYER}</code> (34 × 34). Объясняется предсказанный класс '
                  f'«{escape(class_ru(cls))}». Низкое разрешение карты делает её ориентировочной.</p></div>')

    # --- Report ---------------------------------------------------------
    if view.pdf_bytes:
        st.download_button("Скачать отчёт (PDF)", data=view.pdf_bytes, file_name=f"{view.exam_id}.pdf",
                           mime="application/pdf", type="primary", icon=":material/download:", key=f"{key}_pdf")
    else:
        ui.note("PDF-отчёт для этого исследования недоступен.", warn=True)
