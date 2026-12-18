"""PDF research report (Russian, A4) built with ReportLab.

The report contains only data produced by the application: image metadata,
technical quality checks, the model output and the Grad-CAM visualisation.
It contains no patient name, no clinical findings, no physician signature
and no diagnosis.
"""
from __future__ import annotations

import io
from functools import lru_cache

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image as RLImage, KeepTogether, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

import config
from core import model_card
from core.explainability import colorbar_image
from utils.helpers import class_ru, fmt_bytes, fmt_datetime, fmt_pct, fmt_seconds, quality_ru

PRIMARY = colors.HexColor("#173B63")
SECONDARY = colors.HexColor("#3478B8")
TEXT = colors.HexColor("#1E293B")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#DCE3EC")
SOFT = colors.HexColor("#F5F7FA")
STATUS_COLORS = {"ok": colors.HexColor("#1F7A4D"), "warn": colors.HexColor("#B7791F"), "fail": colors.HexColor("#B42318")}
STATUS_RU = {"ok": "норма", "warn": "внимание", "fail": "проблема"}


@lru_cache(maxsize=1)
def _register_fonts() -> tuple[str, str]:
    pdfmetrics.registerFont(TTFont("DejaVu", str(config.FONTS_DIR / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(config.FONTS_DIR / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")
    return "DejaVu", "DejaVu-Bold"


def _styles():
    reg, bold = _register_fonts()
    base = ParagraphStyle("base", fontName=reg, fontSize=9.5, leading=13.5, textColor=TEXT, alignment=TA_LEFT)
    return {
        "base": base,
        "small": ParagraphStyle("small", parent=base, fontSize=8, leading=11, textColor=MUTED),
        "h2": ParagraphStyle("h2", parent=base, fontName=bold, fontSize=11.5, leading=15, textColor=PRIMARY,
                             spaceBefore=10, spaceAfter=5),
        "label": ParagraphStyle("label", parent=base, fontSize=8.5, textColor=MUTED),
        "value": ParagraphStyle("value", parent=base, fontName=bold),
        "big": ParagraphStyle("big", parent=base, fontName=bold, fontSize=17, leading=21, textColor=PRIMARY),
        "bullet": ParagraphStyle("bullet", parent=base, fontSize=8.5, leading=12, leftIndent=10, bulletIndent=0),
    }


def _kv_table(rows, st, col=(55 * mm, 115 * mm)):
    data = [[Paragraph(k, st["label"]), Paragraph(v, st["value"])] for k, v in rows]
    t = Table(data, colWidths=col)
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def _pil_to_rl(img, width_mm: float):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    w, h = img.size
    width = width_mm * mm
    return RLImage(buf, width=width, height=width * h / w)


def _escape(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


HEADER_H = 30 * mm          # height of the coloured header band
PAGE_MARGIN = 18 * mm
FRAME_PAD = 6                 # ReportLab frame padding (pt): header text aligns with the body text
HEADER_SUBTITLE = "Исследовательский отчёт анализа рентгеновского снимка"
HEADER_DISCLAIMER = "Учебная исследовательская система — не медицинское изделие"
HEADER_ACCENT = colors.HexColor("#C9D8EA")   # light tint of the brand blue for secondary header text


def _fit(text: str, font: str, size: float, max_width: float, min_size: float = 6.5) -> float:
    """Largest font size ≤ size at which text fits into max_width."""
    while size > min_size and pdfmetrics.stringWidth(text, font, size) > max_width:
        size -= 0.25
    return size


def header_layout(exam_id: str, page_w: float = A4[0], page_h: float = A4[1]) -> list[dict]:
    """Positions of the header texts (x is the left edge, y the baseline, in points).

    Three rows inside the band, separated by a thin divider:
      row 1 — application title (left) and report ID (right, same baseline);
      row 2 — subtitle (left, full width minus nothing on the right);
      row 3 — disclaimer (left, below the divider).
    Each text is shrunk if necessary so it never overlaps a neighbour.
    """
    reg, bold = _register_fonts()
    left, right = PAGE_MARGIN + FRAME_PAD, page_w - PAGE_MARGIN - FRAME_PAD
    top = page_h
    gap = 8 * mm
    id_text = f"№ {exam_id}"
    id_size = _fit(id_text, bold, 10.5, 70 * mm)
    id_w = pdfmetrics.stringWidth(id_text, bold, id_size)
    title_size = _fit(config.APP_NAME, bold, 15, right - left - id_w - gap)
    full = right - left
    sub_size = _fit(HEADER_SUBTITLE, reg, 9, full)
    disc_size = _fit(HEADER_DISCLAIMER, reg, 7.5, full)
    items = [
        {"key": "title", "text": config.APP_NAME, "font": bold, "size": title_size,
         "x": left, "y": top - 11.5 * mm, "color": colors.white},
        {"key": "report_id", "text": id_text, "font": bold, "size": id_size,
         "x": right - id_w, "y": top - 11.5 * mm, "color": colors.white},
        {"key": "subtitle", "text": HEADER_SUBTITLE, "font": reg, "size": sub_size,
         "x": left, "y": top - 17.5 * mm, "color": colors.white},
        {"key": "disclaimer", "text": HEADER_DISCLAIMER, "font": reg, "size": disc_size,
         "x": left, "y": top - 25.5 * mm, "color": HEADER_ACCENT},
    ]
    for it in items:
        it["width"] = pdfmetrics.stringWidth(it["text"], it["font"], it["size"])
        # glyph box: descender ≈ 0.24·size below the baseline, cap/ascender ≈ 0.76·size above
        it["bbox"] = (it["x"], it["y"] - 0.24 * it["size"], it["x"] + it["width"], it["y"] + 0.76 * it["size"])
    return items


def _page_decor(canvas, doc):
    reg, _ = _register_fonts()
    w, h = A4
    canvas.saveState()
    canvas.setFillColor(PRIMARY)
    canvas.rect(0, h - HEADER_H, w, HEADER_H, stroke=0, fill=1)
    # thin divider between the title block and the disclaimer
    canvas.setStrokeColor(SECONDARY)
    canvas.setLineWidth(0.6)
    canvas.line(PAGE_MARGIN + FRAME_PAD, h - 21 * mm, w - PAGE_MARGIN - FRAME_PAD, h - 21 * mm)
    for it in header_layout(doc.exam_id, w, h):
        canvas.setFillColor(it["color"])
        canvas.setFont(it["font"], it["size"])
        canvas.drawString(it["x"], it["y"], it["text"])
    # footer
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(PAGE_MARGIN, 14 * mm, w - PAGE_MARGIN, 14 * mm)
    canvas.setFillColor(MUTED)
    canvas.setFont(reg, 7.5)
    canvas.drawString(PAGE_MARGIN, 9.5 * mm, "Документ сформирован автоматически и не является медицинским заключением.")
    canvas.drawRightString(w - PAGE_MARGIN, 9.5 * mm, f"Страница {doc.page}")
    canvas.restoreState()


def generate_pdf(result) -> bytes:
    """Render an AnalysisResult (core.pipeline) into PDF bytes."""
    st = _styles()
    p = result.prediction
    q = result.quality
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=HEADER_H + 9 * mm, bottomMargin=20 * mm,
                            title=f"Отчёт {result.exam_id}", author=config.APP_NAME,
                            subject="Исследовательский отчёт модели ИИ")
    doc.exam_id = result.exam_id
    story = []

    # 1–3. Identification
    story.append(Paragraph("Сведения об исследовании", st["h2"]))
    rows = [
        ("Приложение", f"{_escape(config.APP_FULL_NAME)}, версия {config.APP_VERSION}"),
        ("Номер исследования", result.exam_id),
        ("Дата и время анализа", fmt_datetime(result.created_at)),
        ("Версия модели", _escape(config.MODEL_VERSION)),
    ]
    if result.reference_code:
        rows.append(("Внутренний код (указан пользователем)", _escape(result.reference_code)))
    story.append(_kv_table(rows, st))

    # 4. Image info
    story.append(Paragraph("Сведения об изображении", st["h2"]))
    src = "Пример из демонстрационного набора" if result.source == "sample" else "Загружено пользователем"
    story.append(_kv_table([
        ("Имя файла", _escape(result.file_name)),
        ("Источник", src),
        ("Размер изображения", f"{result.width} × {result.height} пикс."),
        ("Размер файла", fmt_bytes(result.size_bytes)),
        ("Формат / цветовой режим", f"{result.image_format} / {result.image_mode}"),
    ], st))

    # 5. Quality
    story.append(Paragraph(f"Качество изображения: {quality_ru(q.level)}", st["h2"]))
    qrows = [[Paragraph("<b>Проверка</b>", st["small"]), Paragraph("<b>Значение</b>", st["small"]),
              Paragraph("<b>Статус</b>", st["small"]), Paragraph("<b>Пояснение</b>", st["small"])]]
    for c in q.checks:
        qrows.append([Paragraph(c.title, st["small"]), Paragraph(_escape(c.value), st["small"]),
                      Paragraph(f'<font color="{STATUS_COLORS[c.status].hexval()}">{STATUS_RU[c.status]}</font>', st["small"]),
                      Paragraph(_escape(c.message), st["small"])])
    qt = Table(qrows, colWidths=(32 * mm, 30 * mm, 20 * mm, 92 * mm), repeatRows=1)
    qt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT), ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(qt)
    story.append(Paragraph("Проверка качества — технические эвристики по статистике пикселей; "
                           "она не оценивает наличие патологии и не влияет на ответ модели.", st["small"]))

    # 6–7. Model output
    block = [Paragraph("Результат модели", st["h2"])]
    res_tbl = Table([[
        [Paragraph("Предсказанный класс", st["label"]), Paragraph(class_ru(p.predicted_class), st["big"])],
        [Paragraph("Оценка уверенности модели (для предсказанного класса)", st["label"]),
         Paragraph(fmt_pct(p.class_score), st["big"])],
    ]], colWidths=(85 * mm, 89 * mm))
    res_tbl.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, BORDER), ("INNERGRID", (0, 0), (-1, -1), 0.6, BORDER),
                                 ("BACKGROUND", (0, 0), (-1, -1), SOFT), ("TOPPADDING", (0, 0), (-1, -1), 8),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 8), ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    block.append(res_tbl)
    block.append(Spacer(1, 4))
    block.append(_kv_table([
        ("Выход сигмоиды (класс «Пневмония»)", f"{p.pneumonia_score:.4f}".replace(".", ",")),
        ("Порог классификации", f"{config.DECISION_THRESHOLD:.1f}".replace(".", ",") + " (значение выше порога → «Пневмония»)"),
        ("Время обработки", fmt_seconds(result.processing_seconds)),
    ], st))
    block.append(Spacer(1, 3))
    block.append(Paragraph(model_card.SCORE_EXPLANATION, st["small"]))
    story.append(KeepTogether(block))

    # 8. Grad-CAM
    cam_block = [Paragraph("Визуализация объяснимого ИИ (Grad-CAM)", st["h2"])]
    if result.overlay is not None:
        imgs = Table([[_pil_to_rl(result.base_image, 82), _pil_to_rl(result.overlay, 82)],
                      [Paragraph("Исходный снимок", st["small"]),
                       Paragraph("Наложение карты Grad-CAM", st["small"])]], colWidths=(87 * mm, 87 * mm))
        imgs.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        cam_block += [imgs, Spacer(1, 4), _pil_to_rl(colorbar_image(600, 16), 100),
                      Paragraph("Шкала: синий — слабое влияние, красный — сильное влияние на предсказание.", st["small"]),
                      Spacer(1, 3),
                      Paragraph(f"Метод: Grad-CAM, слой {result.gradcam.layer}; объясняется класс "
                                f"«{class_ru(result.gradcam.target_class)}». {model_card.GRADCAM_NOTE}", st["small"])]
    else:
        cam_block.append(Paragraph(_escape(result.gradcam.message or "Карта Grad-CAM недоступна."), st["base"]))
    story.append(KeepTogether(cam_block))

    # 9. Limitations
    story.append(Paragraph("Технические ограничения", st["h2"]))
    for item in model_card.LIMITATIONS:
        story.append(Paragraph(item, st["bullet"], bulletText="•"))
    story.append(Spacer(1, 3))
    story.append(Paragraph(f"Метрики из ноутбука обучения: accuracy {model_card.METRICS['accuracy']:.2f} "
                           f"на тестовой выборке из {model_card.DATASET['test_images']} снимков. "
                           + model_card.METRICS_CAVEAT, st["small"]))

    # 10. Disclaimer
    disc = Table([[Paragraph(model_card.DISCLAIMER, st["base"])]], colWidths=(174 * mm,))
    disc.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, SECONDARY), ("BACKGROUND", (0, 0), (-1, -1), SOFT),
                              ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                              ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8)]))
    story.append(Paragraph("Медицинский дисклеймер", st["h2"]))
    story.append(disc)

    doc.build(story, onFirstPage=_page_decor, onLaterPages=_page_decor)
    return buf.getvalue()
