"""Page «История исследований»: search, filters, open, report download, delete."""
from __future__ import annotations

import io
import math
from datetime import date, datetime, timedelta
from html import escape

import streamlit as st
from PIL import Image

import config
from components import results, ui
from components.state import history_repo
from database.history import ExamRecord
from utils.helpers import fmt_datetime, fmt_pct, from_iso, plural_ru

PAGE_SIZE = 12
PERIODS = ["Всё время", "Сегодня", "Последние 7 дней", "Последние 30 дней", "Выбрать период"]
CLASS_OPTS = {"Все результаты": None, "Норма": "NORMAL", "Пневмония": "PNEUMONIA"}
QUALITY_OPTS = {"Любое качество": None, "Хорошее": "good", "Приемлемое": "acceptable", "Низкое": "poor"}


def _parse_date(text: str) -> date | None:
    text = (text or "").strip()
    if not text:
        return None
    for fmt in ("%d.%m.%Y", "%d.%m.%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(text)


def _period() -> tuple[date | None, date | None]:
    period = st.session_state.get("h_period", PERIODS[0])
    today = date.today()
    if period == "Сегодня":
        return today, today
    if period == "Последние 7 дней":
        return today - timedelta(days=6), today
    if period == "Последние 30 дней":
        return today - timedelta(days=29), today
    if period == "Выбрать период":
        c1, c2 = st.columns(2)
        t1 = c1.text_input("Дата с", placeholder="ДД.ММ.ГГГГ", key="h_from")
        t2 = c2.text_input("Дата по", placeholder="ДД.ММ.ГГГГ", key="h_to")
        try:
            d1, d2 = _parse_date(t1), _parse_date(t2)
        except ValueError as e:
            st.error(f"Неверный формат даты «{e}». Используйте формат ДД.ММ.ГГГГ.")
            return None, None
        if d1 and d2 and d1 > d2:
            st.error("Начальная дата позже конечной.")
        return d1, d2
    return None, None


def _report_bytes(rec: ExamRecord) -> bytes | None:
    return history_repo().read_file(rec.report_path)


def _load_preview(rec: ExamRecord, name: str) -> Image.Image | None:
    data = history_repo().read_file(f"{rec.preview_dir}/{name}") if rec.preview_dir else None
    if data:
        with Image.open(io.BytesIO(data)) as im:
            return im.convert("RGB")
    return None


@st.dialog("Удаление исследования")
def _confirm_delete(exam_id: str) -> None:
    st.markdown(f"Удалить исследование **{exam_id}**? Будут удалены запись в истории, PDF-отчёт и "
                "сохранённые изображения. Действие нельзя отменить.")
    c1, c2 = st.columns(2)
    if c1.button("Удалить", type="primary", width="stretch", key="dlg_del_yes", icon=":material/delete:"):
        ok = history_repo().delete(exam_id)
        if st.session_state.get("h_open") == exam_id:
            st.session_state.pop("h_open", None)
        st.session_state["h_flash"] = f"Исследование {exam_id} удалено." if ok else "Запись уже была удалена."
        st.rerun()
    if c2.button("Отмена", width="stretch", key="dlg_del_no"):
        st.rerun()


def _detail(rec: ExamRecord) -> None:
    with st.container(border=True):
        h1, h2 = st.columns([5, 1], vertical_alignment="center")
        h1.markdown(f"#### Исследование {rec.exam_id}")
        if h2.button("Закрыть", icon=":material/close:", key="h_close", width="stretch"):
            st.session_state.pop("h_open", None)
            st.rerun()
        view = results.ResultView(
            rec.exam_id, from_iso(rec.created_at), rec.file_name, rec.source, rec.image_width, rec.image_height,
            rec.image_size_bytes, rec.predicted_class, rec.class_score, rec.pneumonia_score, rec.quality,
            rec.processing_seconds, rec.model_version, _load_preview(rec, "original.png"),
            _load_preview(rec, "heatmap.png"), _load_preview(rec, "overlay.png"),
            gradcam_message=None if rec.gradcam_available else "Для этого исследования карта Grad-CAM не строилась "
                                                               "(модель не выделила значимых областей).",
            pdf_bytes=_report_bytes(rec),
        )
        if view.base_image is None:
            ui.note("Изображения этого исследования не сохранялись (режим хранения без превью). "
                    "Доступны числовые результаты и PDF-отчёт.")
            view.overlay = view.heatmap = None
        results.render(view, key=f"h_{rec.exam_id}")
        st.caption(f"Версия модели: {rec.model_version}")


def render() -> None:
    ui.page_header("История исследований",
                   ("В публичной демо-версии история хранится только в памяти и только в этой вкладке браузера: "
                    "на сервер ничего не записывается, другие посетители ваши снимки не видят. После закрытия "
                    "вкладки история удаляется. " if config.PUBLIC_MODE else
                    "Все выполненные анализы хранятся локально в защищённом каталоге приложения. ")
                   + "Найдите исследование по номеру или имени файла, откройте результат, скачайте отчёт или удалите запись.",
                   eyebrow="Архив")
    flash = st.session_state.pop("h_flash", None)
    if flash:
        st.success(flash)

    try:
        repo = history_repo()
    except Exception:
        st.error("База данных истории недоступна. Проверьте права на запись в каталог data/.")
        return

    f1, f2, f3, f4 = st.columns([2, 1.3, 1.2, 1.2])
    text = f1.text_input("Поиск", placeholder="Номер исследования, имя файла или код", key="h_q")
    f2.selectbox("Период", PERIODS, key="h_period")
    cls = CLASS_OPTS[f3.selectbox("Результат модели", list(CLASS_OPTS), key="h_cls")]
    ql = QUALITY_OPTS[f4.selectbox("Качество изображения", list(QUALITY_OPTS), key="h_ql")]
    d1, d2 = _period()

    filters = dict(text=text, date_from=d1, date_to=d2, predicted_class=cls, quality_level=ql)
    total = repo.count(**filters)
    sig = tuple(filters.items())
    if st.session_state.get("h_sig") != sig:
        st.session_state["h_sig"], st.session_state["h_page"] = sig, 1
    pages = max(1, math.ceil(total / PAGE_SIZE))
    page = min(st.session_state.get("h_page", 1), pages)
    rows = repo.search(**filters, limit=PAGE_SIZE, offset=(page - 1) * PAGE_SIZE)

    open_id = st.session_state.get("h_open")
    if open_id:
        rec = repo.get(open_id)
        if rec:
            _detail(rec)
        else:
            st.session_state.pop("h_open", None)

    st.caption(f"Найдено: {total} {plural_ru(total, 'исследование', 'исследования', 'исследований')}")
    if not rows:
        ui.card("", '<div style="color:#64748B">Исследования не найдены. Измените условия поиска или выполните '
                    'новый анализ на странице «Проверить модель».</div>')
        return

    widths = [1.7, 1.45, 2.0, 1.15, 0.9, 1.1, 1.5]
    head = st.columns(widths, vertical_alignment="center")
    for col, title in zip(head, ["Номер исследования", "Дата и время", "Название файла", "Результат модели",
                                 "Оценка модели", "Качество изображения", "Действия"]):
        col.markdown(f'<span style="font-size:.78rem;color:#64748B;font-weight:600;text-transform:uppercase">{title}</span>',
                     unsafe_allow_html=True)

    for rec in rows:
        with st.container(border=True):
            c = st.columns(widths, vertical_alignment="center")
            c[0].markdown(f"`{rec.exam_id}`")
            c[1].markdown(fmt_datetime(from_iso(rec.created_at)))
            c[2].markdown(f'<span title="{escape(rec.file_name)}" style="word-break:break-all">{escape(rec.file_name)}</span>',
                          unsafe_allow_html=True)
            c[3].markdown(ui.class_badge(rec.predicted_class), unsafe_allow_html=True)
            c[4].markdown(fmt_pct(rec.class_score))
            c[5].markdown(ui.quality_badge(rec.quality_level), unsafe_allow_html=True)
            with c[6]:
                a1, a2, a3 = st.columns(3, gap="small")
                if a1.button("", icon=":material/visibility:", key=f"open_{rec.exam_id}", help="Открыть результат"):
                    st.session_state["h_open"] = rec.exam_id
                    st.rerun()
                pdf = _report_bytes(rec)
                a2.download_button("", data=pdf or b"", file_name=f"{rec.exam_id}.pdf", mime="application/pdf",
                                   icon=":material/download:", key=f"dl_{rec.exam_id}", disabled=pdf is None,
                                   help="Скачать отчёт" if pdf else "Отчёт недоступен")
                if a3.button("", icon=":material/delete:", key=f"del_{rec.exam_id}", help="Удалить"):
                    _confirm_delete(rec.exam_id)

    if pages > 1:
        p1, p2, p3 = st.columns([1, 2, 1], vertical_alignment="center")
        if p1.button("← Назад", disabled=page <= 1, key="h_prev", width="stretch"):
            st.session_state["h_page"] = page - 1
            st.rerun()
        p2.markdown(f'<div style="text-align:center;color:#64748B">Страница {page} из {pages}</div>', unsafe_allow_html=True)
        if p3.button("Вперёд →", disabled=page >= pages, key="h_next", width="stretch"):
            st.session_state["h_page"] = page + 1
            st.rerun()
