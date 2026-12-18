"""Page «Примеры рентгеновских снимков»: gallery of the demonstration set."""
from __future__ import annotations

import math
from html import escape

import streamlit as st

from components import ui
from components.state import go, set_current_image
from utils.helpers import fmt_bytes, plural_ru
from utils.samples import SampleItem, counts, load_samples, safe_sample_path, thumbnail_bytes

PAGE_SIZE = 12
COLS = 4
CATS = {"Все снимки": None, "Норма": "NORMAL", "Пневмония": "PNEUMONIA"}


@st.cache_data(show_spinner=False)
def _items() -> list[SampleItem]:
    return load_samples()


@st.cache_data(show_spinner=False, max_entries=2000)
def _thumb(rel: str, mtime: float) -> bytes | None:
    p = safe_sample_path(rel)
    return thumbnail_bytes(p) if p else None


def _use_sample(item: SampleItem) -> None:
    p = safe_sample_path(item.filename)
    if p is None:
        st.error("Файл снимка не найден.")
        return
    set_current_image(p.read_bytes(), item.name, "sample", item.as_meta())
    go("analysis")


@st.dialog("Просмотр снимка", width="large")
def _preview(item: SampleItem) -> None:
    p = safe_sample_path(item.filename)
    if p is None:
        st.error("Файл снимка не найден.")
        return
    a, b = st.columns([1.5, 1], gap="medium")
    a.image(str(p), width="stretch")
    with b:
        ui.md(ui.kv_list([
            ("Файл", escape(item.name)),
            ("Метка в наборе", ui.class_badge(item.label)),
            ("Размер", f"{item.width} × {item.height} пикс."),
            ("Объём", fmt_bytes(item.size_bytes)),
            ("Источник", escape(item.source_dataset)),
            ("Происхождение", escape(item.origin)),
            ("Идентификатор в наборе", escape(item.original_id)),
            ("Часть исходного набора", escape(item.original_split)),
            ("Использовался при обучении модели", "да" if item.in_training == "yes" else "нет"),
            ("Лицензия", escape(item.license)),
        ]))
        if item.in_training == "yes":
            ui.note("Этот снимок входил в обучающую выборку модели — результат на нём не характеризует "
                    "качество модели на новых данных.", warn=True)
        ui.note("Метка взята из исходного набора данных и не является независимо подтверждённым диагнозом.")
        if st.button("Использовать этот снимок для демонстрации", type="primary", width="stretch",
                     icon=":material/radiology:", key="dlg_use"):
            _use_sample(item)


def render() -> None:
    ui.page_header("Примеры рентгеновских снимков",
                   "Демонстрационный набор обезличенных снимков из открытого набора данных. Выберите снимок, "
                   "чтобы просмотреть его и отправить на анализ.", eyebrow="Демонстрационный набор")
    items = _items()
    if not items:
        ui.note("Демонстрационный набор не найден: отсутствует файл samples/dataset_metadata.csv. "
                "Сформируйте набор скриптом scripts/build_sample_dataset.py (см. README).", warn=True)
        return

    c = counts(items)
    s1, s2, s3 = st.columns(3)
    with s1:
        held = sum(1 for it in items if it.in_training != "yes")
        ui.stat_card("Всего снимков", len(items), f"не использовались при обучении: {held}", accent=True)
    with s2:
        ui.stat_card("Норма", c.get("NORMAL", 0), "метка исходного набора: NORMAL")
    with s3:
        ui.stat_card("Пневмония", c.get("PNEUMONIA", 0), "метка исходного набора: PNEUMONIA")
    ui.note("Снимки взяты из двух открытых наборов: NIH ChestX-ray14 (Wang et al., 2017) и Chest X-Ray Images "
            "(Kermany et al., 2018). "
            "Метки классов взяты из исходных наборов (в NIH — автоматически извлечены из текстов заключений) и не "
            "являются независимо подтверждёнными медицинскими диагнозами. Снимки предназначены только для "
            "демонстрации и тестирования.")

    f1, f2, f3 = st.columns([1.6, 1.6, 1], vertical_alignment="bottom")
    cat = f1.segmented_control("Категория", list(CATS), default="Все снимки", key="g_cat") or "Все снимки"
    query = f2.text_input("Поиск по имени файла", placeholder="например, normal_015", key="g_q").strip().lower()
    only_held = f3.toggle("Только не из обучения", key="g_held",
                          help="Показывать только снимки, не использовавшиеся при обучении модели.")

    flt = [it for it in items
           if (CATS[cat] is None or it.label == CATS[cat])
           and (not query or query in it.name.lower())
           and (not only_held or it.in_training != "yes")]

    # Reset pagination whenever the filter changes.
    sig = (cat, query, only_held)
    if st.session_state.get("g_sig") != sig:
        st.session_state["g_sig"] = sig
        st.session_state["g_page"] = 1
    pages = max(1, math.ceil(len(flt) / PAGE_SIZE))
    page = min(st.session_state.get("g_page", 1), pages)

    st.caption(f"Найдено: {len(flt)} {plural_ru(len(flt), 'снимок', 'снимка', 'снимков')} · страница {page} из {pages}")
    if not flt:
        ui.note("По заданным условиям снимки не найдены. Измените фильтр или строку поиска.")
        return

    chunk = flt[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]
    for row_start in range(0, len(chunk), COLS):
        cols = st.columns(COLS, gap="small")
        for col, it in zip(cols, chunk[row_start: row_start + COLS]):
            with col, st.container(border=True):
                p = safe_sample_path(it.filename)
                thumb = _thumb(it.filename, p.stat().st_mtime) if p else None
                if thumb:
                    st.image(thumb, width="stretch")
                else:
                    ui.note("Файл отсутствует", warn=True)
                ui.md(f'<div class="ps-gname" title="{escape(it.name)}">{escape(it.name)}</div>'
                      f'<div class="ps-gmeta">{ui.class_badge(it.label)} &nbsp;{it.width} × {it.height} пикс.</div>')
                b1, b2 = st.columns(2, gap="small")
                if b1.button("Просмотр", key=f"pv_{it.filename}", width="stretch"):
                    _preview(it)
                if b2.button("Анализ", key=f"use_{it.filename}", width="stretch", type="primary",
                             help="Использовать этот снимок для демонстрации"):
                    _use_sample(it)

    # Pagination
    p1, p2, p3 = st.columns([1, 2, 1], vertical_alignment="center")
    if p1.button("← Назад", disabled=page <= 1, key="g_prev", width="stretch"):
        st.session_state["g_page"] = page - 1
        st.rerun()
    with p2:
        sel = st.selectbox("Страница", list(range(1, pages + 1)), index=page - 1, key=f"g_sel_{page}_{pages}",
                           label_visibility="collapsed", format_func=lambda n: f"Страница {n} из {pages}")
        if sel != page:
            st.session_state["g_page"] = sel
            st.rerun()
    if p3.button("Вперёд →", disabled=page >= pages, key="g_next", width="stretch"):
        st.session_state["g_page"] = page + 1
        st.rerun()
