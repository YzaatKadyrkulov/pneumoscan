"""Page «Проверить модель»: upload → quality → inference → results → report."""
from __future__ import annotations

import logging
import re
from html import escape

import streamlit as st

from components import results, ui
from components.state import (IMAGE_KEY, RESULT_KEY, UPLOADER_GEN, cached_predictor, clear_current_image,
                              history_repo, set_current_image)
from core.image_quality import assess_quality
from utils.helpers import class_ru, fmt_bytes
from utils.validation import ImageValidationError, load_and_validate

log = logging.getLogger(__name__)
REF_RE = re.compile(r"^[A-Za-z0-9_\-]{1,24}$")


@st.cache_data(show_spinner=False, max_entries=16)
def _validate(data: bytes, name: str):
    """Cached validation + quality (keyed by file bytes). Returns (error, info, quality_dict)."""
    try:
        li = load_and_validate(data, name)
    except ImageValidationError as e:
        return str(e), None, None
    q = assess_quality(li.image)
    info = {"name": li.filename, "w": li.width, "h": li.height, "size": li.size_bytes, "format": li.format, "mode": li.mode}
    return None, info, q.to_dict()


def _upload_area() -> None:
    gen = st.session_state.get(UPLOADER_GEN, 0)
    # No `type=` filter on purpose: Streamlit's own rejection message is in English;
    # our validator rejects unsupported files with a Russian explanation instead.
    up = st.file_uploader("Рентгеновский снимок", key=f"uploader_{gen}", label_visibility="collapsed")
    if up is not None:
        set_current_image(up.getvalue(), up.name, "upload")
        st.rerun()
    ui.md('<div style="color:#64748B;font-size:.85rem;margin-top:.3rem">Можно также выбрать снимок в разделе '
          '«Примеры рентгеновских снимков». Перед загрузкой убедитесь, что имя файла и изображение не содержат '
          'персональных данных пациента.</div>')


def render() -> None:
    ui.page_header("Проверить модель",
                   "Загрузите рентгеновский снимок органов грудной клетки. Система проверит качество изображения, "
                   "выполнит анализ обученной нейронной сетью и построит карту Grad-CAM.",
                   eyebrow="Анализ снимка")

    cur = st.session_state.get(IMAGE_KEY)
    res = st.session_state.get(RESULT_KEY)
    ui.steps(4 if res else (2 if cur else 1))

    if cur is None:
        _upload_area()
        return

    err, info, qdict = _validate(cur["data"], cur["name"])
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        with st.container(border=True):
            src = "пример из демонстрационного набора" if cur["source"] == "sample" else "загруженный файл"
            st.markdown(f"**Снимок** · {src}")
            b1, b2 = st.columns(2)
            if b1.button("Заменить снимок", icon=":material/swap_horiz:", key="replace", width="stretch"):
                clear_current_image()
                st.rerun()
            if b2.button("Удалить", icon=":material/delete:", key="remove", width="stretch"):
                clear_current_image()
                st.rerun()
            if err:
                ui.note(f"Файл «{cur['name']}» не может быть проанализирован. {err}", warn=True)
                return
            st.image(cur["data"], width="stretch")
            meta = [("Имя файла", escape(info["name"])),
                    ("Размер изображения", f'{info["w"]} × {info["h"]} пикс.'),
                    ("Размер файла", fmt_bytes(info["size"])),
                    ("Формат / режим", f'{info["format"]} / {escape(info["mode"])}')]
            sm = cur.get("meta") or {}
            if cur["source"] == "sample" and sm:
                meta.append(("Метка в наборе данных", ui.class_badge(sm.get("label", ""))))
                meta.append(("Источник", escape(sm.get("source_dataset", ""))))
            ui.md(ui.kv_list(meta))

    with right:
        level = qdict["level"]
        body = f'<div style="margin-bottom:.4rem">{ui.quality_badge(level)}</div>' + ui.quality_checks_html(qdict["checks"])
        ui.card("Оценка качества изображения", body)
        if level == "poor":
            ui.note("Качество изображения низкое. Анализ возможен, но результат модели может быть ненадёжным. "
                    "Оценка качества не является диагнозом и не влияет на ответ модели.", warn=True)
        elif level == "acceptable":
            ui.note("Есть замечания к качеству изображения — учитывайте их при интерпретации результата.")

        with st.expander("Дополнительно: внутренний код исследования"):
            ref = st.text_input("Внутренний код (необязательно)", key="ref_code", max_chars=24,
                                help="Латинские буквы, цифры, «-» и «_». Не вводите ФИО, дату рождения "
                                     "или другие персональные данные.")
        ref = (ref or "").strip()
        ref_ok = not ref or bool(REF_RE.match(ref))
        if not ref_ok:
            st.error("Код может содержать только латинские буквы, цифры, «-» и «_» (до 24 символов).")

        run = st.button("Начать анализ", type="primary", icon=":material/play_arrow:", width="stretch",
                        disabled=not ref_ok, key="run_analysis")
        if run and _run(cur, ref or None, qdict):
            st.rerun()  # errors stay visible: rerun only on success

    res = st.session_state.get(RESULT_KEY)
    if res is not None:
        st.divider()
        ui.page_header("Результаты анализа", f"Исследование {res.exam_id}", eyebrow="Шаг 4")
        for e in res.storage_errors:
            st.warning(e)
        results.render(results.from_analysis(res), key="live")


def _run(cur: dict, ref: str | None, qdict: dict) -> bool:
    from core.image_quality import QualityReport
    from core.pipeline import run_analysis

    with st.status("Обработка снимка…", expanded=True) as status:
        try:
            status.write("Загрузка обученной модели…")
            cached_predictor()
            status.write("Предобработка изображения (150 × 150, как при обучении)…")
            loaded = load_and_validate(cur["data"], cur["name"])
            status.write("Анализ нейронной сетью и построение карты Grad-CAM…")
            res = run_analysis(loaded, source=cur["source"], reference_code=ref,
                               quality=QualityReport.from_dict(qdict), repo=history_repo())
            st.session_state[RESULT_KEY] = res
            status.update(label=f"Анализ завершён: {class_ru(res.prediction.predicted_class)}", state="complete",
                          expanded=False)
            return True
        except ImageValidationError as e:
            status.update(label="Изображение не прошло проверку", state="error")
            st.error(str(e))
        except Exception:
            log.exception("Analysis failed")
            status.update(label="Ошибка при анализе", state="error")
            st.error("Во время анализа произошла внутренняя ошибка. Попробуйте ещё раз или выберите другой снимок.")
    return False
