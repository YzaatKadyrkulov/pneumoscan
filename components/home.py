"""Page «Главная»: overview, key numbers, recent analyses, model summary."""
from __future__ import annotations

from html import escape

import altair as alt
import pandas as pd
import streamlit as st

import config
from components import ui
from components.state import go, history_repo
from core import model_card
from utils.helpers import class_ru, fmt_datetime, fmt_pct, from_iso, quality_ru
from utils.samples import counts, load_samples


@st.cache_data(show_spinner=False)
def _sample_counts() -> dict:
    items = load_samples()
    return {"total": len(items), **counts(items)}


def render() -> None:
    ui.md(
        '<div class="ps-hero"><div class="ps-eyebrow">Учебная исследовательская система</div>'
        f'<h1>{escape(config.APP_NAME)}: анализ рентгеновских снимков грудной клетки</h1>'
        '<p>Система демонстрирует применение обученной свёрточной нейронной сети для классификации '
        'рентгенограмм на классы «Норма» и «Пневмония»: с проверкой качества изображения, объяснением '
        'решения модели (Grad-CAM), исследовательским PDF-отчётом и историей исследований.</p></div>'
    )
    b1, b2, _ = st.columns([1, 1.25, 3])
    if b1.button("Начать анализ", type="primary", icon=":material/play_arrow:", width="stretch", key="home_start"):
        go("analysis")
    if b2.button("Примеры снимков", icon=":material/photo_library:", width="stretch", key="home_samples"):
        go("samples")

    sc = _sample_counts()
    try:
        repo = history_repo()
        stats = repo.stats()
        recent = repo.recent(6)
    except Exception:
        stats, recent = {"total": 0, "by_class": {}, "by_quality": {}, "avg_processing": None}, []
        ui.note("История исследований временно недоступна.", warn=True)

    st.write("")
    c = st.columns(4)
    with c[0]:
        ui.stat_card("Примеры снимков", sc["total"], "в демонстрационном наборе", accent=True)
    with c[1]:
        ui.stat_card("Норма", sc.get("NORMAL", 0), "примеров класса «Норма»")
    with c[2]:
        ui.stat_card("Пневмония", sc.get("PNEUMONIA", 0), "примеров класса «Пневмония»")
    with c[3]:
        ui.stat_card("Выполнено исследований", stats["total"], "сохранено в истории")

    st.write("")
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        st.markdown("#### Последние исследования")
        if not recent:
            ui.card("", '<div style="color:#64748B">Исследований пока нет. Загрузите снимок на странице '
                        '«Проверить модель» или выберите пример из демонстрационного набора.</div>')
        else:
            rows = "".join(
                f'<tr><td><code>{escape(r.exam_id)}</code></td><td>{fmt_datetime(from_iso(r.created_at))}</td>'
                f'<td>{ui.class_badge(r.predicted_class)}</td><td>{fmt_pct(r.class_score)}</td>'
                f'<td>{ui.quality_badge(r.quality_level)}</td></tr>' for r in recent)
            ui.md('<div class="ps-card" style="overflow-x:auto"><table style="width:100%;font-size:.88rem;border-collapse:collapse">'
                  '<thead><tr style="color:#64748B;text-align:left"><th>Номер</th><th>Дата и время</th>'
                  '<th>Результат модели</th><th>Оценка</th><th>Качество</th></tr></thead>'
                  f'<tbody>{rows}</tbody></table></div>')
            if st.button("Вся история исследований", icon=":material/history:", key="home_hist"):
                go("history")

        if stats["total"]:
            st.markdown("#### Статистика результатов модели")
            df = pd.DataFrame([{"Результат": class_ru(k), "Количество": v} for k, v in stats["by_class"].items()])
            chart = (alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=26)
                     .encode(y=alt.Y("Результат:N", title=None, sort=["Норма", "Пневмония"]),
                             x=alt.X("Количество:Q", title="Число исследований", axis=alt.Axis(tickMinStep=1)),
                             color=alt.Color("Результат:N", legend=None,
                                             scale=alt.Scale(domain=["Норма", "Пневмония"], range=["#2E8B62", "#B5483A"])),
                             tooltip=["Результат", "Количество"])
                     .properties(height=110))
            st.altair_chart(chart, width="stretch")
            q = stats["by_quality"]
            st.caption("Качество изображений: " + ", ".join(f"{quality_ru(k).lower()} — {v}" for k, v in q.items()))

    with right:
        ui.card("Модель", ui.kv_list([
            ("Тип", "Свёрточная нейронная сеть (CNN)"),
            ("Задача", "Бинарная классификация: «Норма» / «Пневмония»"),
            ("Вход", "150 × 150 × 3"),
            ("Параметров", f"{model_card.TOTAL_PARAMS:,}".replace(",", " ")),
            ("Обучение", "Kermany et al., 2018 (детские снимки)"),
            ("Доля верных ответов (тест)", f'{model_card.METRICS["accuracy"]:.2f}'.replace(".", ",") + " *"),
        ]) + '<div style="font-size:.78rem;color:#64748B;margin-top:.6rem">* Метрика из ноутбука обучения; '
             'тестовая выборка использовалась и для ранней остановки, поэтому оценка, вероятно, завышена.</div>')
        if st.button("Подробнее о модели", icon=":material/neurology:", key="home_model", width="stretch"):
            go("model")

    st.write("")
    ui.disclaimer(model_card.DISCLAIMER)
