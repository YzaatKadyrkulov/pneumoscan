"""Page «О модели». Every fact comes from core.model_card (verified from x_ray.ipynb / the model file)."""
from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

import config
from components import ui
from core import model_card as mc


def _fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def render() -> None:
    ui.page_header("О модели",
                   "Архитектура, данные, методика обучения и ограничения обученной нейронной сети. "
                   "Все сведения взяты из ноутбука обучения x_ray.ipynb и файла модели проекта.",
                   eyebrow="Техническая документация")

    c = st.columns(4)
    with c[0]:
        ui.stat_card("Тип модели", "CNN", "свёрточная нейронная сеть", accent=True)
    with c[1]:
        ui.stat_card("Вход", "150 × 150", "3 канала (RGB)")
    with c[2]:
        ui.stat_card("Параметров", _fmt_int(mc.TOTAL_PARAMS), "все обучаемые")
    with c[3]:
        ui.stat_card("Выход", "1 нейрон", "сигмоида, класс «Пневмония»")

    ui.card("Авторы модели и проекта", ui.kv_list([
        ("Команда", escape(", ".join(mc.PROJECT_AUTHORS))),
    ]))

    tabs = st.tabs(["Архитектура", "Данные", "Предобработка", "Обучение", "Метрики", "Объяснимость", "Ограничения"])

    with tabs[0]:
        st.markdown("Последовательная (Sequential) модель TensorFlow/Keras, обученная с нуля (без переноса обучения).")
        df = pd.DataFrame(mc.ARCHITECTURE, columns=["Слой", "Размер выхода", "Параметры"])
        df["Параметры"] = df["Параметры"].map(_fmt_int)
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption(f"Файл модели: {config.MODEL_PATH.name}. Версия Keras при сохранении: 3.13.2. "
                   f"Всего параметров: {_fmt_int(mc.TOTAL_PARAMS)}.")

    with tabs[1]:
        d = mc.DATASET
        ui.card("Обучающий набор данных", ui.kv_list([
            ("Название", escape(d["name"])),
            ("Авторы набора данных", escape(d["authors"])),
            ("Публикация", escape(d["paper"])),
            ("Лицензия", d["license"]),
            ("Популяция", escape(d["population"])),
            ("Обучающая выборка", f'{_fmt_int(d["train_images"])} снимков (NORMAL 1 341, PNEUMONIA 3 875)'),
            ("Тестовая выборка", f'{d["test_images"]} снимков (NORMAL {d["test_normal"]}, PNEUMONIA {d["test_pneumonia"]})'),
            ("Копия, использованная при обучении", f'<a href="{d["kaggle"]}" target="_blank">Kaggle</a>, '
                                                    f'первоисточник — <a href="{d["mendeley"]}" target="_blank">Mendeley Data</a>'),
        ]))
        ui.note("Обучающая выборка несбалансирована: снимков с пневмонией примерно в 2,9 раза больше, чем нормальных. "
                "Папка val (16 снимков) при обучении не использовалась.")
        ui.note("Аудит разбиения (docs/split_leakage_audit.md): точных дубликатов между train и test не найдено; "
                "внутри выборок есть 30 групп одинаковых изображений под разными именами. В классе PNEUMONIA "
                "170 идентификаторов пациентов встречаются и в train, и в test, однако подтип пневмонии у них ни разу "
                "не совпадает, что указывает скорее на независимую нумерацию. Утечка на уровне пациентов не доказана, "
                "но и не может быть исключена.", warn=True)

    with tabs[2]:
        st.markdown(
            "1. Коррекция ориентации по EXIF (как в исходном приложении).\n"
            "2. Приведение к 3 каналам RGB: оттенки серого дублируются, альфа-канал отбрасывается. "
            "16-битные PNG линейно масштабируются в 8 бит.\n"
            "3. Изменение размера до 150 × 150 пикс. **билинейной интерполяцией без сглаживания и без сохранения "
            "пропорций** — так же, как `image_dataset_from_directory` при обучении. (Исходное приложение "
            "использовало LANCZOS, что не совпадало с обучением; это исправлено.)\n"
            "4. Значения пикселей 0–255 в формате float32. Нормализация `Rescaling(1/255)` выполняется "
            "внутри модели, поэтому повторно не применяется.\n"
            "5. Слои аугментации (поворот, масштаб, контраст) работают только при обучении и на результат "
            "анализа не влияют."
        )

    with tabs[3]:
        t = mc.TRAINING
        ui.card("Методика обучения", ui.kv_list([
            ("Оптимизатор", t["optimizer"]),
            ("Функция потерь", t["loss"]),
            ("Размер пакета", str(t["batch_size"])),
            ("Максимум эпох", str(t["max_epochs"])),
            ("Ранняя остановка", f'<code>{escape(t["early_stopping"])}</code>'),
            ("Фактически эпох", f'{t["epochs_run"]}; восстановлены веса эпохи {t["best_epoch"]} '
                                f'(val_loss = {str(t["best_val_loss"]).replace(".", ",")})'),
            ("Данные для валидации", "тестовая выборка (624 снимка)"),
        ]))
        st.markdown("**Классификация.** Выход сигмоиды — оценка класса «Пневмония». При значении больше 0,5 "
                    "предсказывается «Пневмония», иначе — «Норма». Оценка уверенности для «Нормы» равна 1 − выход.")

    with tabs[4]:
        m = mc.METRICS
        st.markdown(f"Отчёт `classification_report` из ноутбука обучения, тестовая выборка — "
                    f"{mc.DATASET['test_images']} снимков. **Доля верных ответов (accuracy): {str(m['accuracy']).replace('.', ',')}**.")
        rows = [{"Класс": "Норма (NORMAL)" if k == "NORMAL" else "Пневмония (PNEUMONIA)",
                 "Точность (precision)": v["precision"], "Полнота (recall)": v["recall"], "F1-мера": v["f1"],
                 "Снимков": v["support"]}
                for k, v in m["per_class"].items()]
        rows.append({"Класс": "Среднее (macro)", "Точность (precision)": 0.88, "Полнота (recall)": 0.85,
                     "F1-мера": m["macro_f1"], "Снимков": 624})
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(c, format="%.2f") for c in ("Точность (precision)", "Полнота (recall)", "F1-мера")})
        ui.note(mc.METRICS_CAVEAT, warn=True)
        st.caption("ROC-AUC, калибровка и внешняя валидация в проекте не вычислялись, поэтому здесь не приводятся.")

    with tabs[5]:
        st.markdown(
            "**Метод: Grad-CAM** (Selvaraju et al., 2017). Архитектура — обычная CNN, поэтому метод применим напрямую.\n\n"
            "- Слой: последний свёрточный `conv2d_2`, карта 34 × 34.\n"
            "- Целевая величина: логит последнего нейрона (до сигмоиды); для «Нормы» используется −логит, "
            "чтобы объяснять именно предсказанный класс и избежать затухания градиентов при насыщении сигмоиды.\n"
            "- Веса каналов — средний градиент по пространству; карта = ReLU(взвешенная сумма активаций), "
            "нормирована на максимум и растянута на всё изображение (вход модели — всё изображение целиком).\n"
            "- Если карта не содержит положительных значений, она не отображается, а искусственная карта не строится.\n\n"
            "Корректность реализации проверяется тестом: логит, вычисленный через вспомогательный граф, "
            "совпадает с выходом исходной модели."
        )
        ui.note(mc.GRADCAM_NOTE)

    with tabs[6]:
        for item in mc.LIMITATIONS:
            st.markdown(f"- {item}")

    st.write("")
    ui.disclaimer(mc.DISCLAIMER)
