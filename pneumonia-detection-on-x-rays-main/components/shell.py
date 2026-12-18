"""Application shell: page config, design system, sidebar navigation."""
from __future__ import annotations

import logging
import os

import streamlit as st

import config
from components import about, analysis, history, home, model_info, samples
from components.state import register_pages
from components.ui import inject_css


def run(default_page: str = "home") -> None:
    # Logs contain only technical events and examination IDs — no file names,
    # image data or user-entered codes.
    logging.basicConfig(level=os.getenv("PNEUMO_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    st.set_page_config(
        page_title=config.APP_NAME,
        page_icon=str(config.BASE_DIR / "assets" / "logo_icon.svg"),
        layout="wide",
        initial_sidebar_state="auto",
    )
    inject_css()
    st.logo(str(config.BASE_DIR / "assets" / "logo.svg"),
            icon_image=str(config.BASE_DIR / "assets" / "logo_icon.svg"), size="large")

    spec = {
        "home": (home.render, "Главная", ":material/home:"),
        "analysis": (analysis.render, "Проверить модель", ":material/radiology:"),
        "samples": (samples.render, "Примеры рентгеновских снимков", ":material/photo_library:"),
        "history": (history.render, "История исследований", ":material/history:"),
        "model": (model_info.render, "О модели", ":material/neurology:"),
        "about": (about.render, "О проекте", ":material/info:"),
    }
    pages = {key: st.Page(fn, title=title, icon=icon, url_path=key, default=(key == default_page))
             for key, (fn, title, icon) in spec.items()}
    register_pages(pages)

    nav = st.navigation({
        "Рабочее пространство": [pages["home"], pages["analysis"], pages["samples"], pages["history"]],
        "Справочная информация": [pages["model"], pages["about"]],
    })
    with st.sidebar:
        st.markdown(
            f'<div class="ps-side-note"><b>Учебная исследовательская система</b><br>'
            f'Версия {config.APP_VERSION}. Не является медицинским изделием; результаты модели не являются диагнозом.</div>',
            unsafe_allow_html=True,
        )
    nav.run()
