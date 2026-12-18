"""Session-state helpers shared by pages (navigation, current image, caches)."""
from __future__ import annotations

import hashlib
import logging

import streamlit as st

log = logging.getLogger(__name__)

PAGES_KEY = "_ps_pages"
IMAGE_KEY = "current_image"       # {"data": bytes, "name": str, "source": "upload"|"sample", "meta": dict}
RESULT_KEY = "analysis_result"    # core.pipeline.AnalysisResult
UPLOADER_GEN = "uploader_gen"     # bumping this resets the file_uploader widget


def register_pages(pages: dict) -> None:
    st.session_state[PAGES_KEY] = pages


def go(name: str) -> None:
    """Switch to a page registered in app.py ("home", "analysis", ...)."""
    st.switch_page(st.session_state[PAGES_KEY][name])


def image_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def set_current_image(data: bytes, name: str, source: str, meta: dict | None = None) -> None:
    st.session_state[IMAGE_KEY] = {"data": data, "name": name, "source": source,
                                   "meta": meta or {}, "digest": image_digest(data)}
    st.session_state.pop(RESULT_KEY, None)


def clear_current_image() -> None:
    st.session_state.pop(IMAGE_KEY, None)
    st.session_state.pop(RESULT_KEY, None)
    st.session_state[UPLOADER_GEN] = st.session_state.get(UPLOADER_GEN, 0) + 1


@st.cache_resource(show_spinner=False)
def cached_predictor():
    """Load the trained model once per server process."""
    from core.predictor import get_predictor

    return get_predictor()


@st.cache_resource(show_spinner=False)
def _shared_history_repo():
    from database.db import ensure_storage
    from database.history import HistoryRepository

    ensure_storage()
    return HistoryRepository()


def history_repo():
    """Local installation: one private SQLite database in data/.
    Public demo mode: a separate in-memory history for every browser session."""
    import config

    if config.PUBLIC_MODE:
        from database.history import SessionHistoryRepository

        if "_ps_session_repo" not in st.session_state:
            st.session_state["_ps_session_repo"] = SessionHistoryRepository()
        return st.session_state["_ps_session_repo"]
    return _shared_history_repo()
