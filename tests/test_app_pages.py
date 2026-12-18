"""UI tests with Streamlit's AppTest: every page renders, the workflow runs end to end."""
import html
import re

import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["home", "analysis", "samples", "history", "model", "about"]
APP = "harness_app.py"
import os
# Latin words allowed in visible text: technical names, model/dataset identifiers, proper names.
ALLOWED_LATIN = {
    "CNN", "RGB", "JPG", "JPEG", "PNG", "PDF", "Grad", "CAM", "Grad-CAM", "NORMAL", "PNEUMONIA", "Keras", "TensorFlow",
    "Streamlit", "Python", "Pillow", "NumPy", "Altair", "ReportLab", "SQLite", "pytest", "Kermany", "Kaggle",
    "Mendeley", "Data", "Chest", "X-Ray", "Images", "Pneumonia", "CC", "BY", "Guangzhou", "Women", "and",
    "Children", "Medical", "Center", "Children's", "Sequential", "Rescaling", "Conv2D", "MaxPooling2D", "Flatten",
    "Dense", "Dropout", "ReLU", "RandomRotation", "RandomZoom", "RandomContrast", "Adam", "binary", "cross-entropy",
    "sigmoid", "EarlyStopping", "monitor", "val_loss", "patience", "restore_best_weights", "True", "val", "train",
    "test", "precision", "recall", "accuracy", "macro", "F1", "ROC-AUC", "float32", "LANCZOS", "EXIF",
    "image_dataset_from_directory", "classification_report", "x_ray.ipynb", "conv2d_2", "pneumonia_cnn_model.keras",
    "Selvaraju", "et", "al", "core", "database", "reports", "components", "data", "Cell", "doi", "Zhang", "Goldbaum",
    "D.S", "Identifying", "Diagnoses", "Treatable", "Diseases", "by", "Image-Based", "Deep", "Learning", "dataset",
    "split_leakage_audit.md", "docs", "samples", "dataset_metadata.csv", "scripts", "build_sample_dataset.py",
    "README", "PNEUMO_STORE_PREVIEWS", "COVID-19", "EarlyStopping(monitor", "Optical", "Coherence",
    "Tomography", "OCT", "validation_data", "md", "Labeled", "Classification", "v2", "Images", "Rescaling(1/255", "restore_best_weights=True", "PNG", "PS", "KB", "max", "N", "I", "Rescaling(1/255)", "L", "EX", "TEST",
    # second sample source and the project authors' names (written in Latin as provided)
    "NIH", "ChestX-ray14", "Wang", "Clinical", "Yzaat", "Dair", "Kalys", "Ilimbek", "Milana", "Janara",
}


def _app(page="home"):
    os.environ["PS_TEST_PAGE"] = page
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def _visible_text(at) -> str:
    parts = []
    for el in list(at.markdown) + list(at.caption) + list(at.title) + list(at.header) + list(at.subheader):
        parts.append(el.value)
    for el in list(at.button) + list(at.selectbox) + list(at.text_input) + list(at.toggle) + list(at.tabs):
        parts.append(getattr(el, "label", "") or "")
    for el in list(at.info) + list(at.warning) + list(at.error) + list(at.success):
        parts.append(el.value)
    text = " ".join(parts)
    text = re.sub(r"<[^>]+>", " ", text)          # strip HTML tags
    text = re.sub(r"`[^`]*`", " ", text)           # inline code
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r":material/[a-z_]+:", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\b(normal|pneumonia)_\d{3}\.jpg\b", " ", text)  # sample file names (technical identifiers)
    return text


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(page):
    at = _app(page)
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("page", PAGES)
def test_visible_text_is_russian(page):
    at = _app(page)
    text = re.sub(r"\b10\.\d{4,}/\S+", " ", _visible_text(at))  # DOIs
    words = {w.strip(".,;:()'-") for t in re.findall(r"[A-Za-z][A-Za-z0-9_.'()/\-]*", text) for w in re.split(r"/", t)}
    unexpected = sorted(w for w in words if len(w) > 1 and w not in ALLOWED_LATIN)
    assert not unexpected, unexpected


def test_sample_to_analysis_workflow():
    at = _app("samples")
    assert not at.exception
    use = [b for b in at.button if b.label == "Анализ"]
    assert len(use) == 12  # one page of the gallery
    use[0].click().run()
    assert at.session_state["current_image"]["source"] == "sample"
    # The app switched to the analysis page: run the model.
    run = next(b for b in at.button if b.label == "Начать анализ")
    run.click().run()
    assert not at.exception, [e.message for e in at.exception]
    res = at.session_state["analysis_result"]
    assert res.prediction.predicted_class in ("NORMAL", "PNEUMONIA") and res.pdf_bytes
    texts = " ".join(m.value for m in at.markdown)
    assert "Результат модели" in texts and "Оценка уверенности модели" in texts

    # The examination appears in the history page.
    at = _app("history")
    assert not at.exception
    assert any(res.exam_id in m.value for m in at.markdown)


def test_gallery_filter_and_search():
    at = _app("samples")
    at.text_input(key="g_q").input("pneumonia_01").run()
    assert "Найдено: 10 снимков" in " ".join(c.value for c in at.caption)
    at.text_input(key="g_q").input("несуществующий").run()
    assert any("не найдены" in m.value for m in at.markdown)


def test_model_page_lists_project_authors():
    from core.model_card import PROJECT_AUTHORS
    at = _app("model")
    text = " ".join(m.value for m in at.markdown)
    assert PROJECT_AUTHORS == ["Yzaat", "Dair", "Kalys", "Ilimbek", "Milana", "Janara"]
    assert ", ".join(PROJECT_AUTHORS) in text


def test_public_mode_keeps_history_in_session_only(monkeypatch, tmp_path):
    import config
    monkeypatch.setattr(config, "PUBLIC_MODE", True)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "db.sqlite")
    at = _app("samples")
    next(b for b in at.button if b.label == "Анализ").click().run()
    next(b for b in at.button if b.label == "Начать анализ").click().run()
    assert not at.exception, [e.message for e in at.exception]
    res = at.session_state["analysis_result"]
    assert not res.storage_errors and res.pdf_bytes
    # Same session: the examination is in its history, with the report available.
    repo = at.session_state["_ps_session_repo"]
    assert repo.get(res.exam_id) is not None
    assert repo.read_file(repo.get(res.exam_id).report_path) == res.pdf_bytes
    # Nothing was written to disk.
    assert not (tmp_path / "data").exists()
    # A new visitor (new session) sees an empty history.
    other = _app("history")
    assert not other.exception
    assert not any(res.exam_id in m.value for m in other.markdown)
