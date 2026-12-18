"""Central configuration.

All paths are built with pathlib so they work on Windows and Linux.
Values that differ between deployments can be overridden with environment
variables (see .env.example). No secrets are stored here.
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

APP_NAME = "ПневмоСкан"
APP_FULL_NAME = "ПневмоСкан — исследовательская система анализа рентгеновских снимков"
APP_VERSION = "2.0.0"

# --- Model ------------------------------------------------------------------
MODEL_PATH = Path(os.getenv("PNEUMO_MODEL_PATH", BASE_DIR / "models" / "pneumonia_cnn_model.keras"))
MODEL_VERSION = "pneumonia_cnn_model.keras (CNN, Keras 3.13.2, сохранена 2026-09-08)"
IMG_SIZE = (150, 150)            # (height, width) — from x_ray.ipynb, IMG_SIZE = (150, 150)
CLASS_NAMES = ("NORMAL", "PNEUMONIA")  # alphabetical order of image_dataset_from_directory
DECISION_THRESHOLD = 0.5         # notebook: y_pred = (y_pred_proba > 0.5)
GRADCAM_LAYER = "conv2d_2"       # last convolutional layer of the trained network

# --- Private storage (never served by Streamlit) ----------------------------
DATA_DIR = Path(os.getenv("PNEUMO_DATA_DIR", BASE_DIR / "data"))
DB_PATH = Path(os.getenv("PNEUMO_DB_PATH", DATA_DIR / "pneumoscan.db"))
REPORTS_DIR = DATA_DIR / "reports"
EXAM_IMAGES_DIR = DATA_DIR / "exams"
# Store downscaled previews (original + Grad-CAM overlay) so that previous
# results can be reopened. Set to "false" to keep only numeric results + PDF.
STORE_PREVIEWS = os.getenv("PNEUMO_STORE_PREVIEWS", "true").strip().lower() in {"1", "true", "yes"}
PREVIEW_MAX_SIDE = 640
# Public demo mode (e.g. Hugging Face Spaces): nothing a visitor uploads is written to disk.
# History, reports and previews live only in memory, in the visitor's own browser session,
# and disappear when the tab is closed — visitors never see each other's examinations.
_TRUE = {"1", "true", "yes"}
# Enabled by PNEUMO_PUBLIC_MODE=1, and automatically on Streamlit Community Cloud
# (apps there run from /mount/src/<repository>), so a public deployment can never
# fall back to a shared history by a forgotten setting.
ON_STREAMLIT_CLOUD = BASE_DIR.as_posix().startswith("/mount/src/")
PUBLIC_MODE = os.getenv("PNEUMO_PUBLIC_MODE", "").strip().lower() in _TRUE or ON_STREAMLIT_CLOUD

# --- Upload validation ------------------------------------------------------
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png")
MAX_UPLOAD_MB = int(os.getenv("PNEUMO_MAX_UPLOAD_MB", "15"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MIN_IMAGE_SIDE = 64              # below this the image cannot be analysed at all
MAX_IMAGE_PIXELS = 60_000_000    # protects against decompression bombs

# --- Sample dataset ---------------------------------------------------------
SAMPLES_DIR = BASE_DIR / "samples"
SAMPLES_METADATA = SAMPLES_DIR / "dataset_metadata.csv"
SAMPLE_CLASSES = ("NORMAL", "PNEUMONIA")

# --- Fonts for PDF (DejaVu supports Cyrillic; bundled, see assets/fonts) ----
FONTS_DIR = BASE_DIR / "assets" / "fonts"
