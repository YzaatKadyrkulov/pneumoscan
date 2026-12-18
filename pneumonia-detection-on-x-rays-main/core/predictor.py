"""Inference with the existing trained model (pneumonia_cnn_model.keras).

The model is loaded once per process and never modified or retrained.

Output interpretation (from x_ray.ipynb):
* the final layer is ``Dense(1, activation="sigmoid")``;
* labels came from ``image_dataset_from_directory`` with class_names
  ``['NORMAL', 'PNEUMONIA']`` → label 1 = PNEUMONIA;
* so the raw output is the model's score for PNEUMONIA, and the notebook
  classified with ``score > 0.5``.

The score is the output of a sigmoid, not a calibrated probability of disease.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

import config
from core.preprocessing import preprocess

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # see app.py: same results, much faster on CPU


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Prediction:
    predicted_class: str   # "NORMAL" | "PNEUMONIA"
    pneumonia_score: float # raw sigmoid output of the model (0..1)
    class_score: float     # score of the predicted class: s or 1 − s
    logit: float           # pre-sigmoid value of the last neuron
    inference_seconds: float

    @property
    def normal_score(self) -> float:
        return 1.0 - self.pneumonia_score


def interpret_score(score: float, threshold: float = config.DECISION_THRESHOLD) -> tuple[str, float]:
    """Map the raw sigmoid output to (class, score of that class).

    Matches the notebook rule ``score > threshold`` → PNEUMONIA.
    """
    score = float(np.clip(score, 0.0, 1.0))
    if score > threshold:
        return "PNEUMONIA", score
    return "NORMAL", 1.0 - score


class Predictor:
    """Wraps the Keras model plus a functional view used for Grad-CAM."""

    def __init__(self, model_path=config.MODEL_PATH):
        if not os.path.exists(model_path):
            raise ModelLoadError(f"Файл модели не найден: {os.path.basename(str(model_path))}")
        import keras

        try:
            self.model = keras.models.load_model(model_path, compile=False)
        except Exception as exc:  # corrupted file / incompatible Keras
            raise ModelLoadError("Не удалось загрузить файл обученной модели.") from exc
        self._lock = threading.Lock()
        self._build_explain_model(keras)

    # -- Grad-CAM support ---------------------------------------------------
    def _build_explain_model(self, keras) -> None:
        """Rebuild the Sequential model as a functional graph exposing
        (last conv activations, input of the final Dense layer).

        The data-augmentation sub-model (RandomRotation/Zoom/Contrast) is an
        identity at inference time, so it is skipped. Weights are shared with
        self.model — nothing is copied or re-initialised.
        """
        layers = self.model.layers
        self.final_dense = layers[-1]
        inp = keras.Input(shape=(*config.IMG_SIZE, 3))
        x, conv_out = inp, None
        for layer in layers[:-1]:
            if isinstance(layer, keras.Sequential):  # augmentation block
                continue
            x = layer(x)
            if layer.name == config.GRADCAM_LAYER:
                conv_out = x
        if conv_out is None:
            raise ModelLoadError(f"Слой {config.GRADCAM_LAYER} не найден в модели.")
        self.explain_model = keras.Model(inp, [conv_out, x], name="gradcam_view")

    def logit_from_features(self, features):
        """Pre-sigmoid output of the final Dense layer (computed with its own weights)."""
        import tensorflow as tf

        kernel, bias = self.final_dense.kernel, self.final_dense.bias
        return tf.matmul(features, kernel) + bias

    # -- Inference ----------------------------------------------------------
    def predict_batch(self, batch: np.ndarray) -> Prediction:
        t0 = time.perf_counter()
        with self._lock:
            score = float(self.model(batch, training=False).numpy()[0][0])
            _, feats = self.explain_model(batch, training=False)
            logit = float(self.logit_from_features(feats).numpy()[0][0])
        elapsed = time.perf_counter() - t0
        cls, cls_score = interpret_score(score)
        return Prediction(cls, float(np.clip(score, 0, 1)), cls_score, logit, elapsed)

    def predict_image(self, img: Image.Image) -> tuple[Prediction, np.ndarray]:
        batch = preprocess(img)
        return self.predict_batch(batch), batch

    def summary_rows(self) -> list[tuple[str, str, str, int]]:
        """(layer name, type, output shape, params) for the model page."""
        rows = []
        for layer in self.model.layers:
            shape = getattr(layer, "output", None)
            shape = tuple(shape.shape) if shape is not None else ()
            rows.append((layer.name, type(layer).__name__, str(shape).replace("None", "N"), layer.count_params()))
        return rows

    def total_params(self) -> int:
        return int(self.model.count_params())


_load_lock = threading.Lock()


@lru_cache(maxsize=1)
def _cached_predictor(path: str) -> Predictor:
    return Predictor(path)


def get_predictor() -> Predictor:
    """Process-wide singleton (thread-safe first load)."""
    with _load_lock:
        return _cached_predictor(str(config.MODEL_PATH))
