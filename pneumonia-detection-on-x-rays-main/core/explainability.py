"""Grad-CAM for the trained CNN (Selvaraju et al., 2017).

The network is a plain CNN whose last convolutional layer (``conv2d_2``,
34×34×128) feeds Flatten → Dense → Dropout → Dense(1, sigmoid). This is the
standard setting for Grad-CAM, so the method is directly applicable — no
substitute technique is needed.

Target: the *pre-sigmoid logit* z of the final neuron. For a PNEUMONIA
prediction we explain +z, for NORMAL we explain −z (evidence for the
predicted class). Using the logit avoids vanishing gradients when the sigmoid
is saturated (scores ≈ 0 or 1).

The heatmap shows where the model's prediction was sensitive. It is NOT a
segmentation and NOT a confirmed location of disease.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

import config


@dataclass
class GradCamResult:
    cam: np.ndarray | None     # (34, 34) in [0, 1], or None if uninformative
    target_class: str
    layer: str
    message: str | None = None # Russian explanation when cam is None


def compute_gradcam(predictor, batch: np.ndarray, target_class: str) -> GradCamResult:
    import tensorflow as tf

    sign = 1.0 if target_class == "PNEUMONIA" else -1.0
    x = tf.convert_to_tensor(batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out, feats = predictor.explain_model(x, training=False)
        tape.watch(conv_out)
        target = sign * predictor.logit_from_features(feats)[:, 0]
    grads = tape.gradient(target, conv_out)
    if grads is None:
        return GradCamResult(None, target_class, config.GRADCAM_LAYER, "Не удалось вычислить градиенты модели.")

    weights = tf.reduce_mean(grads, axis=(1, 2))                   # α_k: (1, C)
    cam = tf.nn.relu(tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1))[0].numpy()

    peak = float(cam.max())
    if not np.isfinite(peak) or peak <= 1e-12:
        # Honest fallback: no positive evidence — do not draw an artificial map.
        return GradCamResult(
            None, target_class, config.GRADCAM_LAYER,
            "Карта Grad-CAM не содержит положительных значений для этого снимка: "
            "модель не выделила областей, усиливающих предсказанный класс. "
            "Тепловая карта не отображается, чтобы не создавать ложного впечатления.",
        )
    return GradCamResult((cam / peak).astype(np.float32), target_class, config.GRADCAM_LAYER)


# --- Visualisation ----------------------------------------------------------

def turbo_colormap(x: np.ndarray) -> np.ndarray:
    """'Turbo' colormap (polynomial approximation by A. Mikhailov / R. Du).

    Maps values in [0, 1] → RGB uint8. Blue = low influence, red = high.
    Implemented with numpy so matplotlib is not a runtime dependency.
    """
    x = np.clip(x, 0.0, 1.0)
    r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
    g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
    b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
    rgb = np.stack([r, g, b], axis=-1)
    return (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)


def upsample_cam(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear upsampling of the CAM to (width, height).

    The model input is the whole image stretched to 150×150, so the CAM covers
    the full image extent and maps back by simple stretching.
    """
    im = Image.fromarray(cam.astype(np.float32), mode="F").resize(size, Image.Resampling.BILINEAR)
    return np.clip(np.asarray(im, dtype=np.float32), 0.0, 1.0)


def display_base(img: Image.Image, max_side: int = 768) -> Image.Image:
    """Grayscale-looking RGB copy of the X-ray for display (aspect preserved)."""
    from core.preprocessing import to_rgb_uint8

    base = Image.fromarray(to_rgb_uint8(img))
    base.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return base


def heatmap_image(cam: np.ndarray, size: tuple[int, int]) -> Image.Image:
    return Image.fromarray(turbo_colormap(upsample_cam(cam, size)))


def overlay_image(base: Image.Image, cam: np.ndarray, opacity: float = 0.45) -> Image.Image:
    """Blend the coloured CAM onto the X-ray; weak regions stay transparent."""
    up = upsample_cam(cam, base.size)
    heat = turbo_colormap(up).astype(np.float32)
    b = np.asarray(base.convert("RGB"), dtype=np.float32)
    alpha = (opacity * np.clip(up * 1.4, 0, 1))[..., None]
    out = b * (1 - alpha) + heat * alpha
    return Image.fromarray(out.round().astype(np.uint8))


def colorbar_image(width: int = 400, height: int = 14) -> Image.Image:
    grad = np.linspace(0, 1, width)[None, :].repeat(height, axis=0)
    return Image.fromarray(turbo_colormap(grad))
