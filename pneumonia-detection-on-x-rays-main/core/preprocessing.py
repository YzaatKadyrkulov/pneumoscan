"""Preprocessing that reproduces the training pipeline of x_ray.ipynb.

Training used ``tf.keras.utils.image_dataset_from_directory(image_size=(150, 150))``.
Its loader does, per image:

1. decode with 3 channels (grayscale is replicated to RGB, alpha dropped);
2. ``tf.image.resize(img, (150, 150), method="bilinear")`` — no antialiasing,
   no aspect-ratio preservation (the image is stretched);
3. keeps float32 values in the 0–255 range.

Pixel scaling (``Rescaling(1/255)``) is *inside* the saved model, so it must
NOT be applied here. The original Streamlit app resized with PIL LANCZOS,
which differs from training; this module uses the training resize instead.
EXIF orientation is corrected before this step (see utils.validation), as in
the original app.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

import config


def to_rgb_uint8(img: Image.Image) -> np.ndarray:
    """Convert any supported PIL image to an (H, W, 3) uint8 array.

    8-bit images are converted exactly as TF's decoder would (gray → RGB
    replication, alpha dropped). High bit-depth PNGs (modes I;16 / I / F),
    which training never saw, are linearly min–max scaled to 8 bit first,
    because PIL's direct conversion would clip them to white.
    """
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
        gray = arr.round().astype(np.uint8)
        return np.repeat(gray[..., None], 3, axis=2)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def resize_like_training(rgb: np.ndarray) -> np.ndarray:
    """Bilinear resize to the model input size, as in image_dataset_from_directory."""
    import tensorflow as tf  # local import keeps module import light

    resized = tf.image.resize(
        tf.convert_to_tensor(rgb, dtype=tf.float32),
        config.IMG_SIZE,
        method="bilinear",
        antialias=False,
    )
    return resized.numpy().astype(np.float32)


def preprocess(img: Image.Image) -> np.ndarray:
    """PIL image → model batch of shape (1, 150, 150, 3), float32, 0–255."""
    arr = resize_like_training(to_rgb_uint8(img))
    return arr[None, ...]
