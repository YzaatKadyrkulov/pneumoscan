import numpy as np
import tensorflow as tf
from PIL import Image

from core.preprocessing import preprocess, to_rgb_uint8


def test_shape_dtype_range(normal_sample):
    batch = preprocess(Image.open(normal_sample.path))
    assert batch.shape == (1, 150, 150, 3) and batch.dtype == np.float32
    assert 0 <= batch.min() and batch.max() <= 255 and batch.max() > 1  # NOT rescaled: Rescaling is inside the model


def test_matches_training_loader(pneumonia_sample):
    """Identical to what image_dataset_from_directory produced during training."""
    raw = tf.io.read_file(str(pneumonia_sample.path))
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    ref = tf.image.resize(img, (150, 150), method="bilinear").numpy()
    ours = preprocess(Image.open(pneumonia_sample.path))[0]
    # Different JPEG decoders (libjpeg in PIL vs TF) may differ by a few grey levels.
    assert np.abs(ours - ref).mean() < 1.0


def test_gray_equals_rgb_replication():
    arr = np.random.default_rng(0).integers(0, 255, (80, 90), dtype=np.uint8)
    g = to_rgb_uint8(Image.fromarray(arr, "L"))
    assert g.shape == (80, 90, 3) and (g[..., 0] == g[..., 2]).all()


def test_16bit_png_not_clipped():
    arr = (np.linspace(0, 65535, 100 * 100).reshape(100, 100)).astype(np.uint16)
    im = Image.fromarray(arr)
    assert im.mode.startswith("I;16")
    out = to_rgb_uint8(im)
    assert out.min() == 0 and out.max() == 255 and 100 < out.mean() < 155


def test_rgba_alpha_dropped():
    im = Image.new("RGBA", (64, 64), (10, 20, 30, 0))
    assert to_rgb_uint8(im)[0, 0].tolist() == [10, 20, 30]
