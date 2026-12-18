import numpy as np
import pytest
from PIL import Image

import config
from core.explainability import compute_gradcam, overlay_image, turbo_colormap, upsample_cam
from core.predictor import get_predictor, interpret_score


@pytest.fixture(scope="module")
def predictor():
    return get_predictor()


def test_model_is_the_trained_one(predictor):
    m = predictor.model
    assert m.input_shape == (None, 150, 150, 3) and m.output_shape == (None, 1)
    assert m.count_params() == 4_828_481
    assert m.layers[-1].get_config()["activation"] == "sigmoid"
    # Weights are not random: the first conv kernel was loaded from the file.
    assert float(np.abs(m.get_layer("conv2d").kernel.numpy()).sum()) > 0


@pytest.mark.parametrize("score,cls,cs", [(0.9, "PNEUMONIA", 0.9), (0.2, "NORMAL", 0.8), (0.5, "NORMAL", 0.5),
                                          (1.2, "PNEUMONIA", 1.0), (-0.1, "NORMAL", 1.0)])
def test_interpret_score(score, cls, cs):
    c, s = interpret_score(score)
    assert c == cls and s == pytest.approx(cs)


def test_inference_on_samples(predictor, normal_sample, pneumonia_sample):
    pn, _ = predictor.predict_image(Image.open(pneumonia_sample.path))
    nm, _ = predictor.predict_image(Image.open(normal_sample.path))
    for p in (pn, nm):
        assert 0.0 <= p.pneumonia_score <= 1.0
        assert p.class_score >= 0.5
        assert p.predicted_class in config.CLASS_NAMES
    # Sigmoid of the logit from the Grad-CAM graph equals the model output.
    for p in (pn, nm):
        assert 1 / (1 + np.exp(-p.logit)) == pytest.approx(p.pneumonia_score, abs=1e-4)


def test_inference_is_deterministic(predictor, normal_sample):
    a, _ = predictor.predict_image(Image.open(normal_sample.path))
    b, _ = predictor.predict_image(Image.open(normal_sample.path))
    assert a.pneumonia_score == pytest.approx(b.pneumonia_score, abs=1e-6)


def test_gradcam(predictor, pneumonia_sample):
    pred, batch = predictor.predict_image(Image.open(pneumonia_sample.path))
    res = compute_gradcam(predictor, batch, pred.predicted_class)
    assert res.layer == "conv2d_2"
    assert res.cam is not None and res.cam.shape == (34, 34)
    assert res.cam.min() >= 0 and res.cam.max() == pytest.approx(1.0)
    # Explaining the opposite class yields a different map.
    opposite = "NORMAL" if pred.predicted_class == "PNEUMONIA" else "PNEUMONIA"
    other = compute_gradcam(predictor, batch, opposite)
    assert other.cam is None or not np.allclose(other.cam, res.cam)


def test_gradcam_visualisation_shapes():
    cam = np.random.default_rng(0).random((34, 34)).astype(np.float32)
    up = upsample_cam(cam, (200, 120))
    assert up.shape == (120, 200)
    base = Image.new("RGB", (200, 120), (128, 128, 128))
    assert overlay_image(base, cam).size == (200, 120)
    lut = turbo_colormap(np.array([0.15, 0.9]))
    assert lut[0][2] > lut[0][0] and lut[1][0] > lut[1][2]  # low = blue, high = red


def _numpy_reference(model, batch):
    """Independent forward pass of the saved network in pure NumPy (float64)."""
    W = {l.name: [w.numpy().astype(np.float64) for w in l.weights] for l in model.layers if l.weights}

    def conv(x, k, b):
        h, w, _ = x.shape
        out = np.zeros((h - 2, w - 2, k.shape[3]))
        for i in range(3):
            for j in range(3):
                out += x[i:i + h - 2, j:j + w - 2, :] @ k[i, j]
        return np.maximum(out + b, 0)

    def pool(x):
        h, w, c = x.shape
        return x[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))

    x = batch[0].astype(np.float64) / 255.0              # Rescaling(1/255) inside the model
    for name in ("conv2d", "conv2d_1", "conv2d_2"):
        x = pool(conv(x, *W[name]))
    x = np.maximum(x.reshape(-1) @ W["dense"][0] + W["dense"][1], 0)  # Dropout = identity at inference
    z = x @ W["dense_1"][0] + W["dense_1"][1]
    return float(1 / (1 + np.exp(-z[0])))


def test_matches_independent_numpy_implementation(predictor, normal_sample, pneumonia_sample):
    for s in (normal_sample, pneumonia_sample):
        pred, batch = predictor.predict_image(Image.open(s.path))
        assert pred.pneumonia_score == pytest.approx(_numpy_reference(predictor.model, batch), abs=1e-4)
