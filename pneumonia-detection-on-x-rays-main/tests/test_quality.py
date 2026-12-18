import numpy as np
from PIL import Image, ImageFilter

from core.image_quality import assess_quality
from utils.samples import load_samples


def _check(rep, key):
    return next(c for c in rep.checks if c.key == key)


def test_real_samples_are_mostly_not_poor():
    items = load_samples()[::25]  # 40 images across both classes
    levels = [assess_quality(Image.open(it.path)).level for it in items]
    assert levels and levels.count("poor") / len(levels) < 0.1


def test_empty_image_is_poor():
    rep = assess_quality(Image.new("L", (800, 800), 0))
    assert rep.level == "poor" and _check(rep, "content").status == "fail"


def test_dark_image_is_flagged(normal_sample):
    im = Image.open(normal_sample.path).convert("L").point(lambda v: v // 8)
    assert _check(assess_quality(im), "brightness").status == "fail"


def test_blur_is_flagged(normal_sample):
    im = Image.open(normal_sample.path).convert("L")
    sharp = assess_quality(im).metrics["laplacian_var"]
    blurred = assess_quality(im.filter(ImageFilter.GaussianBlur(12)))
    assert blurred.metrics["laplacian_var"] < sharp
    assert _check(blurred, "sharpness").status in ("warn", "fail")


def test_low_resolution_flagged(normal_sample):
    im = Image.open(normal_sample.path).convert("L").resize((120, 110))
    assert _check(assess_quality(im), "resolution").status == "fail"


def test_color_image_flagged():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (500, 500, 3), dtype=np.uint8)
    assert _check(assess_quality(Image.fromarray(arr, "RGB")), "color").status == "warn"


def test_roundtrip_dict(normal_sample):
    from core.image_quality import QualityReport
    rep = assess_quality(Image.open(normal_sample.path))
    assert QualityReport.from_dict(rep.to_dict()).to_dict() == rep.to_dict()
