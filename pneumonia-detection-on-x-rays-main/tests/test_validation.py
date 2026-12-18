import io

import numpy as np
import pytest
from PIL import Image

import config
from utils.validation import ImageValidationError, load_and_validate


def _png(size=(300, 300), mode="L"):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (size[1], size[0]), dtype=np.uint8)).convert(mode).save(buf, "PNG")
    return buf.getvalue()


def test_valid_jpeg(jpeg_bytes):
    li = load_and_validate(jpeg_bytes(), "снимок.jpg")
    assert (li.width, li.height, li.format) == (600, 500, "JPEG")


def test_valid_png_and_jpeg_extension_variants():
    assert load_and_validate(_png(), "a.PNG").format == "PNG"
    assert load_and_validate(_png(), "a.jpeg").format == "PNG"  # content wins over a wrong extension


@pytest.mark.parametrize("name", ["scan.gif", "scan.bmp", "scan.dcm", "scan", "report.pdf"])
def test_unsupported_extension(jpeg_bytes, name):
    with pytest.raises(ImageValidationError, match="Неподдерживаемый формат"):
        load_and_validate(jpeg_bytes(), name)


def test_empty_file():
    with pytest.raises(ImageValidationError, match="пуст"):
        load_and_validate(b"", "a.jpg")


def test_too_large(monkeypatch, jpeg_bytes):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1000)
    with pytest.raises(ImageValidationError, match="слишком большой"):
        load_and_validate(jpeg_bytes(), "a.jpg")


def test_not_an_image():
    with pytest.raises(ImageValidationError, match="не соответствует формату"):
        load_and_validate(b"hello world, not an image", "a.png")


def test_truncated_jpeg(jpeg_bytes):
    data = jpeg_bytes()
    with pytest.raises(ImageValidationError):
        load_and_validate(data[: len(data) // 3], "a.jpg")


def test_corrupted_png():
    data = bytearray(_png())
    data[60:200] = b"\x00" * 140  # destroy the IDAT chunk
    with pytest.raises(ImageValidationError):
        load_and_validate(bytes(data), "a.png")


def test_too_small(jpeg_bytes):
    with pytest.raises(ImageValidationError, match="слишком маленькое"):
        load_and_validate(jpeg_bytes(size=(40, 40)), "a.jpg")


def test_filename_is_sanitised(jpeg_bytes):
    li = load_and_validate(jpeg_bytes(), "..\\..\\secret/<x>.jpg")
    assert "/" not in li.filename and "\\" not in li.filename and "<" not in li.filename
