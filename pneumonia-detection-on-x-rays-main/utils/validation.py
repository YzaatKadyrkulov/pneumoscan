"""Upload validation: file type, size, integrity.

Every check produces a user-facing Russian message. Validation never looks at
the medical content of the image — that is the job of the quality module.
"""
from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

import config
from utils.helpers import fmt_bytes, safe_filename

# Protect against decompression bombs (very large declared dimensions).
Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS

_MAGIC = {
    b"\xff\xd8\xff": "JPEG",
    b"\x89PNG\r\n\x1a\n": "PNG",
}


class ImageValidationError(ValueError):
    """Raised when an uploaded file cannot be accepted. Message is in Russian."""


@dataclass
class LoadedImage:
    image: Image.Image            # decoded, EXIF-oriented, fully loaded
    filename: str                 # sanitised display name
    size_bytes: int
    format: str                   # "JPEG" / "PNG"
    mode: str                     # original PIL mode, e.g. "L", "RGB", "I;16"
    width: int
    height: int
    raw: bytes = field(repr=False, default=b"")


def _sniff_format(data: bytes) -> str | None:
    for magic, fmt in _MAGIC.items():
        if data.startswith(magic):
            return fmt
    return None


def load_and_validate(data: bytes, filename: str) -> LoadedImage:
    """Validate raw bytes of an uploaded file and decode them.

    Raises ImageValidationError with a clear Russian explanation on failure.
    """
    name = safe_filename(filename)
    ext = Path(name).suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Неподдерживаемый формат файла «{ext or 'без расширения'}». "
            "Допустимы только JPG, JPEG и PNG."
        )
    if not data:
        raise ImageValidationError("Файл пуст (0 байт).")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise ImageValidationError(
            f"Файл слишком большой: {fmt_bytes(len(data))}. "
            f"Максимально допустимый размер — {config.MAX_UPLOAD_MB} МБ."
        )

    sniffed = _sniff_format(data)
    if sniffed is None:
        raise ImageValidationError(
            "Содержимое файла не соответствует формату JPEG или PNG. "
            "Возможно, файл повреждён или имеет неверное расширение."
        )
    # A mismatch between extension and content (e.g. PNG saved as .jpg) is
    # tolerated: the content itself is a supported format and is decoded as such.

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            # Pass 1: structural verification (detects truncated / broken files).
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()
            # Pass 2: full decode (verify() leaves the object unusable).
            img = Image.open(io.BytesIO(data))
            original_mode = img.mode
            img.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageValidationError(
            "Изображение имеет слишком большое разрешение и не может быть обработано безопасно."
        ) from None
    except UnidentifiedImageError:
        raise ImageValidationError("Не удалось распознать изображение. Файл повреждён или не является снимком.") from None
    except (OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            "Файл изображения повреждён или обрезан и не может быть прочитан."
        ) from exc

    if img.format not in {"JPEG", "PNG"}:
        raise ImageValidationError("Поддерживаются только изображения JPEG и PNG.")
    if getattr(img, "n_frames", 1) > 1:
        raise ImageValidationError("Анимированные изображения не поддерживаются.")

    img = ImageOps.exif_transpose(img)  # same orientation handling as the original app
    w, h = img.size
    if min(w, h) < config.MIN_IMAGE_SIDE:
        raise ImageValidationError(
            f"Изображение слишком маленькое ({w} × {h} пикс.). "
            f"Минимальный размер стороны — {config.MIN_IMAGE_SIDE} пикс."
        )

    return LoadedImage(
        image=img,
        filename=name,
        size_bytes=len(data),
        format=sniffed,
        mode=original_mode,
        width=w,
        height=h,
        raw=data,
    )
