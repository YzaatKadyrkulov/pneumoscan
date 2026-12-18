"""Technical image-quality assessment performed before inference.

These are simple, transparent heuristics on pixel statistics. They do NOT
look for pathology and never influence the model's prediction. They are not
clinically validated criteria.

Calibration check on the 1000-image demonstration set (real X-rays from
Kermany et al. and NIH ChestX-ray14): 869 "good", 130 "acceptable", 1 "poor".
The earlier Kermany-only set gave percentiles 1–99 %: mean 79–156, std 40–75,
Laplacian variance 41–258. Synthetic degradations (empty, dark,
blurred, tiny, coloured images) are flagged — see tests/test_quality.py.

Overall level:
* "poor"       — at least one check failed (analysis is technically possible,
                 but the result is likely unreliable);
* "acceptable" — no failures, but at least one warning;
* "good"       — all checks passed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from PIL import Image

from core.preprocessing import to_rgb_uint8

OK, WARN, FAIL = "ok", "warn", "fail"

# Thresholds (8-bit intensity scale unless stated otherwise).
MIN_SIDE_FAIL = 150        # smaller than the model input itself
MIN_SIDE_WARN = 400
ASPECT_WARN = (0.5, 2.0)   # width / height; stretching to 150×150 distorts beyond this
BRIGHT_FAIL = (35, 220)
BRIGHT_WARN = (55, 200)
CONTRAST_FAIL = 18         # std of intensities
CONTRAST_WARN = 32
EMPTY_STD = 3.0
CLIP_WARN = 0.20           # share of pixels at 0 or 255
COLOR_WARN = 8.0           # mean |R−G|+|G−B| on 0–255 scale
BLUR_FAIL = 8.0            # variance of Laplacian on 512-px grayscale
BLUR_WARN = 25.0
ANALYSIS_SIDE = 512


@dataclass
class QualityCheck:
    key: str
    title: str
    value: str
    status: str
    message: str


@dataclass
class QualityReport:
    level: str                       # good / acceptable / poor
    checks: list[QualityCheck] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def problems(self) -> list[QualityCheck]:
        return [c for c in self.checks if c.status != OK]

    def to_dict(self) -> dict:
        return {"level": self.level, "checks": [asdict(c) for c in self.checks], "metrics": self.metrics}

    @classmethod
    def from_dict(cls, d: dict) -> "QualityReport":
        return cls(d["level"], [QualityCheck(**c) for c in d.get("checks", [])], d.get("metrics", {}))


def _laplacian_variance(gray: np.ndarray) -> float:
    """Variance of a 4-neighbour Laplacian — a classic focus/blur measure."""
    g = gray.astype(np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def _fmt(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def assess_quality(img: Image.Image) -> QualityReport:
    rgb = to_rgb_uint8(img)
    h, w = rgb.shape[:2]
    rgbf = rgb.astype(np.float32)
    gray = rgbf.mean(axis=2)

    # Downscale once for scale-independent texture statistics.
    small = Image.fromarray(gray.astype(np.uint8))
    small.thumbnail((ANALYSIS_SIDE, ANALYSIS_SIDE), Image.Resampling.BILINEAR)
    g_small = np.asarray(small, dtype=np.float32)

    mean = float(gray.mean())
    std = float(gray.std())
    clipped = float(((gray <= 1) | (gray >= 254)).mean())
    color_dev = float((np.abs(rgbf[..., 0] - rgbf[..., 1]) + np.abs(rgbf[..., 1] - rgbf[..., 2])).mean())
    blur = _laplacian_variance(g_small)
    aspect = w / h

    checks: list[QualityCheck] = []

    # 1. Empty / corrupted content
    if std < EMPTY_STD:
        checks.append(QualityCheck("content", "Содержимое", f"σ = {_fmt(std)}", FAIL,
            "Изображение почти однотонное (пустое, полностью чёрное или белое). Анализ такого файла не имеет смысла."))
    else:
        checks.append(QualityCheck("content", "Содержимое", "есть", OK, "Изображение содержит детали, признаков пустого файла нет."))

    # 2. Resolution
    side = min(w, h)
    res_val = f"{w} × {h} пикс."
    if side < MIN_SIDE_FAIL:
        checks.append(QualityCheck("resolution", "Разрешение", res_val, FAIL,
            f"Меньшая сторона ({side} пикс.) меньше входного размера модели (150 пикс.); мелкие детали потеряны."))
    elif side < MIN_SIDE_WARN:
        checks.append(QualityCheck("resolution", "Разрешение", res_val, WARN,
            "Невысокое разрешение. Модель работает с 150 × 150 пикс., но исходный снимок низкого разрешения может быть сжат или вырезан из другого изображения."))
    else:
        checks.append(QualityCheck("resolution", "Разрешение", res_val, OK, "Разрешение достаточно для входа модели."))

    # 3. Aspect ratio (model stretches the image to a square)
    if not ASPECT_WARN[0] <= aspect <= ASPECT_WARN[1]:
        checks.append(QualityCheck("aspect", "Пропорции", _fmt(aspect, 2), WARN,
            "Необычные пропорции: при приведении к квадрату 150 × 150 изображение сильно исказится. Возможно, снимок обрезан."))
    else:
        checks.append(QualityCheck("aspect", "Пропорции", _fmt(aspect, 2), OK, "Пропорции типичны для рентгенограммы грудной клетки."))

    # 4. Brightness
    if not BRIGHT_FAIL[0] <= mean <= BRIGHT_FAIL[1]:
        checks.append(QualityCheck("brightness", "Яркость", _fmt(mean), FAIL,
            "Изображение слишком тёмное или слишком светлое — значимая часть информации может быть потеряна."))
    elif not BRIGHT_WARN[0] <= mean <= BRIGHT_WARN[1]:
        checks.append(QualityCheck("brightness", "Яркость", _fmt(mean), WARN, "Яркость за пределами типичного диапазона."))
    else:
        checks.append(QualityCheck("brightness", "Яркость", _fmt(mean), OK, "Средняя яркость в типичном диапазоне."))

    # 5. Contrast
    if std < CONTRAST_FAIL:
        checks.append(QualityCheck("contrast", "Контраст", _fmt(std), FAIL, "Очень низкий контраст: структуры плохо различимы."))
    elif std < CONTRAST_WARN:
        checks.append(QualityCheck("contrast", "Контраст", _fmt(std), WARN, "Пониженный контраст."))
    else:
        checks.append(QualityCheck("contrast", "Контраст", _fmt(std), OK, "Контраст достаточный."))

    # 6. Clipping (over/under exposure)
    if clipped > CLIP_WARN:
        checks.append(QualityCheck("clipping", "Пересвет / недосвет", f"{_fmt(clipped * 100)} %", WARN,
            "Большая доля пикселей имеет предельные значения (чистый чёрный или белый)."))
    else:
        checks.append(QualityCheck("clipping", "Пересвет / недосвет", f"{_fmt(clipped * 100)} %", OK, "Доля предельных значений невелика."))

    # 7. Sharpness / blur
    if blur < BLUR_FAIL:
        checks.append(QualityCheck("sharpness", "Резкость", _fmt(blur), FAIL, "Изображение сильно размыто."))
    elif blur < BLUR_WARN:
        checks.append(QualityCheck("sharpness", "Резкость", _fmt(blur), WARN, "Изображение выглядит несколько размытым."))
    else:
        checks.append(QualityCheck("sharpness", "Резкость", _fmt(blur), OK, "Признаков выраженного размытия нет."))

    # 8. Colour mode — X-rays are grayscale
    mode_desc = {"L": "оттенки серого", "RGB": "RGB", "RGBA": "RGBA", "P": "палитра", "LA": "оттенки серого + альфа"}.get(img.mode, img.mode)
    if color_dev > COLOR_WARN:
        checks.append(QualityCheck("color", "Цветность", f"{mode_desc}, цветное", WARN,
            "Изображение содержит цвет. Рентгенограммы монохромны — возможно, это фотография экрана, аннотированный снимок или не рентгенограмма."))
    else:
        checks.append(QualityCheck("color", "Цветность", f"{mode_desc}, монохромное", OK, "Изображение монохромное, как и ожидается для рентгенограммы."))

    if any(c.status == FAIL for c in checks):
        level = "poor"
    elif any(c.status == WARN for c in checks):
        level = "acceptable"
    else:
        level = "good"

    metrics = {
        "width": w, "height": h, "mean": round(mean, 2), "std": round(std, 2),
        "clipped": round(clipped, 4), "color_dev": round(color_dev, 2),
        "laplacian_var": round(blur, 2), "aspect": round(aspect, 3), "mode": img.mode,
    }
    return QualityReport(level, checks, metrics)
