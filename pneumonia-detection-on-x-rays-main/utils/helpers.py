"""Small shared helpers: formatting, identifiers, Russian labels."""
from __future__ import annotations

import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

# Russian display names for model classes and quality levels.
CLASS_LABELS_RU = {"NORMAL": "Норма", "PNEUMONIA": "Пневмония"}
QUALITY_LABELS_RU = {"good": "Хорошее", "acceptable": "Приемлемое", "poor": "Низкое"}


def class_ru(name: str) -> str:
    return CLASS_LABELS_RU.get(name, name)


def quality_ru(level: str) -> str:
    return QUALITY_LABELS_RU.get(level, level)


def new_exam_id(now: datetime | None = None) -> str:
    """Unique, non-guessable examination ID, e.g. ``EX-20261217-7F3A9C``.

    ASCII only, so it is safe to use in report file names on every OS.

    The date prefix helps humans; the random suffix (24 bits from a CSPRNG)
    prevents enumeration. The ID contains no personal data.
    """
    now = now or datetime.now()
    return f"EX-{now:%Y%m%d}-{secrets.token_hex(3).upper()}"


EXAM_ID_RE = re.compile(r"^EX-\d{8}-[0-9A-F]{6}$")


def is_valid_exam_id(value: str) -> bool:
    return bool(EXAM_ID_RE.match(value or ""))


def now_local() -> datetime:
    return datetime.now().astimezone()


def to_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def from_iso(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone()


def fmt_datetime(dt: datetime) -> str:
    return dt.strftime("%d.%m.%Y %H:%M:%S")


def fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} Б"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} КБ".replace(".", ",")
    return f"{n / 1024 ** 2:.2f} МБ".replace(".", ",")


def fmt_pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f} %".replace(".", ",")


def fmt_seconds(s: float) -> str:
    return f"{s:.2f} с".replace(".", ",")


_SAFE_NAME_RE = re.compile(r"[^\w.\-() ]+", re.UNICODE)


def safe_filename(name: str, max_len: int = 80) -> str:
    """Strip directories and unsafe characters from a user-supplied file name.

    The result is only used for display / the history table, never as a path.
    """
    base = Path(str(name).replace("\\", "/")).name
    base = _SAFE_NAME_RE.sub("_", base).strip(" .") or "image"
    if len(base) > max_len:
        stem, dot, ext = base.rpartition(".")
        base = (stem[: max_len - len(ext) - 1] + "." + ext) if dot else base[:max_len]
    return base


def plural_ru(n: int, one: str, few: str, many: str) -> str:
    """Russian plural form: 1 снимок, 2 снимка, 5 снимков."""
    n = abs(n)
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many
