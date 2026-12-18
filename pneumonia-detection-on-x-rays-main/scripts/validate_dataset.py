"""Validate the demonstration dataset in samples/.

Usage:
    python scripts/validate_dataset.py [--samples samples] [--expected-per-class 500]

Checks
 1. exactly 1000 images in total;
 2. exactly 500 NORMAL images;
 3. exactly 500 PNEUMONIA images;
 4. every image is a valid JPEG (extension, signature, decoder format);
 5. no corrupted images (full decode + end-of-image marker);
 6. no duplicates (identical bytes or identical decoded pixels);
 7. correct class-directory structure and file naming;
 8. no identifiable patient information in file names, image metadata
    (EXIF / XMP / comments) or dataset_metadata.csv;
 9. age information: every row has a valid age group (child 1–12 / teen 13–17 /
    adult 18+), per-image ages are consistent with the group, and every class
    contains all three age groups;
10. at most one image per patient (patient key derived from the anonymised
    source identifier), so the same person never appears twice or in both classes;
 plus consistency of dataset_metadata.csv with the files on disk
 (every file listed, dimensions / format / hash match, licence and source present).

The script only reports; it never modifies or creates images. The exit code
is 0 only if every check passes, so a partial dataset can never be reported
as a successful validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
CLASSES = ("NORMAL", "PNEUMONIA")
NAME_RE = {"NORMAL": re.compile(r"^normal_\d{3}\.jpe?g$"), "PNEUMONIA": re.compile(r"^pneumonia_\d{3}\.jpe?g$")}
ALLOWED_ROOT = {"NORMAL", "PNEUMONIA", "dataset_metadata.csv"}
REQUIRED_COLUMNS = {"filename", "class_label", "dataset_source", "original_dataset_identifier",
                    "license", "width", "height", "file_format", "age_group"}
AGE_GROUPS = {"child": (1, 12), "teen": (13, 17), "adult": (18, 120)}
AGE_GROUP_RU = {"child": "дети 1–12", "teen": "подростки 13–17", "adult": "взрослые 18+"}
# Known anonymised identifier formats of the source datasets (Kermany et al.; NIH ChestX-ray14).
ORIGINAL_ID_RE = re.compile(
    r"^((train|val|test)/(NORMAL|PNEUMONIA)/((NORMAL2-)?IM-\d{4}-\d{4}(-\d{4})?|person\d+_(bacteria|virus)_\d+)\.jpe?g"
    r"|ChestX-ray14/\d{8}_\d{3}\.png)$",
    re.I)


def patient_key(original_id: str) -> str:
    """Anonymised patient key: NIH "00012345_002.png" → patient 00012345; Kermany
    "person12_bacteria_45" → person12, "IM-0045-0001" → IM-0045."""
    name = original_id.rsplit("/", 1)[-1]
    if original_id.startswith("ChestX-ray14/"):
        return "NIH-" + name.split("_", 1)[0]
    m = re.match(r"^(person\d+)_", name) or re.match(r"^((?:NORMAL2-)?IM-\d{4})-", name)
    return "KERMANY-" + (m.group(1) if m else name)
# Patterns that would indicate personal data if they appeared in names / metadata.
PII_PATTERNS = {
    "e-mail": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "телефон": re.compile(r"(?<!\d)(\+?\d[\d\s()-]{9,}\d)(?!\d)"),
    "дата (возможная дата рождения)": re.compile(r"\b(0?[1-9]|[12]\d|3[01])[./-](0?[1-9]|1[0-2])[./-](19|20)\d{2}\b"),
    "ключевое слово": re.compile(r"(patient\s*name|фио|пациент|birth|рожд|passport|паспорт|ИНН|СНИЛС|address|адрес)", re.I),
}


def _normalise(text: str) -> str:
    """Treat "_" and "-" as word separators so "patient_name_01.03.1990" is still caught."""
    return re.sub(r"[_\-]+", " ", text)


class Report:
    def __init__(self):
        self.lines, self.failed = [], 0

    def check(self, ok: bool, title: str, details: list[str] | None = None, limit: int = 10) -> None:
        self.lines.append(f"[{'OK  ' if ok else 'FAIL'}] {title}")
        if not ok:
            self.failed += 1
            for d in (details or [])[:limit]:
                self.lines.append(f"         - {d}")
            if details and len(details) > limit:
                self.lines.append(f"         … и ещё {len(details) - limit}")

    def info(self, text: str) -> None:
        self.lines.append(f"       {text}")


def _jpeg_problem(path: Path, data: bytes) -> str | None:
    if path.suffix.lower() not in (".jpg", ".jpeg"):
        return "расширение не .jpg/.jpeg"
    if not data.startswith(b"\xff\xd8\xff"):
        return "нет сигнатуры JPEG"
    if not data.rstrip(b"\x00").endswith(b"\xff\xd9"):
        return "нет маркера конца изображения (файл обрезан?)"
    return None


def validate(samples: Path, per_class: int) -> Report:
    r = Report()
    total_expected = per_class * len(CLASSES)
    r.lines.append(f"Проверка набора данных: {samples}")
    r.lines.append("=" * 72)

    if not samples.is_dir():
        r.check(False, "Папка samples существует", [str(samples)])
        return r

    # 7. Structure
    root_extra = sorted(p.name for p in samples.iterdir() if p.name not in ALLOWED_ROOT)
    missing_dirs = [c for c in CLASSES if not (samples / c).is_dir()]
    r.check(not root_extra and not missing_dirs, "Структура каталогов: samples/NORMAL, samples/PNEUMONIA, dataset_metadata.csv",
            [f"лишний объект в корне: {n}" for n in root_extra] + [f"нет папки {c}" for c in missing_dirs])

    files = {c: sorted(p for p in (samples / c).iterdir() if p.is_file()) if (samples / c).is_dir() else [] for c in CLASSES}
    subdirs = [str(p.relative_to(samples)) for c in CLASSES if (samples / c).is_dir() for p in (samples / c).iterdir() if p.is_dir()]
    bad_names = [f"{c}/{p.name}" for c in CLASSES for p in files[c] if not NAME_RE[c].match(p.name)]
    r.check(not bad_names and not subdirs, "Имена файлов соответствуют шаблону класса (normal_NNN.jpg / pneumonia_NNN.jpg)",
            bad_names + [f"вложенная папка: {d}" for d in subdirs])

    # 1–3. Counts
    n_norm, n_pn = len(files["NORMAL"]), len(files["PNEUMONIA"])
    r.check(n_norm + n_pn == total_expected, f"Всего изображений: {n_norm + n_pn} (ожидается {total_expected})")
    r.check(n_norm == per_class, f"NORMAL: {n_norm} (ожидается {per_class})")
    r.check(n_pn == per_class, f"PNEUMONIA: {n_pn} (ожидается {per_class})")

    # 4–6. Files
    invalid, corrupted, meta_found = [], [], []
    by_sha, by_pix = defaultdict(list), defaultdict(list)
    actual = {}
    for c in CLASSES:
        for p in files[c]:
            rel = f"{c}/{p.name}"
            data = p.read_bytes()
            prob = _jpeg_problem(p, data)
            if prob:
                invalid.append(f"{rel}: {prob}")
            try:
                with Image.open(p) as im:
                    fmt = im.format
                    im.load()  # full decode — raises on truncated/corrupt data
                    arr = np.asarray(im)
                    if len(im.getexif()) or im.info.get("xmp") or im.info.get("photoshop") or im.info.get("comment"):
                        meta_found.append(rel)
                    size = im.size
                if fmt != "JPEG":
                    invalid.append(f"{rel}: декодер определил формат {fmt}")
                if arr.size == 0 or float(arr.std()) < 1.0:
                    corrupted.append(f"{rel}: пустое или однотонное изображение")
            except Exception as exc:  # noqa: BLE001 — any decoder error means corruption
                corrupted.append(f"{rel}: {type(exc).__name__}")
                continue
            sha = hashlib.sha256(data).hexdigest()
            by_sha[sha].append(rel)
            by_pix[hashlib.sha256(arr.tobytes() + str(arr.shape).encode()).hexdigest()].append(rel)
            actual[rel] = {"sha": sha, "w": size[0], "h": size[1], "fmt": fmt, "label": c}

    r.check(not invalid, "Все файлы являются корректными JPEG", invalid)
    r.check(not corrupted, "Повреждённые или пустые изображения отсутствуют", corrupted)
    dup_bytes = [", ".join(v) for v in by_sha.values() if len(v) > 1]
    dup_pix = [", ".join(v) for v in by_pix.values() if len(v) > 1]
    r.check(not dup_bytes, "Дубликаты (идентичные файлы) отсутствуют", dup_bytes)
    r.check(not dup_pix, "Дубликаты (идентичные пиксели) отсутствуют", dup_pix)

    # Metadata CSV
    meta_path = samples / "dataset_metadata.csv"
    rows = []
    if meta_path.is_file():
        with meta_path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            cols = set(reader.fieldnames or [])
            rows = list(reader)
        r.check(REQUIRED_COLUMNS <= cols, "dataset_metadata.csv содержит обязательные столбцы",
                [f"нет столбца {c}" for c in sorted(REQUIRED_COLUMNS - cols)])
    else:
        r.check(False, "Файл dataset_metadata.csv существует")

    listed = {row.get("filename", "").replace("\\", "/"): row for row in rows}
    not_listed = sorted(set(actual) - set(listed))
    not_on_disk = sorted(set(listed) - set(actual))
    dup_rows = len(rows) - len(listed)
    r.check(not not_listed and not not_on_disk and dup_rows == 0, f"Метаданные соответствуют файлам ({len(rows)} строк)",
            [f"нет в CSV: {n}" for n in not_listed] + [f"нет файла: {n}" for n in not_on_disk]
            + ([f"повторяющихся строк: {dup_rows}"] if dup_rows else []))

    mismatch, missing_lic, bad_orig = [], [], []
    orig_ids = defaultdict(list)
    for name, row in listed.items():
        a = actual.get(name)
        if a:
            if row.get("class_label") != a["label"]:
                mismatch.append(f"{name}: метка {row.get('class_label')} ≠ папка {a['label']}")
            if str(a["w"]) != row.get("width") or str(a["h"]) != row.get("height"):
                mismatch.append(f"{name}: размеры в CSV {row.get('width')}×{row.get('height')} ≠ {a['w']}×{a['h']}")
            if row.get("file_format", "").upper() != "JPEG":
                mismatch.append(f"{name}: формат в CSV {row.get('file_format')}")
            if row.get("sha256") and row["sha256"] != a["sha"]:
                mismatch.append(f"{name}: SHA-256 не совпадает")
        if not row.get("license", "").strip() or not row.get("dataset_source", "").strip():
            missing_lic.append(name)
        oid = row.get("original_dataset_identifier", "")
        orig_ids[oid].append(name)
        if not ORIGINAL_ID_RE.match(oid):
            bad_orig.append(f"{name}: «{oid}»")
    r.check(not mismatch, "Метки, размеры, формат и хэши в CSV совпадают с файлами", mismatch)
    r.check(not missing_lic, "Для каждого изображения указаны источник и лицензия", missing_lic)
    r.check(not bad_orig, "Исходные идентификаторы имеют обезличенный формат набора данных", bad_orig)
    dup_orig = [f"{k}: {', '.join(v)}" for k, v in orig_ids.items() if len(v) > 1 and k]
    r.check(not dup_orig, "Каждый исходный снимок использован не более одного раза", dup_orig)

    # 10. One image per patient
    patients = defaultdict(list)
    for name, row in listed.items():
        oid = row.get("original_dataset_identifier", "")
        if ORIGINAL_ID_RE.match(oid):
            patients[patient_key(oid)].append(name)
    dup_pat = [f"{k}: {', '.join(v)}" for k, v in patients.items() if len(v) > 1]
    r.check(not dup_pat, "Не более одного снимка на пациента (в том числе между классами)", dup_pat)

    # 9. Age groups
    bad_age = []
    dist = {c: defaultdict(int) for c in CLASSES}
    for name, row in listed.items():
        g, age = row.get("age_group", ""), row.get("age_years", "").strip()
        if g not in AGE_GROUPS:
            bad_age.append(f"{name}: возрастная группа «{g}»")
            continue
        if age:
            if not age.isdigit():
                bad_age.append(f"{name}: возраст «{age}» не является числом")
                continue
            lo, hi = AGE_GROUPS[g]
            if not lo <= int(age) <= hi:
                bad_age.append(f"{name}: возраст {age} не соответствует группе {g}")
        elif not row.get("age_source", "").strip():
            bad_age.append(f"{name}: не указан ни возраст, ни источник сведений о возрасте")
        if row.get("class_label") in dist:
            dist[row["class_label"]][g] += 1
    r.check(not bad_age, "Возрастные группы и возраст указаны корректно", bad_age)
    missing_groups = [f"{c}: нет группы «{AGE_GROUP_RU[g]}»" for c in CLASSES for g in AGE_GROUPS if rows and not dist[c][g]]
    r.check(not missing_groups, "В каждом классе есть дети, подростки и взрослые", missing_groups)

    # 8. Personal data
    pii = []
    for c in CLASSES:
        for p in files[c]:
            for kind, rx in PII_PATTERNS.items():
                if rx.search(_normalise(p.stem)):
                    pii.append(f"имя файла {c}/{p.name}: {kind}")
    # Free-text columns are scanned. original_dataset_identifier is excluded here because it is
    # checked above against a strict whitelist of the dataset's anonymised formats
    # (e.g. "IM-0011-0001-0002", whose digit groups would otherwise look like a phone number).
    skip = {"sha256", "attribution", "license", "dataset_source", "origin", "original_dataset_identifier"}
    scan_cols = [k for k in (rows[0].keys() if rows else []) if k not in skip]
    for row in rows:
        for col in scan_cols:
            for kind, rx in PII_PATTERNS.items():
                if rx.search(_normalise(str(row.get(col, "")))):
                    pii.append(f"CSV {row.get('filename')}, столбец {col}: {kind}")
    r.check(not pii, "Персональные данные в именах файлов и метаданных CSV не обнаружены", pii)
    r.check(not meta_found, "Встроенные метаданные изображений (EXIF/XMP/Photoshop/комментарии) отсутствуют", meta_found)

    # Summary / provenance
    r.lines.append("-" * 72)
    if rows:
        origins = defaultdict(int)
        held = sum(1 for row in rows if row.get("in_model_training_data") == "no")
        for row in rows:
            origins[row.get("origin", "не указано")] += 1
        r.info("Происхождение изображений:")
        for o, n in origins.items():
            r.info(f"  {n:>5} — {o}")
        kg = sum(n for o, n in origins.items() if "кыргызстан" in o.lower() and "не кыргызстан" not in o.lower())
        r.info(f"Изображений из Кыргызстана: {kg}")
        r.info(f"Не использовались при обучении модели: {held}; входили в обучающую выборку: {len(rows) - held}")
        r.info("Возрастные группы:")
        for c in CLASSES:
            r.info(f"  {c:<10} " + ", ".join(f"{AGE_GROUP_RU[g]}: {dist[c][g]}" for g in AGE_GROUPS))
        ages = [int(row["age_years"]) for row in rows if row.get("age_years", "").isdigit()]
        if ages:
            r.info(f"Индивидуальный возраст известен для {len(ages)} снимков: от {min(ages)} до {max(ages)} лет; "
                   f"для остальных {len(rows) - len(ages)} — только возраст когорты")
    r.lines.append("=" * 72)
    r.lines.append("РЕЗУЛЬТАТ: " + ("все проверки пройдены" if r.failed == 0 else f"не пройдено проверок: {r.failed}"))
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, default=BASE / "samples")
    ap.add_argument("--expected-per-class", type=int, default=500)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rep = validate(a.samples, a.expected_per_class)
    print("\n".join(rep.lines))
    return 0 if rep.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
