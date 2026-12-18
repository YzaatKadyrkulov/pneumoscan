"""Build the balanced, age-diverse demonstration set samples/ (500 NORMAL + 500 PNEUMONIA).

Usage:
    python scripts/build_sample_dataset.py --kermany <path>/chest_xray \\
        --nih-csv <path>/Data_Entry_2017.csv --nih-images <dir> [--download] [--out samples]

Sources (both public, both permit redistribution):
* NIH ChestX-ray14 — Wang X. et al., CVPR 2017; NIH Clinical Center (Bethesda, USA).
  Public-domain release (Kaggle mirror nih-chest-xrays/data, licence CC0). Every image
  has a per-image patient age in Data_Entry_2017.csv. Labels were text-mined from
  radiology reports (NLP, estimated >90 % accurate) — they are NOT confirmed diagnoses.
  --download fetches only the selected files, one by one, from the public Kaggle API;
  nothing is scraped and no access restriction is bypassed.
* Chest X-Ray Images (Pneumonia) — Kermany D. et al., Cell 2018; Guangzhou Women and
  Children's Medical Center (China). CC BY 4.0. Paediatric patients aged 1–5 years; the
  age is known only for the cohort, not per image. Only the held-out test/val folders
  are used, so none of these images was used to train the model.
No image is from Kyrgyzstan; no image is synthetic.

Composition per class (the two classes are age-matched):
* child 1–12 — every NIH patient of that age with a "Pneumonia" label, the same number of
  NIH "No Finding" patients of the same ages, the rest from Kermany (1–5 years);
* teen 13–17 — every NIH patient of that age with a "Pneumonia" label (only ~35 exist in the
  whole public dataset) and the same number of NIH "No Finding" patients of the same ages;
* adult 18–89 — NIH, spread evenly over the age decades 18–29 … 80–89, normals matched to
  the pneumonia ages decade by decade. Ages above 89 are excluded (re-identification risk).

Duplicate prevention: one image per patient in the whole set (a patient never appears in
both classes), NIH NORMAL patients never had a Pneumonia label in any image, plus a
decoded-pixel hash check across all selected images.

Processing: NIH PNGs are converted to 8-bit grayscale JPEG (quality 95), with no other change.
Kermany JPEGs are copied byte-for-byte except for the lossless removal of the APP1/APP13/COM
segments (image-editing history, no patient data).

This script does NOT train or retrain the model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import random
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:  # allow "python scripts/build_sample_dataset.py"
    sys.path.insert(0, str(BASE))

from utils.samples import METADATA_FIELDS  # noqa: E402

PER_CLASS = 500
CHILD_TOTAL = 200          # per class: NIH children + Kermany children
ADULT_BANDS = [(18, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 79), (80, 89)]
JPEG_QUALITY = 95

NIH = {
    "source": "NIH ChestX-ray14 (Wang et al., CVPR 2017) — копия Kaggle nih-chest-xrays/data",
    "origin": "Международный набор: NIH Clinical Center, Бетесда, США (не Кыргызстан)",
    "license": "CC0 1.0 / общественное достояние (NIH Clinical Center: использование без ограничений)",
    "attribution": ("Wang X., Peng Y., Lu L., Lu Z., Bagheri M., Summers R.M. ChestX-ray8: Hospital-scale Chest X-ray "
                    "Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax "
                    "Diseases. IEEE CVPR 2017. NIH Clinical Center."),
    "age_source": "индивидуальный возраст из Data_Entry_2017.csv (поле Patient Age)",
    "processing": "PNG → JPEG (оттенки серого, качество 95), иных изменений нет",
}
KERMANY = {
    "source": ("Chest X-Ray Images (Pneumonia), Kermany et al. 2018 — Mendeley Data rscbjbr9sj v2 "
               "(копия Kaggle paultimothymooney/chest-xray-pneumonia)"),
    "origin": "Международный набор: Guangzhou Women and Children's Medical Center, Китай (не Кыргызстан)",
    "license": "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)",
    "attribution": ("Kermany D., Zhang K., Goldbaum M. Labeled Optical Coherence Tomography (OCT) and Chest X-Ray "
                    "Images for Classification. Mendeley Data, v2, 2018. doi:10.17632/rscbjbr9sj.2"),
    "age_source": "возраст известен только для когорты: 1–5 лет (описание набора Kermany et al.)",
    "processing": "без перекодирования; удалены только служебные сегменты APP1/APP13/COM",
}
KAGGLE_FILE_URL = "https://www.kaggle.com/api/v1/datasets/download/nih-chest-xrays/data/{}"
NIH_FOLDER_SIZES = [4999] + [10000] * 10 + [7121]  # images_001 … images_012, files sorted by name


def age_group(age: int) -> str:
    return "child" if age <= 12 else "teen" if age <= 17 else "adult"


# --------------------------------------------------------------------------- NIH selection
def load_nih(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    order = sorted(r["Image Index"] for r in rows)
    folder, k = {}, 0
    for i, size in enumerate(NIH_FOLDER_SIZES, start=1):
        for name in order[k:k + size]:
            folder[name] = f"images_{i:03d}"
        k += size
    out = []
    for r in rows:
        try:
            age = int(r["Patient Age"])
        except ValueError:
            continue
        labels = r["Finding Labels"].split("|")
        out.append({"image": r["Image Index"], "patient": r["Patient ID"], "age": age, "labels": labels,
                    "followup": int(r["Follow-up #"]), "view": r["View Position"], "folder": folder[r["Image Index"]]})
    return out


def select_nih(rows: list[dict], rng: random.Random) -> dict[str, list[dict]]:
    """One image per patient; NORMAL age-matched to PNEUMONIA year-by-year (child/teen) or by decade (adult)."""
    ever_pneumonia = {r["patient"] for r in rows if "Pneumonia" in r["labels"]}
    in_range = [r for r in rows if 1 <= r["age"] <= 89]

    # PNEUMONIA: per patient prefer the image labelled only "Pneumonia", then fewest co-labels, then earliest.
    pn_by_patient = defaultdict(list)
    for r in in_range:
        if "Pneumonia" in r["labels"]:
            pn_by_patient[r["patient"]].append(r)
    pn_pick = {p: min(v, key=lambda r: (len(r["labels"]), r["followup"])) for p, v in pn_by_patient.items()}

    # NORMAL pool: "No Finding" images of patients who never had a Pneumonia label; one random image per patient.
    nf_by_patient = defaultdict(list)
    for r in in_range:
        if r["labels"] == ["No Finding"] and r["patient"] not in ever_pneumonia:
            nf_by_patient[r["patient"]].append(r)
    nf_pick = {p: rng.choice(sorted(v, key=lambda r: r["image"])) for p, v in sorted(nf_by_patient.items())}

    pn = sorted(pn_pick.values(), key=lambda r: r["image"])
    nf = sorted(nf_pick.values(), key=lambda r: r["image"])
    rng.shuffle(nf)

    pn_child = [r for r in pn if r["age"] <= 12]
    pn_teen = [r for r in pn if 13 <= r["age"] <= 17]
    n_adult = PER_CLASS - CHILD_TOTAL - len(pn_teen)

    # Adults: spread evenly over the decades; shortfalls are redistributed to the other decades.
    by_band = {b: [r for r in pn if b[0] <= r["age"] <= b[1]] for b in ADULT_BANDS}
    for v in by_band.values():
        rng.shuffle(v)
    quota = {b: 0 for b in ADULT_BANDS}
    left = n_adult
    while left:
        open_bands = [b for b in ADULT_BANDS if quota[b] < len(by_band[b])]
        if not open_bands:
            raise SystemExit("Недостаточно взрослых снимков с пневмонией в NIH ChestX-ray14.")
        for b in open_bands:
            if left == 0:
                break
            quota[b] += 1
            left -= 1
    pn_adult = [r for b in ADULT_BANDS for r in by_band[b][:quota[b]]]

    # Age-matched NORMAL selection.
    used = set()

    def match(targets: list[dict], key) -> list[dict]:
        out = []
        for t in targets:
            cand = next((r for r in nf if r["patient"] not in used and key(r) == key(t)), None)
            if cand is None:  # nearest available age within the same age group
                cand = min((r for r in nf if r["patient"] not in used and age_group(r["age"]) == age_group(t["age"])),
                           key=lambda r: abs(r["age"] - t["age"]))
            used.add(cand["patient"])
            out.append(cand)
        return out

    band_of = lambda r: next((b for b in ADULT_BANDS if b[0] <= r["age"] <= b[1]), None)  # noqa: E731
    return {
        "PNEUMONIA": pn_child + pn_teen + pn_adult,
        "NORMAL": match(pn_child, lambda r: r["age"]) + match(pn_teen, lambda r: r["age"]) + match(pn_adult, band_of),
    }


def download_nih(items: list[dict], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    todo = [r for r in items if not (dest / r["image"]).is_file()]
    for n, r in enumerate(todo, start=1):
        url = KAGGLE_FILE_URL.format(f"{r['folder']}%2Fimages%2F{r['image']}")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as resp:
                    data = resp.read()
                break
            except (urllib.error.URLError, TimeoutError):
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        if data[:2] == b"PK":  # the API may wrap a single file in a zip
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                data = z.read(z.namelist()[0])
        if not data.startswith(b"\x89PNG"):
            raise SystemExit(f"Получен не PNG-файл для {r['image']}")
        (dest / r["image"]).write_bytes(data)
        if n % 50 == 0 or n == len(todo):
            print(f"  загружено {n}/{len(todo)}", flush=True)


# --------------------------------------------------------------------------- Kermany selection
def kermany_patient(name: str) -> str:
    m = re.match(r"^(person\d+)_", name) or re.match(r"^((?:NORMAL2-)?IM-\d{4})-", name)
    return m.group(1) if m else name


def select_kermany(root: Path, cls: str, n: int, rng: random.Random) -> list[Path]:
    """One image per patient; pixel-identical copies (present in the source dataset) are skipped."""
    files = sorted(p for s in ("test", "val") for p in (root / s / cls).glob("*.jp*g"))
    rng.shuffle(files)
    seen, pixels, out = set(), set(), []
    for p in files:
        if len(out) == n:
            break
        pid = kermany_patient(p.name)
        if pid in seen:
            continue
        key = pixel_key(p.read_bytes())
        if key in pixels:
            continue
        seen.add(pid)
        pixels.add(key)
        out.append(p)
    if len(out) < n:
        raise SystemExit(f"Kermany {cls}: недостаточно отложенных снимков ({len(out)} < {n}).")
    return out[:n]


# --------------------------------------------------------------------------- helpers
_DROP_MARKERS = {0xE1, 0xED, 0xFE}  # APP1 (EXIF/XMP), APP13 (Photoshop IRB), COM


def strip_jpeg_metadata(data: bytes) -> bytes:
    """Remove APP1/APP13/COM segments before the scan; image data stays byte-identical."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    out, i = bytearray(b"\xff\xd8"), 2
    while i < len(data):
        if data[i] != 0xFF:
            raise ValueError("corrupt JPEG marker stream")
        marker = data[i + 1]
        if marker == 0xDA:  # start of scan: copy the rest untouched
            out += data[i:]
            return bytes(out)
        seg_len = int.from_bytes(data[i + 2:i + 4], "big")
        if marker not in _DROP_MARKERS:
            out += data[i:i + 2 + seg_len]
        i += 2 + seg_len
    raise ValueError("JPEG without scan data")


def png_to_jpeg(path: Path) -> bytes:
    with Image.open(path) as im:
        im = im.convert("L")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return buf.getvalue()


def pixel_key(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as im:
        arr = np.asarray(im.convert("L"))
    return hashlib.sha256(arr.tobytes() + str(arr.shape).encode()).hexdigest()


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kermany", type=Path, required=True, help="папка chest_xray с подпапками train/val/test")
    ap.add_argument("--nih-csv", type=Path, required=True, help="Data_Entry_2017.csv из NIH ChestX-ray14")
    ap.add_argument("--nih-images", type=Path, required=True, help="папка с PNG-файлами NIH (плоская)")
    ap.add_argument("--download", action="store_true", help="загрузить недостающие выбранные PNG через Kaggle API")
    ap.add_argument("--out", type=Path, default=BASE / "samples")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(a.seed)

    nih_sel = select_nih(load_nih(a.nih_csv), rng)
    all_nih = nih_sel["PNEUMONIA"] + nih_sel["NORMAL"]
    missing = [r for r in all_nih if not (a.nih_images / r["image"]).is_file()]
    if missing and not a.download:
        print(f"Не хватает {len(missing)} PNG NIH в {a.nih_images}; запустите с --download.")
        return 1
    if missing:
        print(f"Загрузка {len(missing)} снимков NIH…", flush=True)
        download_nih(missing, a.nih_images)

    # Build into a staging folder; the existing samples/ is replaced only after everything succeeded.
    stage = a.out.with_name(a.out.name + ".new")
    if stage.exists():
        shutil.rmtree(stage)
    rows, seen_pixels, seen_patients = [], {}, set()
    for cls in ("NORMAL", "PNEUMONIA"):
        n_child_nih = sum(1 for r in nih_sel[cls] if r["age"] <= 12)
        kerm = select_kermany(a.kermany, cls, CHILD_TOTAL - n_child_nih, rng)
        entries = []
        for r in nih_sel[cls]:
            data = png_to_jpeg(a.nih_images / r["image"])
            entries.append((data, {
                "age_group": age_group(r["age"]), "age_years": str(r["age"]), "age_source": NIH["age_source"],
                "view_position": r["view"], "source_finding_labels": "|".join(r["labels"]),
                "dataset_source": NIH["source"], "origin": NIH["origin"],
                "original_dataset_identifier": f"ChestX-ray14/{r['image']}", "original_split": "—",
                "in_model_training_data": "no", "processing": NIH["processing"],
                "license": NIH["license"], "attribution": NIH["attribution"],
            }, f"NIH-{r['patient']}"))
        for p in kerm:
            split = p.parent.parent.name
            entries.append((strip_jpeg_metadata(p.read_bytes()), {
                "age_group": "child", "age_years": "", "age_source": KERMANY["age_source"],
                "view_position": "", "source_finding_labels": cls,
                "dataset_source": KERMANY["source"], "origin": KERMANY["origin"],
                "original_dataset_identifier": f"{split}/{cls}/{p.name}", "original_split": split,
                "in_model_training_data": "no", "processing": KERMANY["processing"],
                "license": KERMANY["license"], "attribution": KERMANY["attribution"],
            }, f"KERMANY-{kermany_patient(p.name)}"))
        if len(entries) != PER_CLASS:
            raise SystemExit(f"{cls}: собрано {len(entries)} вместо {PER_CLASS}")
        rng.shuffle(entries)

        dst_dir = stage / cls
        dst_dir.mkdir(parents=True)
        for i, (data, meta, patient) in enumerate(entries, start=1):
            if patient in seen_patients:
                raise SystemExit(f"Повтор пациента: {patient}")
            seen_patients.add(patient)
            key = pixel_key(data)
            if key in seen_pixels:
                raise SystemExit(f"Дубликат пикселей: {meta['original_dataset_identifier']} = {seen_pixels[key]}")
            seen_pixels[key] = meta["original_dataset_identifier"]
            dst = dst_dir / f"{cls.lower()}_{i:03d}.jpg"
            dst.write_bytes(data)
            with Image.open(dst) as im:
                w, h, fmt = im.width, im.height, im.format
            rows.append({"filename": f"{cls}/{dst.name}", "class_label": cls, **meta, "width": w, "height": h,
                         "file_format": fmt, "file_size_bytes": len(data),
                         "sha256": hashlib.sha256(data).hexdigest()})
        groups = defaultdict(int)
        for row in rows:
            if row["class_label"] == cls:
                groups[row["age_group"]] += 1
        print(f"{cls}: {PER_CLASS} снимков — дети {groups['child']} (из них Kermany {len(kerm)}), "
              f"подростки {groups['teen']}, взрослые {groups['adult']}")

    with (stage / "dataset_metadata.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METADATA_FIELDS)
        w.writeheader()
        w.writerows(rows)

    # Swap: remove the previous set only now that the new one is complete.
    if a.out.exists():
        shutil.rmtree(a.out)
    stage.rename(a.out)
    print(f"Готово: {a.out} ({len(rows)} снимков, метаданные dataset_metadata.csv)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
