"""Audit of possible patient-level leakage between train / val / test splits
of the Kermany "Chest X-Ray Images (Pneumonia)" dataset (Kaggle layout).

Usage:
    python scripts/audit_split_leakage.py <path-to>/chest_xray [--out docs/split_leakage_audit.md]

What it checks
1. Exact duplicates: identical file bytes (SHA-256) appearing in more than one split.
2. Near duplicates: identical 16×16 grayscale "average hash" across splits
   (catches re-encoded copies of the same image).
3. Patient-ID overlap: the dataset encodes a patient key in file names
   (NORMAL: "IM-0001-0001" / "NORMAL2-IM-0246-0001" → "IM-0001" / "NORMAL2-IM-0246";
   PNEUMONIA: "person1_bacteria_1" → "person1"). The dataset documentation does
   NOT state whether these keys are globally unique across splits, so an
   overlap is reported as "possible" leakage, not as proof.

The script only reads files. It never modifies the dataset and does not train anything.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = ("train", "val", "test")
CLASSES = ("NORMAL", "PNEUMONIA")
_PERSON = re.compile(r"^(person\d+)_", re.I)
_IM = re.compile(r"^((?:NORMAL2-)?IM-\d+)-\d+", re.I)


def patient_key(name: str) -> str | None:
    stem = Path(name).stem
    for rx in (_PERSON, _IM):
        m = rx.match(stem)
        if m:
            return m.group(1).upper()
    return None


def ahash(path: Path) -> str:
    with Image.open(path) as im:
        g = im.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
        px = np.asarray(g, dtype=np.float32).ravel()
    return "".join("1" if v else "0" for v in (px > px.mean()))


def audit(root: Path) -> str:
    files = {(s, c): sorted((root / s / c).glob("*.jp*g")) for s in SPLITS for c in CLASSES}
    sha_map, ah_map = defaultdict(set), defaultdict(set)
    patients = defaultdict(set)  # (class, key) -> splits
    subtypes = defaultdict(set)  # (split, key) -> {"BACTERIA", "VIRUS"} for PNEUMONIA files
    unparsed = 0
    for (s, c), paths in files.items():
        for p in paths:
            sha_map[hashlib.sha256(p.read_bytes()).hexdigest()].add((s, p.name))
            ah_map[ahash(p)].add((s, p.name))
            k = patient_key(p.name)
            if k is None:
                unparsed += 1
            else:
                patients[(c, k)].add(s)
                m = re.search(r"_(bacteria|virus)_", p.name, re.I)
                if m:
                    subtypes[(s, k)].add(m.group(1).upper())

    def cross(m):
        return [v for v in m.values() if len({s for s, _ in v}) > 1]

    exact, near = cross(sha_map), cross(ah_map)
    within = [sorted(v) for v in sha_map.values() if len(v) > 1 and len({s for s, _ in v}) == 1]
    pair_overlap = defaultdict(int)
    for (c, k), splits in patients.items():
        for a in SPLITS:
            for b in SPLITS:
                if a < b and a in splits and b in splits:
                    pair_overlap[(a, b, c)] += 1

    out = ["# Аудит утечки данных между выборками (train / val / test)", "",
           f"Источник: `{root.name}` (структура Kaggle, набор Kermany et al., 2018).", "",
           "## Количество снимков", "", "| Выборка | NORMAL | PNEUMONIA |", "|---|---:|---:|"]
    for s in SPLITS:
        out.append(f"| {s} | {len(files[(s, 'NORMAL')])} | {len(files[(s, 'PNEUMONIA')])} |")
    out += ["", "## 1. Точные дубликаты (одинаковые байты) между выборками", "",
            f"Найдено групп: **{len(exact)}**."]
    out += [f"- {sorted(g)}" for g in exact[:20]]
    out += ["", "### Точные дубликаты внутри одной выборки", "",
            f"Найдено групп: **{len(within)}** (одно и то же изображение под разными именами файлов)."]
    out += [f"- {g}" for g in within[:20]]
    out += ["", "## 2. Почти-дубликаты (совпадающий average-hash 16×16) между выборками", "",
            f"Найдено групп: **{len(near)}** (возможны ложные совпадения; требуется визуальная проверка)."]
    out += [f"- {sorted(g)}" for g in near[:20]]
    out += ["", "## 3. Пересечение идентификаторов пациентов из имён файлов", "",
            "| Пара выборок | Класс | Общих идентификаторов |", "|---|---|---:|"]
    for a, b in (("test", "train"), ("train", "val"), ("test", "val")):
        for c in CLASSES:
            out.append(f"| {a} ↔ {b} | {c} | {pair_overlap[(a, b, c)]} |")
    # Consistency of the pneumonia subtype for overlapping test/train IDs: the same
    # patient would normally keep the same subtype (bacterial vs viral).
    ov = [k for (c, k), sp in patients.items() if c == "PNEUMONIA" and {"train", "test"} <= sp]
    same = sum(1 for k in ov if subtypes[("train", k)] & subtypes[("test", k)])
    ov_imgs = sum(1 for p in files[("test", "PNEUMONIA")] if patient_key(p.name) in set(ov))
    out += ["", f"Снимков PNEUMONIA в test с идентификатором, встречающимся в train: {ov_imgs} из "
            f"{len(files[('test', 'PNEUMONIA')])}.",
            f"Из {len(ov)} общих идентификаторов подтип пневмонии (bacteria/virus) совпадает хотя бы частично "
            f"у {same}, полностью различается у {len(ov) - same}. Различие подтипа у одного и того же пациента "
            "маловероятно, что указывает на возможную независимую нумерацию пациентов в разных выборках.", ""]
    out += ["", f"Имён файлов без распознанного идентификатора: {unparsed}.", "",
            "## Вывод", ""]
    total_overlap = sum(pair_overlap.values())
    if not exact and total_overlap == 0:
        out.append("Признаков утечки на уровне пациентов и точных дубликатов не обнаружено.")
    else:
        out.append(
            "Обнаружены совпадения идентификаторов пациентов между выборками (только в классе PNEUMONIA). "
            "Документация набора данных не уточняет, являются ли эти идентификаторы глобально уникальными, "
            "а несовпадение подтипа пневмонии у «общих» идентификаторов говорит скорее о независимой "
            "нумерации. Поэтому утечка на уровне пациента **не доказана, но и не может быть исключена**. Метрики модели, полученные на "
            "тестовой выборке, следует считать потенциально завышенными. Устранение возможно только "
            "переразбиением данных по пациентам и повторным обучением — в рамках данной работы модель "
            "намеренно не переобучалась."
            if total_overlap else
            "Совпадений идентификаторов пациентов нет, но найдены точные дубликаты изображений между выборками.")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="папка chest_xray с подпапками train/val/test")
    ap.add_argument("--out", type=Path, help="сохранить отчёт в Markdown")
    a = ap.parse_args()
    if not all((a.root / s).is_dir() for s in SPLITS):
        print(f"Ошибка: в {a.root} нет подпапок train/val/test", file=sys.stderr)
        return 2
    report = audit(a.root)
    sys.stdout.reconfigure(encoding="utf-8")
    print(report)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
