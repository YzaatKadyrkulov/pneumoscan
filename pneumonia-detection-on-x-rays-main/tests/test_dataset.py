import shutil
from pathlib import Path

import pytest

from scripts import validate_dataset as vd

ROOT = Path(__file__).resolve().parents[1]

SAMPLES = ROOT / "samples"


@pytest.fixture(scope="module")
def has_samples():
    if not (SAMPLES / "dataset_metadata.csv").is_file():
        pytest.skip("демонстрационный набор отсутствует")


def test_real_dataset_passes(has_samples):
    rep = vd.validate(SAMPLES, 500)
    assert rep.failed == 0, "\n".join(rep.lines)


@pytest.fixture
def small_copy(has_samples, tmp_path):
    """Copy of 3+3 images (one child, one teen, one adult per class) with matching metadata."""
    import csv
    dst = tmp_path / "samples"
    rows = list(csv.DictReader((SAMPLES / "dataset_metadata.csv").open(encoding="utf-8")))
    keep = [next(r for r in rows if r["class_label"] == c and r["age_group"] == g)
            for c in ("NORMAL", "PNEUMONIA") for g in ("child", "teen", "adult")]
    for r in keep:
        (dst / r["class_label"]).mkdir(parents=True, exist_ok=True)
        shutil.copy(SAMPLES / r["filename"], dst / r["filename"])
    with (dst / "dataset_metadata.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(keep)
    return dst, keep


def _failed_titles(rep):
    return [l for l in rep.lines if l.startswith("[FAIL]")]


def test_small_valid_copy_passes_with_matching_count(small_copy):
    dst, _ = small_copy
    assert vd.validate(dst, 3).failed == 0


def test_incomplete_dataset_is_not_reported_as_success(small_copy):
    dst, _ = small_copy
    rep = vd.validate(dst, 500)
    assert rep.failed >= 3 and "не пройдено" in rep.lines[-1]


def test_corrupted_file_detected(small_copy):
    dst, keep = small_copy
    p = dst / keep[0]["filename"]
    p.write_bytes(p.read_bytes()[:2000])
    assert any("Повреждённые" in l or "корректными JPEG" in l for l in _failed_titles(vd.validate(dst, 3)))


def test_duplicate_detected(small_copy):
    dst, keep = small_copy
    shutil.copy(dst / keep[0]["filename"], dst / keep[1]["filename"])
    assert any("Дубликаты" in l for l in _failed_titles(vd.validate(dst, 3)))


def test_png_and_bad_name_and_pii_detected(small_copy):
    dst, keep = small_copy
    from PIL import Image
    Image.open(dst / keep[0]["filename"]).save(dst / "NORMAL" / "Ivanov_patient_name_01.03.1990.png")
    fails = _failed_titles(vd.validate(dst, 3))
    assert any("Имена файлов" in l for l in fails)
    assert any("Персональные данные" in l for l in fails)
    assert any("корректными JPEG" in l for l in fails)


def test_stray_file_in_root_detected(small_copy):
    dst, _ = small_copy
    (dst / "notes.txt").write_text("x")
    assert any("Структура" in l for l in _failed_titles(vd.validate(dst, 3)))


def test_age_groups_present_in_both_classes(has_samples):
    import csv
    rows = list(csv.DictReader((SAMPLES / "dataset_metadata.csv").open(encoding="utf-8")))
    for cls in ("NORMAL", "PNEUMONIA"):
        groups = {r["age_group"] for r in rows if r["class_label"] == cls}
        assert groups == {"child", "teen", "adult"}, (cls, groups)
    # The two classes are age-matched: identical counts per age group.
    per = {c: sorted(r["age_group"] for r in rows if r["class_label"] == c) for c in ("NORMAL", "PNEUMONIA")}
    assert per["NORMAL"] == per["PNEUMONIA"]
    # None of the demonstration images was used to train the model.
    assert all(r["in_model_training_data"] == "no" for r in rows)


def test_same_patient_twice_detected(small_copy):
    import csv
    dst, keep = small_copy
    nih = [r for r in keep if r["original_dataset_identifier"].startswith("ChestX-ray14/")]
    if len(nih) < 2:
        pytest.skip("в копии меньше двух снимков NIH")
    a, b = nih[0], nih[1]
    patient = a["original_dataset_identifier"].rsplit("/", 1)[-1].split("_")[0]
    b["original_dataset_identifier"] = f"ChestX-ray14/{patient}_999.png"
    with (dst / "dataset_metadata.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keep[0].keys()))
        w.writeheader()
        w.writerows(keep)
    assert any("одного снимка на пациента" in l for l in _failed_titles(vd.validate(dst, 3)))


def test_inconsistent_age_detected(small_copy):
    import csv
    dst, keep = small_copy
    keep[0]["age_group"], keep[0]["age_years"] = "teen", "40"
    with (dst / "dataset_metadata.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keep[0].keys()))
        w.writeheader()
        w.writerows(keep)
    assert any("Возрастные группы" in l for l in _failed_titles(vd.validate(dst, 3)))
