"""Read-only access to the demonstration sample set (samples/ + dataset_metadata.csv)."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

import config

METADATA_FIELDS = [
    "filename", "class_label", "age_group", "age_years", "age_source", "view_position",
    "source_finding_labels", "dataset_source", "origin", "original_dataset_identifier",
    "original_split", "in_model_training_data", "processing", "license", "attribution",
    "width", "height", "file_format", "file_size_bytes", "sha256",
]


@dataclass(frozen=True)
class SampleItem:
    filename: str            # relative, forward slashes: "NORMAL/normal_001.jpg"
    label: str
    source_dataset: str
    origin: str
    original_id: str
    original_split: str
    in_training: str
    license: str
    attribution: str
    width: int
    height: int
    size_bytes: int

    @property
    def path(self) -> Path:
        # Path parts are joined explicitly → works with Windows separators.
        return config.SAMPLES_DIR.joinpath(*self.filename.split("/"))

    @property
    def name(self) -> str:
        return self.filename.rsplit("/", 1)[-1]

    def as_meta(self) -> dict:
        return {"label": self.label, "source_dataset": self.source_dataset, "original_id": self.original_id,
                "license": self.license, "origin": self.origin, "in_training": self.in_training}


def load_samples(metadata: Path | None = None) -> list[SampleItem]:
    metadata = Path(metadata or config.SAMPLES_METADATA)
    if not metadata.is_file():
        return []
    items = []
    with metadata.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            try:
                items.append(SampleItem(
                    r["filename"].replace("\\", "/"), r["class_label"], r["dataset_source"], r.get("origin", ""),
                    r.get("original_dataset_identifier", ""), r.get("original_split", ""),
                    r.get("in_model_training_data", ""), r.get("license", ""), r.get("attribution", ""),
                    int(r["width"]), int(r["height"]), int(r.get("file_size_bytes") or 0),
                ))
            except (KeyError, ValueError):
                continue  # malformed row — reported by scripts/validate_dataset.py
    return items


def counts(items: list[SampleItem]) -> dict[str, int]:
    out = {c: 0 for c in config.SAMPLE_CLASSES}
    for it in items:
        out[it.label] = out.get(it.label, 0) + 1
    return out


def safe_sample_path(rel: str) -> Path | None:
    """Resolve a sample path and make sure it stays inside samples/."""
    base = config.SAMPLES_DIR.resolve()
    p = base.joinpath(*rel.replace("\\", "/").split("/")).resolve()
    try:
        p.relative_to(base)
    except ValueError:
        return None
    return p if p.is_file() else None


def thumbnail_bytes(path: Path, box: tuple[int, int] = (320, 260)) -> bytes:
    """Letterboxed grayscale thumbnail with a fixed frame, so gallery rows align."""
    with Image.open(path) as im:
        im = im.convert("L")
        im.thumbnail(box, Image.Resampling.LANCZOS)
        canvas = Image.new("L", box, 22)
        canvas.paste(im, ((box[0] - im.width) // 2, (box[1] - im.height) // 2))
        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=82)
    return buf.getvalue()
