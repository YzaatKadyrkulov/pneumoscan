"""Test configuration: isolate all storage in a temporary directory."""
import os
import sys
import tempfile
from pathlib import Path

# Must happen before `config` is imported anywhere.
_TMP = tempfile.mkdtemp(prefix="pneumoscan_test_")
os.environ["PNEUMO_DATA_DIR"] = _TMP
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import io  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

import config  # noqa: E402,F401  (loaded after PNEUMO_DATA_DIR is set)


def _sample(label: str, held_out: bool = True):
    from utils.samples import load_samples

    for it in load_samples():
        if it.label == label and (it.in_training == "no") == held_out:
            return it
    pytest.skip("демонстрационный набор отсутствует")


@pytest.fixture(scope="session")
def normal_sample():
    return _sample("NORMAL")


@pytest.fixture(scope="session")
def pneumonia_sample():
    return _sample("PNEUMONIA")


@pytest.fixture
def jpeg_bytes():
    def make(size=(600, 500), mode="L", value=None, quality=90):
        rng = np.random.default_rng(0)
        if value is None:
            arr = rng.integers(0, 255, (size[1], size[0]), dtype=np.uint8)
        else:
            arr = np.full((size[1], size[0]), value, dtype=np.uint8)
        im = Image.fromarray(arr, "L").convert(mode)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()
    return make


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path
