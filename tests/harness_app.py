"""AppTest entry point: same shell as app.py, start page chosen by PS_TEST_PAGE."""
import os
import sys

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.shell import run  # noqa: E402

run(os.environ.get("PS_TEST_PAGE", "home"))
