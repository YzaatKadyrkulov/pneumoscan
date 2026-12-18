"""ПневмоСкан — исследовательская система анализа рентгеновских снимков.

Запуск:  streamlit run app.py

This file only starts the application shell (components/shell.py).
ML logic lives in core/, storage in database/, PDF reports in reports/,
and every page of the interface in components/.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# oneDNN kernels were ~150x slower on the test CPU (4.6 s vs 0.03 s per image) while
# giving identical results; they are disabled by default. Set TF_ENABLE_ONEDNN_OPTS=1 to re-enable.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from components.shell import run  # noqa: E402

run()
