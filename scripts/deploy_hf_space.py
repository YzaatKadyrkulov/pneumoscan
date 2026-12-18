"""Publish ПневмоСкан to a Hugging Face Space (Docker SDK, free CPU hardware).

Usage (once: ``pip install huggingface_hub`` and ``hf auth login`` with a *Write* token):
    python scripts/deploy_hf_space.py --space <user>/pneumoscan

The token is read from the local Hugging Face login (~/.cache/huggingface/token) or the
HF_TOKEN environment variable; it is never stored in the project. Uploaded: the code, the
trained model, the demonstration samples and the bundled fonts. Never uploaded: data/
(database, reports, previews), .env / secrets, virtual environments, tests, caches.

The Space runs the Dockerfile in public mode (PNEUMO_PUBLIC_MODE=1): visitors' uploads,
reports and history are kept only in memory of their own browser session.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

IGNORE = [
    "data/**", "*.db", "*.db-wal", "*.db-shm", ".env", ".streamlit/secrets.toml",
    ".venv/**", "venv/**", "**/__pycache__/**", "*.pyc", ".pytest_cache/**", ".ipynb_checkpoints/**",
    ".idea/**", ".vscode/**", ".git/**", "tests/**", "notebooks/**", "*.zip",
    "README.md",  # replaced by the Space card below (same text + Space settings)
]

SPACE_HEADER = """---
title: ПневмоСкан
emoji: 🩻
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Учебная система анализа рентгенограмм грудной клетки (ИИ)
---

> Публичная демо-версия. Загруженные снимки, отчёты и история хранятся только в памяти вашей
> вкладки браузера и не записываются на сервер. Не загружайте снимки с персональными данными.

"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", required=True, help="идентификатор Space: <пользователь>/<имя>")
    ap.add_argument("--private", action="store_true", help="создать приватный Space")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("Установите huggingface_hub: pip install huggingface_hub")
        return 1

    api = HfApi()
    user = api.whoami()["name"]
    print(f"Вход выполнен как: {user}")
    api.create_repo(a.space, repo_type="space", space_sdk="docker", private=a.private, exist_ok=True)
    card = SPACE_HEADER + (BASE / "README.md").read_text(encoding="utf-8")
    api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md",
                    repo_id=a.space, repo_type="space", commit_message="Space card")
    api.upload_folder(folder_path=str(BASE), repo_id=a.space, repo_type="space",
                      ignore_patterns=IGNORE, commit_message="Deploy ПневмоСкан")
    owner, name = a.space.split("/", 1)
    print(f"Space: https://huggingface.co/spaces/{a.space}")
    print(f"Приложение: https://{owner.lower()}-{name.lower().replace('_', '-')}.hf.space")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
