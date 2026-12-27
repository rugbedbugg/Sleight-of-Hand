"""Stage the standalone ChipZen chess Docker build context in build/chipzen_chess."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOT_SRC = ROOT / "bots" / "chipzen_chess"
CHESS_PKG = ROOT / "sleight_of_hand" / "chess"
BUILD_DIR = ROOT / "build" / "chipzen_chess"


def stage() -> Path:
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    BUILD_DIR.mkdir(parents=True)

    for name in ("bot.py", "Dockerfile", ".dockerignore", "requirements.txt"):
        shutil.copy2(BOT_SRC / name, BUILD_DIR / name)
    shutil.copy2(ROOT / "LICENSE", BUILD_DIR / "LICENSE")

    pkg_root = BUILD_DIR / "sleight_of_hand"
    pkg_root.mkdir(parents=True)
    (pkg_root / "__init__.py").write_text(
        '"""Sleight of Hand chess runtime package."""\n'
    )
    shutil.copytree(
        CHESS_PKG,
        pkg_root / "chess",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    return BUILD_DIR


if __name__ == "__main__":
    print(stage())
