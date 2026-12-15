"""Build a standalone Windows .exe using PyInstaller."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onefile",
        "--name",
        "观赛百科助手",
        "--icon",
        str(root / "assets" / "app_icon.ico"),
        "--add-data",
        f"{root / 'assets'};assets",
        # Include ALL Windows Native WinRT OCR bindings & native .pyd extensions
        "--collect-all",
        "winrt",
        "--hidden-import",
        "winrt._winrt",
        "--hidden-import",
        "winrt.runtime",
        "--hidden-import",
        "winrt.system",
        "--hidden-import",
        "winrt.windows.media.ocr",
        "--hidden-import",
        "winrt.windows.globalization",
        "--hidden-import",
        "winrt.windows.graphics.imaging",
        "--hidden-import",
        "winrt.windows.storage.streams",
        "--hidden-import",
        "winrt.windows.foundation",
        "--hidden-import",
        "winrt.windows.foundation.collections",
        # Exclude unused heavy Qt modules to keep .exe compact
        "--exclude-module",
        "PySide6.QtWebEngineCore",
        "--exclude-module",
        "PySide6.QtWebEngineWidgets",
        "--exclude-module",
        "PySide6.QtWebEngineQuick",
        "--exclude-module",
        "PySide6.QtPdf",
        "--exclude-module",
        "PySide6.QtPdfWidgets",
        "--exclude-module",
        "PySide6.Qt3DCore",
        "--exclude-module",
        "PySide6.Qt3DRender",
        "--exclude-module",
        "PySide6.QtMultimedia",
        "--exclude-module",
        "PySide6.QtQuick",
        "--exclude-module",
        "PySide6.QtQml",
        str(root / "main.py"),
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(root))


if __name__ == "__main__":
    raise SystemExit(main())
