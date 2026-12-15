"""Win32 physical-pixel <-> Qt logical-pixel helpers and click-through window flags."""

from __future__ import annotations

import ctypes

from PySide6.QtCore import QPoint, QRect
from PySide6.QtGui import QGuiApplication, QScreen
from PySide6.QtWidgets import QWidget

from src.core.models import Rect

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011


def apply_win32_click_through(widget: QWidget) -> None:
    """Make Qt overlay click-through, non-activating, and 100% invisible to screen capture."""
    try:
        hwnd = int(widget.winId())
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        # Critical: exclude overlay from BitBlt/mss capture so debug boxes & tooltips NEVER corrupt recognition!
        user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
    except Exception:
        pass


def _screen_phys_rect(screen: QScreen) -> tuple[int, int, int, int, float]:
    geo = screen.geometry()
    dpr = float(screen.devicePixelRatio()) or 1.0
    # On Windows Per-Monitor DPI Aware V2, QScreen top-left is in native virtual coords scaled by dpr
    px = int(round(geo.x() * dpr))
    py = int(round(geo.y() * dpr))
    pw = int(round(geo.width() * dpr))
    ph = int(round(geo.height() * dpr))
    return px, py, pw, ph, dpr


def find_screen_for_phys(px: int, py: int) -> tuple[QScreen, float]:
    screens = QGuiApplication.screens()
    for sc in screens:
        sx, sy, sw, sh, dpr = _screen_phys_rect(sc)
        if sx <= px < sx + sw and sy <= py < sy + sh:
            return sc, dpr
    primary = QGuiApplication.primaryScreen()
    return primary, float(primary.devicePixelRatio()) or 1.0


def phys_point_to_qt(px: int, py: int) -> QPoint:
    sc, dpr = find_screen_for_phys(px, py)
    sx, sy, _, _, _ = _screen_phys_rect(sc)
    geo = sc.geometry()
    lx = geo.x() + int(round((px - sx) / dpr))
    ly = geo.y() + int(round((py - sy) / dpr))
    return QPoint(lx, ly)


def phys_rect_to_qt(rect: Rect) -> QRect:
    tl = phys_point_to_qt(rect.x, rect.y)
    br = phys_point_to_qt(rect.x2, rect.y2)
    return QRect(tl, br)


def qt_rect_to_phys(qrect: QRect) -> Rect:
    center = qrect.center()
    sc = QGuiApplication.screenAt(center) or QGuiApplication.primaryScreen()
    dpr = float(sc.devicePixelRatio()) or 1.0
    geo = sc.geometry()
    sx, sy, _, _, _ = _screen_phys_rect(sc)
    px = sx + int(round((qrect.x() - geo.x()) * dpr))
    py = sy + int(round((qrect.y() - geo.y()) * dpr))
    pw = max(1, int(round(qrect.width() * dpr)))
    ph = max(1, int(round(qrect.height() * dpr)))
    return Rect(px, py, pw, ph)
