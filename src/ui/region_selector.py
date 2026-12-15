"""Fullscreen drag-to-select overlay for binding the exact video player viewport."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

from src.core.models import Rect
from src.ui.dpi_utils import qt_rect_to_phys


class RegionSelectorOverlay(QWidget):
    """Drag a rectangle over any browser/video player to lock the exact 16:9 game viewport."""

    region_selected = Signal(object)  # Rect in physical pixels
    cancelled = Signal()

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._origin = QPoint()
        self._current = QPoint()
        self._dragging = False

    def start_selection(self) -> None:
        # Span the entire virtual desktop across all monitors
        union = QRect()
        for sc in QGuiApplication.screens():
            union = union.united(sc.geometry())
        self.setGeometry(union)
        self._dragging = False
        self._origin = QPoint()
        self._current = QPoint()
        self.show()
        self.raise_()
        self.activateWindow()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.RightButton:
            self.hide()
            self.cancelled.emit()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self._dragging = True
            self.update()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._dragging:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            local_rect = QRect(self._origin, self._current).normalized()
            self.hide()
            if local_rect.width() >= 200 and local_rect.height() >= 120:
                global_rect = QRect(self.mapToGlobal(local_rect.topLeft()), local_rect.size())
                phys: Rect = qt_rect_to_phys(global_rect)
                self.region_selected.emit(phys)
            else:
                self.cancelled.emit()

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            self.cancelled.emit()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(8, 12, 20, 115))

        # Top hint banner
        hint = "按住鼠标左键框选【DOTA 2 视频画面区域】（不含弹幕栏与黑边）  |  右键或 Esc 取消"
        painter.setPen(QColor(246, 227, 186))
        painter.drawText(self.rect().adjusted(0, 24, 0, 0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, hint)

        if self._dragging:
            sel = QRect(self._origin, self._current).normalized()
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(sel, Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

            pen = QPen(QColor(216, 168, 90), 2)
            painter.setPen(pen)
            painter.drawRect(sel)

            ratio = sel.width() / max(1, sel.height())
            dim_txt = f"{sel.width()} × {sel.height()}  (比例 {ratio:.2f})"
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(sel.left() + 8, max(20, sel.top() - 8), dim_txt)
