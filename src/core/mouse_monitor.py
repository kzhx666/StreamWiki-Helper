"""Low-CPU global mouse dwell & hotkey monitor using Win32 polling."""

from __future__ import annotations

import math
import time

from PySide6.QtCore import QObject, QTimer, Signal

from src.config import AppConfig
from src.core.capture import get_cursor_pos, is_vk_pressed

VK_CONTROL = 0x11
VK_SHIFT = 0x10
VK_A = 0x41
VK_P = 0x50
VK_D = 0x44
VK_T = 0x54


class MouseMonitor(QObject):
    """Monitors cursor motion, dwell, and global shortcuts without intrusive system hooks."""

    cursor_moved = Signal(int, int)
    cursor_dwelled = Signal(int, int)
    cursor_left = Signal()

    # Global shortcut signals (work even when minimized to tray or watching fullscreen video)
    hotkey_select_region = Signal()   # Ctrl+Shift+A
    hotkey_toggle_pause = Signal()    # Ctrl+Shift+P
    hotkey_toggle_debug = Signal()    # Ctrl+Shift+D
    hotkey_confirm_topbar = Signal()  # Ctrl+Shift+T

    def __init__(self, config: AppConfig, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self._last_x = -1
        self._last_y = -1
        self._anchor_x = -1
        self._anchor_y = -1
        self._still_since = 0.0
        self._dwell_fired = False
        self._hotkey_was_down = False

        # Rising-edge state for global shortcuts
        self._prev_combo_a = False
        self._prev_combo_p = False
        self._prev_combo_d = False
        self._prev_combo_t = False

        self._timer = QTimer(self)
        self._timer.setInterval(25)  # 40 Hz polling (~0.1% CPU)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def _poll_global_shortcuts(self) -> None:
        ctrl_shift = is_vk_pressed(VK_CONTROL) and is_vk_pressed(VK_SHIFT)
        combo_a = ctrl_shift and is_vk_pressed(VK_A)
        combo_p = ctrl_shift and is_vk_pressed(VK_P)
        combo_d = ctrl_shift and is_vk_pressed(VK_D)
        combo_t = ctrl_shift and is_vk_pressed(VK_T)

        if combo_a and not self._prev_combo_a:
            self.hotkey_select_region.emit()
        if combo_p and not self._prev_combo_p:
            self.hotkey_toggle_pause.emit()
        if combo_d and not self._prev_combo_d:
            self.hotkey_toggle_debug.emit()
        if combo_t and not self._prev_combo_t:
            self.hotkey_confirm_topbar.emit()

        self._prev_combo_a = combo_a
        self._prev_combo_p = combo_p
        self._prev_combo_d = combo_d
        self._prev_combo_t = combo_t

    def _tick(self) -> None:
        self._poll_global_shortcuts()

        if not self._config.enabled:
            if self._dwell_fired or self._hotkey_was_down:
                self._dwell_fired = False
                self._hotkey_was_down = False
                self.cursor_left.emit()
            return

        x, y = get_cursor_pos()
        now = time.monotonic()

        if self._config.trigger_mode == "hotkey":
            down = is_vk_pressed(self._config.hotkey_vk)
            if not down:
                if self._hotkey_was_down:
                    self._hotkey_was_down = False
                    self._dwell_fired = False
                    self.cursor_left.emit()
                self._last_x, self._last_y = x, y
                return

            just_pressed = not self._hotkey_was_down
            self._hotkey_was_down = True
            moved = (x != self._last_x or y != self._last_y)
            self._last_x, self._last_y = x, y

            if just_pressed or moved:
                self.cursor_moved.emit(x, y)
                dist = math.hypot(x - self._anchor_x, y - self._anchor_y)
                if just_pressed or dist > 6:
                    self._anchor_x, self._anchor_y = x, y
                    self._still_since = now
                    self._dwell_fired = False
            if not self._dwell_fired and (now - self._still_since) * 1000 >= max(60, self._config.dwell_ms // 2):
                self._dwell_fired = True
                self.cursor_dwelled.emit(x, y)
            return

        # Default: "dwell" mode
        moved = (x != self._last_x or y != self._last_y)
        self._last_x, self._last_y = x, y

        if moved:
            self.cursor_moved.emit(x, y)
            dist = math.hypot(x - self._anchor_x, y - self._anchor_y)
            if dist > 6:
                self._anchor_x, self._anchor_y = x, y
                self._still_since = now
                if self._dwell_fired:
                    self._dwell_fired = False
                    self.cursor_left.emit()
            return

        if not self._dwell_fired and self._still_since > 0:
            if (now - self._still_since) * 1000 >= self._config.dwell_ms:
                self._dwell_fired = True
                self.cursor_dwelled.emit(x, y)
