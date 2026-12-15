"""Magnified 10-Hero TopBar Confirmation Dialog with dedicated searchable hero picker popup."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.core.models import HeroInfo
from src.games.dota2.aliases import format_hero_search_label, hero_matches_query

DIALOG_QSS = """
QDialog {
    background-color: #10151F;
    color: #DCE4F0;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 14px;
}
QFrame#SlotCard {
    background-color: #18202E;
    border: 1px solid #2A3850;
    border-radius: 8px;
}
QLabel {
    color: #DCE4F0;
    background: transparent;
}
QPushButton {
    background-color: #223047;
    color: #E7EEF8;
    border: 1px solid #354A6B;
    border-radius: 6px;
    padding: 8px 16px;
    font-size: 14px;
}
QPushButton:hover {
    background-color: #2C3F5E;
    border-color: #D8A85A;
}
QPushButton#HeroTriggerBtn {
    background-color: #0E131C;
    border: 1px solid #354764;
    border-radius: 5px;
    padding: 5px 8px;
    text-align: left;
    font-size: 13.5px;
    color: #F2F6FC;
}
QPushButton#HeroTriggerBtn:hover {
    border-color: #D8A85A;
    background-color: #162033;
}
QPushButton#PrimaryBtn {
    background-color: #9C722E;
    border-color: #D8A85A;
    color: #FFF7E6;
    font-weight: 700;
}
QPushButton#PrimaryBtn:hover {
    background-color: #B68739;
}
"""

POPUP_QSS = """
QFrame#HeroPickerPopup {
    background-color: #131B29;
    border: 1px solid #D8A85A;
    border-radius: 8px;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
}
QLineEdit {
    background-color: #0B1018;
    border: 1px solid #D8A85A;
    border-radius: 6px;
    padding: 7px 10px;
    color: #FFFFFF;
    font-size: 14px;
}
QListWidget {
    background-color: #0E1420;
    border: 1px solid #26344B;
    border-radius: 6px;
    color: #E7EEF8;
    font-size: 13.5px;
    outline: none;
}
QListWidget::item {
    padding: 6px 8px;
    border-radius: 4px;
}
QListWidget::item:selected, QListWidget::item:hover {
    background-color: #283D5E;
    color: #F6E3BA;
}
"""


def _bgr_to_pixmap(img_bgr: np.ndarray, target_w: int, target_h: int) -> QPixmap:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(
        target_w,
        target_h,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def _load_hero_pixmap(path: str, w: int, h: int) -> QPixmap:
    pm = QPixmap()
    if path and Path(path).exists():
        pm.load(path)
    if not pm.isNull():
        return pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
    fb = QPixmap(w, h)
    fb.fill(QColor(28, 36, 50))
    return fb


class HeroPickerPopup(QFrame):
    """Floating popup with an explicit top search box + live-filtered hero icon list."""

    hero_selected = Signal(int)  # hero_id (0 means skipped/empty)

    def __init__(
        self,
        heroes: list[HeroInfo],
        icon_cache: dict[int, QIcon],
        parent: QWidget | None = None,
    ) -> None:
        # Use Tool (NOT Popup) on Windows so Chinese IME (微软拼音/搜狗/微信输入法) works 100% natively!
        super().__init__(
            parent,
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled, True)
        self.setObjectName("HeroPickerPopup")
        self.setStyleSheet(POPUP_QSS)
        self.setFixedSize(320, 390)

        self._heroes = heroes
        self._heroes_by_id = {h.id: h for h in heroes}
        self._icon_cache = icon_cache
        self._ai_cands: list[tuple[int, float]] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(9, 9, 9, 9)
        lay.setSpacing(7)

        self._search = QLineEdit()
        self._search.setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled, True)
        self._search.setPlaceholderText("🔍 输入 PA / DF / 小牛 / 水人 / 英雄名...")
        self._search.textChanged.connect(self._rebuild_list)
        self._search.returnPressed.connect(self._accept_current_or_first)
        lay.addWidget(self._search)

        self._list = QListWidget()
        self._list.setIconSize(QSize(38, 22))
        self._list.itemClicked.connect(self._on_item_clicked)
        self._list.itemActivated.connect(self._on_item_clicked)
        lay.addWidget(self._list, 1)

    def changeEvent(self, event) -> None:  # type: ignore[override]
        # Auto-dismiss when clicking outside (without interfering with Chinese IME candidate windows)
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self.hide()
        super().changeEvent(event)

    def open_for(
        self,
        anchor_widget: QWidget,
        ai_cands: list[tuple[int, float]],
        current_hero_id: int,
    ) -> None:
        self._ai_cands = list(ai_cands)
        self._search.blockSignals(True)
        self._search.clear()
        self._search.blockSignals(False)
        self._rebuild_list("")

        # Highlight currently selected hero
        for i in range(self._list.count()):
            it = self._list.item(i)
            if it and it.data(Qt.ItemDataRole.UserRole) == current_hero_id:
                self._list.setCurrentRow(i)
                break

        # Position cleanly below (or above if near bottom of screen)
        g_bl = anchor_widget.mapToGlobal(QPoint(0, anchor_widget.height() + 4))
        g_tl = anchor_widget.mapToGlobal(QPoint(0, -self.height() - 4))
        sc = QGuiApplication.screenAt(g_bl) or QGuiApplication.primaryScreen()
        avail = sc.availableGeometry()

        x = g_bl.x()
        y = g_bl.y()
        if y + self.height() > avail.bottom() - 10:
            y = max(avail.top() + 10, g_tl.y())
        if x + self.width() > avail.right() - 10:
            x = avail.right() - self.width() - 10
        if x < avail.left() + 10:
            x = avail.left() + 10

        self.move(x, y)
        self.show()
        self.raise_()
        self.activateWindow()
        self._search.setFocus(Qt.FocusReason.PopupFocusReason)

    def _rebuild_list(self, kw: str) -> None:
        q = kw.strip().lower()
        self._list.clear()

        if not q:
            skip_item = QListWidgetItem("（跳过 / 未选择）")
            skip_item.setData(Qt.ItemDataRole.UserRole, 0)
            self._list.addItem(skip_item)

            added: set[int] = set()
            for hid, sc in self._ai_cands[:5]:
                h = self._heroes_by_id.get(hid)
                if h is None or hid in added:
                    continue
                added.add(hid)
                it = QListWidgetItem(
                    self._icon_cache.get(hid, QIcon()),
                    f"★ {format_hero_search_label(h)}  {int(round(sc * 100))}%",
                )
                it.setData(Qt.ItemDataRole.UserRole, hid)
                self._list.addItem(it)

            for h in self._heroes:
                if h.id in added:
                    continue
                it = QListWidgetItem(self._icon_cache.get(h.id, QIcon()), format_hero_search_label(h))
                it.setData(Qt.ItemDataRole.UserRole, h.id)
                self._list.addItem(it)
            return

        # Live filtered search: exact alias matches first, then prefix, then substring
        exact: list[HeroInfo] = []
        others: list[HeroInfo] = []
        from src.games.dota2.aliases import get_hero_aliases

        for h in self._heroes:
            aliases = get_hero_aliases(h)
            if q in aliases:
                exact.append(h)
            elif hero_matches_query(h, q):
                others.append(h)

        for h in exact + others:
            it = QListWidgetItem(self._icon_cache.get(h.id, QIcon()), format_hero_search_label(h))
            it.setData(Qt.ItemDataRole.UserRole, h.id)
            self._list.addItem(it)

        if self._list.count() > 0:
            self._list.setCurrentRow(0)

    def _accept_current_or_first(self) -> None:
        it = self._list.currentItem() or (self._list.item(0) if self._list.count() > 0 else None)
        if it is not None:
            self._on_item_clicked(it)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        hid = int(item.data(Qt.ItemDataRole.UserRole) or 0)
        self.hide()
        self.hero_selected.emit(hid)

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Down and self._list.count() > 0:
            row = min(self._list.count() - 1, max(0, self._list.currentRow() + 1))
            self._list.setCurrentRow(row)
            return
        if event.key() == Qt.Key.Key_Up and self._list.count() > 0:
            row = max(0, self._list.currentRow() - 1)
            self._list.setCurrentRow(row)
            return
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            return
        super().keyPressEvent(event)


class TopBarConfirmDialog(QDialog):
    """Shows magnified live crops of all 10 TopBar heroes with searchable hero picker popups."""

    def __init__(
        self,
        heroes: list[HeroInfo],
        previews: list[tuple[str, np.ndarray, list[tuple[int, float]]]],
        existing_lock: Optional[dict[str, int]] = None,
        recapture_fn: Optional[Callable[[], list[tuple[str, np.ndarray, list[tuple[int, float]]]]]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("本局 10 英雄放大确认（确认后整局锁定，不再重复识别顶栏）")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.setStyleSheet(DIALOG_QSS)
        self.resize(1080, 530)

        self._heroes_by_id: dict[int, HeroInfo] = {h.id: h for h in heroes}
        self._sorted_heroes: list[HeroInfo] = sorted(heroes, key=lambda h: (h.name, h.id))
        self._icon_cache: dict[int, QIcon] = {
            h.id: QIcon(_load_hero_pixmap(h.portrait_path, 38, 22)) for h in self._sorted_heroes
        }
        self._recapture_fn = recapture_fn
        self._existing_lock = dict(existing_lock or {})

        self._selected_ids: dict[str, int] = {}
        self._ai_cands_by_slot: dict[str, list[tuple[int, float]]] = {}
        self._crops_by_slot: dict[str, np.ndarray] = {}
        self._buttons: dict[str, QPushButton] = {}
        self._ref_thumbs: dict[str, QLabel] = {}
        self._crop_labels: dict[str, QLabel] = {}
        self._conf_labels: dict[str, QLabel] = {}
        self._active_popup_slot: Optional[str] = None
        self._result_mapping: Optional[dict[str, int]] = None
        self._unlock_requested: bool = False

        self._popup = HeroPickerPopup(self._sorted_heroes, self._icon_cache, self)
        self._popup.hero_selected.connect(self._on_popup_hero_selected)

        self._build_ui()
        self.populate_previews(previews, use_existing_lock=False)

    @property
    def confirmed_mapping(self) -> Optional[dict[str, int]]:
        return self._result_mapping

    @property
    def unlock_requested(self) -> bool:
        return self._unlock_requested

    def get_learnable_crops(self) -> list[tuple[int, np.ndarray]]:
        """Return (hero_id, bgr_crop) for slots manually corrected or confirmed from low AI confidence."""
        if not self._chk_auto_learn.isChecked() or self._unlock_requested:
            return []
        learn: list[tuple[int, np.ndarray]] = []
        for lbl, hid in self._selected_ids.items():
            if hid <= 0:
                continue
            crop = self._crops_by_slot.get(lbl)
            if crop is None or crop.size == 0:
                continue
            cands = self._ai_cands_by_slot.get(lbl, [])
            ai_top_id = cands[0][0] if cands else 0
            ai_top_sc = cands[0][1] if cands else 0.0
            if hid != ai_top_id or ai_top_sc < 0.65:
                learn.append((hid, crop.copy()))
        return learn

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        hint = QLabel(
            "<b style='font-size:16px; color:#F6E3BA;'>请核对本局 10 位英雄（上方为放大实景截图，下方为匹配到的官方头像）</b><br>"
            "<span style='color:#9EB2CD; font-size:13.5px;'>"
            "点击任意英雄按钮弹出【带搜索框的选择面板】（支持别名如 PA / DF / ES / 小牛 / 水人 / 卡尔）；确认后整局锁死零耗能！"
            "</span>"
        )
        hint.setWordWrap(True)
        root.addWidget(hint)

        grid = QGridLayout()
        grid.setSpacing(8)

        slot_order = [
            ("天辉1", 0, 0, "#5BD882"),
            ("天辉2", 0, 1, "#5BD882"),
            ("天辉3", 0, 2, "#5BD882"),
            ("天辉4", 0, 3, "#5BD882"),
            ("天辉5", 0, 4, "#5BD882"),
            ("夜魇1", 1, 0, "#E86A6A"),
            ("夜魇2", 1, 1, "#E86A6A"),
            ("夜魇3", 1, 2, "#E86A6A"),
            ("夜魇4", 1, 3, "#E86A6A"),
            ("夜魇5", 1, 4, "#E86A6A"),
        ]

        for lbl, row, col, accent in slot_order:
            card = QFrame()
            card.setObjectName("SlotCard")
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(8, 7, 8, 8)
            c_lay.setSpacing(6)

            top_row = QHBoxLayout()
            badge = QLabel(f"<b style='color:{accent}; font-size:14px;'>{lbl}</b>")
            top_row.addWidget(badge)
            conf_lbl = QLabel("")
            conf_lbl.setStyleSheet("color: #8CA0BC; font-size: 12px;")
            conf_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            top_row.addWidget(conf_lbl, 1)
            c_lay.addLayout(top_row)
            self._conf_labels[lbl] = conf_lbl

            crop_lbl = QLabel()
            crop_lbl.setFixedSize(166, 90)
            crop_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            crop_lbl.setStyleSheet("border: 1px solid #3B4E6E; border-radius: 4px; background-color: #0B0F17;")
            c_lay.addWidget(crop_lbl, alignment=Qt.AlignmentFlag.AlignHCenter)
            self._crop_labels[lbl] = crop_lbl

            sel_row = QHBoxLayout()
            sel_row.setSpacing(6)
            ref_lbl = QLabel()
            ref_lbl.setFixedSize(44, 26)
            ref_lbl.setStyleSheet("border: 1px solid #D8A85A; border-radius: 3px;")
            sel_row.addWidget(ref_lbl)
            self._ref_thumbs[lbl] = ref_lbl

            btn = QPushButton("未选择 ▾")
            btn.setObjectName("HeroTriggerBtn")
            btn.clicked.connect(lambda _chk=False, slot_key=lbl: self._open_picker_for_slot(slot_key))
            sel_row.addWidget(btn, 1)
            self._buttons[lbl] = btn

            c_lay.addLayout(sel_row)
            grid.addWidget(card, row, col)

        root.addLayout(grid, 1)

        learn_row = QHBoxLayout()
        self._chk_auto_learn = QCheckBox(
            "自动学习本次手动修正的新头像（遇到未收录的新至宝/身心时，修正一次后永久自动识别，自动跳过阵亡灰头像）"
        )
        self._chk_auto_learn.setChecked(True)
        self._chk_auto_learn.setStyleSheet("color: #9ED6B5; font-size: 13px;")
        learn_row.addWidget(self._chk_auto_learn)
        learn_row.addStretch(1)
        root.addLayout(learn_row)

        btn_bar = QHBoxLayout()
        btn_recap = QPushButton("重新抓取顶栏截图")
        btn_recap.clicked.connect(self._on_recapture)
        btn_bar.addWidget(btn_recap)

        btn_unlock = QPushButton("解除锁定（恢复自动扫描）")
        btn_unlock.clicked.connect(self._on_unlock)
        btn_bar.addWidget(btn_unlock)

        btn_bar.addStretch(1)

        btn_cancel = QPushButton("取消 (Esc)")
        btn_cancel.clicked.connect(self.reject)
        btn_bar.addWidget(btn_cancel)

        btn_ok = QPushButton("确认并锁定本局 10 英雄 (Enter)")
        btn_ok.setObjectName("PrimaryBtn")
        btn_ok.setDefault(True)
        btn_ok.clicked.connect(self._on_confirm)
        btn_bar.addWidget(btn_ok)

        root.addLayout(btn_bar)

    def populate_previews(
        self,
        previews: list[tuple[str, np.ndarray, list[tuple[int, float]]]],
        use_existing_lock: bool = False,
    ) -> None:
        preview_map = {lbl: (crop, cands) for lbl, crop, cands in previews}
        for lbl in self._buttons:
            crop, cands = preview_map.get(lbl, (None, []))
            self._ai_cands_by_slot[lbl] = list(cands)
            if crop is not None:
                self._crops_by_slot[lbl] = crop.copy()
                self._crop_labels[lbl].setPixmap(_bgr_to_pixmap(crop, 166, 90))
            else:
                self._crops_by_slot.pop(lbl, None)

            target_hid = 0
            if use_existing_lock and lbl in self._existing_lock:
                target_hid = self._existing_lock[lbl]
            elif cands:
                target_hid = cands[0][0]
                self._conf_labels[lbl].setText(f"AI {int(round(cands[0][1] * 100))}%")
            else:
                self._conf_labels[lbl].setText("未抓到")

            self._set_slot_hero(lbl, target_hid)

    def _set_slot_hero(self, slot_key: str, hero_id: int) -> None:
        self._selected_ids[slot_key] = hero_id
        h = self._heroes_by_id.get(hero_id)
        btn = self._buttons[slot_key]
        thumb = self._ref_thumbs[slot_key]
        if h is not None:
            btn.setText(f"{h.name}  ▾")
            btn.setToolTip(format_hero_search_label(h))
            thumb.setPixmap(_load_hero_pixmap(h.portrait_path, 44, 26))
        else:
            btn.setText("未选择  ▾")
            btn.setToolTip("点击搜索并选择英雄")
            thumb.setPixmap(_load_hero_pixmap("", 44, 26))

    def _open_picker_for_slot(self, slot_key: str) -> None:
        self._active_popup_slot = slot_key
        self._popup.open_for(
            anchor_widget=self._buttons[slot_key],
            ai_cands=self._ai_cands_by_slot.get(slot_key, []),
            current_hero_id=self._selected_ids.get(slot_key, 0),
        )

    def _on_popup_hero_selected(self, hero_id: int) -> None:
        if self._active_popup_slot is not None:
            self._set_slot_hero(self._active_popup_slot, hero_id)

    def _on_recapture(self) -> None:
        if self._recapture_fn is None:
            return
        self.hide()
        import time

        QApplication.processEvents()
        time.sleep(0.12)
        new_previews = self._recapture_fn()
        if new_previews:
            self.populate_previews(new_previews, use_existing_lock=False)
        self.show()
        self.raise_()
        self.activateWindow()

    def _on_unlock(self) -> None:
        self._unlock_requested = True
        self._result_mapping = {}
        self.accept()

    def _on_confirm(self) -> None:
        mapping = {lbl: hid for lbl, hid in self._selected_ids.items() if hid > 0}
        self._unlock_requested = False
        self._result_mapping = mapping
        self.accept()
