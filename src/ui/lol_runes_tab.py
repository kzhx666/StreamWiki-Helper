"""Interactive League of Legends Runes (天赋符文) query tab powered by live Riot Data Dragon data."""

from __future__ import annotations

import html
from pathlib import Path
import re
from typing import Any, Callable, Optional

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


def _highlight_rune_numbers(text: str) -> str:
    """Format cleaned rune description as readable HTML with numeric scaling/cooldowns highlighted."""
    if not text:
        return ""
    esc = html.escape(text)
    # Highlight numeric stats, ranges, percentages, and cooldowns (e.g. 70 - 240, +10%, 20秒, 0.1)
    esc = re.sub(
        r"([+\-]?\d+(?:\.\d+)?(?:\s*[-~～]\s*\d+(?:\.\d+)?)?%?(?:秒|层|码|点)?)",
        r"<span style='color:#F7D98C; font-weight:600;'>\1</span>",
        esc,
    )
    return esc.replace("\n", "<br>")


def _load_icon_pixmap(path: str, size: int) -> QPixmap:
    pm = QPixmap()
    if path and Path(path).exists():
        pm.load(path)
    if not pm.isNull():
        return pm.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    fb = QPixmap(size, size)
    fb.fill(QColor(28, 37, 54))
    return fb


class LoLRunesTab(QWidget):
    """Dedicated League of Legends Runes Reforged & Stat Shards browser and keyword search panel."""

    def __init__(
        self,
        get_trees_fn: Callable[[], list[dict[str, Any]]],
        get_version_fn: Callable[[], str],
        on_sync_requested: Callable[[], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._get_trees = get_trees_fn
        self._get_version = get_version_fn
        self._on_sync_requested = on_sync_requested

        self._trees: list[dict[str, Any]] = []
        self._active_tree_key: str = "Precision"
        self._selected_rune: Optional[dict[str, Any]] = None
        self._selected_tree_meta: Optional[dict[str, Any]] = None
        self._selected_tier_label: str = ""
        self._tree_buttons: dict[str, QPushButton] = {}
        self._tile_buttons: list[tuple[int, str, QPushButton, str]] = []  # (rune_id, tier_lbl, btn, color)

        self._build_ui()
        self.refresh_data()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(10)

        # 1. Top search + version badge + manual refresh row
        top = QHBoxLayout()
        top.setSpacing(8)

        self._edit_search = QLineEdit()
        self._edit_search.setPlaceholderText(
            "搜索英雄联盟符文（支持中文名/效果关键词，如：征服者、致命节奏、电刑、彗星、不灭、饼干、护盾、攻速、冷却）..."
        )
        self._edit_search.setClearButtonEnabled(True)
        self._edit_search.textChanged.connect(self._rebuild_rune_grid)
        top.addWidget(self._edit_search, 1)

        self._lbl_ver = QLabel("官方符文库")
        self._lbl_ver.setStyleSheet(
            "color: #E6C77E; font-size: 13px; padding: 4px 8px; "
            "background-color: #182130; border: 1px solid #2D3D56; border-radius: 5px;"
        )
        top.addWidget(self._lbl_ver)

        self._btn_refresh = QPushButton("刷新最新符文")
        self._btn_refresh.setToolTip("立即从 Riot 官方同步最新版本的英雄联盟天赋符文与属性碎片数据")
        self._btn_refresh.clicked.connect(self._on_sync_requested)
        top.addWidget(self._btn_refresh)
        lay.addLayout(top)

        # 2. Rune Path selector buttons (精密 / 主宰 / 巫术 / 坚决 / 启迪 / 属性碎片)
        self._path_bar_host = QWidget()
        self._path_bar = QHBoxLayout(self._path_bar_host)
        self._path_bar.setContentsMargins(0, 0, 0, 0)
        self._path_bar.setSpacing(6)
        lay.addWidget(self._path_bar_host)

        # 3. Main split: Left scrollable rune tree / search matches + Right rich detail card
        split = QHBoxLayout()
        split.setSpacing(10)

        self._grid_scroll = QScrollArea()
        self._grid_scroll.setWidgetResizable(True)
        self._grid_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._grid_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._grid_container = QWidget()
        self._grid_lay = QVBoxLayout(self._grid_container)
        self._grid_lay.setContentsMargins(0, 0, 4, 0)
        self._grid_lay.setSpacing(8)
        self._grid_scroll.setWidget(self._grid_container)
        split.addWidget(self._grid_scroll, 5)

        # Right detail panel
        detail_frame = QFrame()
        detail_frame.setObjectName("Card")
        detail_frame.setMinimumWidth(315)
        detail_frame.setMaximumWidth(390)
        d_outer = QVBoxLayout(detail_frame)
        d_outer.setContentsMargins(12, 12, 12, 12)
        d_outer.setSpacing(8)

        d_head = QHBoxLayout()
        d_head.setSpacing(10)
        self._det_icon = QLabel()
        self._det_icon.setFixedSize(62, 62)
        self._det_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._det_icon.setStyleSheet("border: 2px solid #C8AA6E; border-radius: 31px; background-color: #0D131D;")
        d_head.addWidget(self._det_icon)

        d_tcol = QVBoxLayout()
        d_tcol.setSpacing(3)
        self._det_title = QLabel("请选择一个符文")
        self._det_title.setWordWrap(True)
        self._det_title.setStyleSheet("font-size: 20px; font-weight: 700; color: #F6E3BA;")
        d_tcol.addWidget(self._det_title)

        self._det_sub = QLabel("点击左侧任意符文查看完整数值与效果")
        self._det_sub.setWordWrap(True)
        self._det_sub.setStyleSheet("font-size: 13.5px; color: #9BB0CE;")
        d_tcol.addWidget(self._det_sub)
        d_head.addLayout(d_tcol, 1)
        d_outer.addLayout(d_head)

        det_scroll = QScrollArea()
        det_scroll.setWidgetResizable(True)
        det_scroll.setFrameShape(QFrame.Shape.NoFrame)
        det_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        det_body = QWidget()
        det_body_lay = QVBoxLayout(det_body)
        det_body_lay.setContentsMargins(0, 2, 2, 0)
        det_body_lay.setSpacing(8)

        self._det_long = QLabel()
        self._det_long.setTextFormat(Qt.TextFormat.RichText)
        self._det_long.setWordWrap(True)
        self._det_long.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._det_long.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._det_long.setStyleSheet(
            "font-size: 15.5px; color: #EDF2FA; line-height: 1.5; "
            "background-color: #0E141E; border: 1px solid #243146; border-radius: 6px; padding: 10px;"
        )
        det_body_lay.addWidget(self._det_long)

        self._det_short = QLabel()
        self._det_short.setTextFormat(Qt.TextFormat.RichText)
        self._det_short.setWordWrap(True)
        self._det_short.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._det_short.setVisible(False)
        self._det_short.setStyleSheet(
            "font-size: 14px; color: #A9BDD8; background-color: #131B28; "
            "border-left: 3px solid #D8A85A; border-radius: 4px; padding: 8px 10px;"
        )
        det_body_lay.addWidget(self._det_short)
        det_body_lay.addStretch(1)
        det_scroll.setWidget(det_body)
        d_outer.addWidget(det_scroll, 1)

        split.addWidget(detail_frame, 4)
        lay.addLayout(split, 1)

    def refresh_data(self) -> None:
        """Reload rune trees & version tag from LoLAdapter (called on init and after data sync)."""
        self._trees = self._get_trees() or []
        ver = self._get_version() or ""
        total_runes = sum(len(sl.get("runes", [])) for t in self._trees for sl in t.get("slots", []))
        if ver:
            self._lbl_ver.setText(f"LOL v{ver} · {total_runes} 项符文")
        elif total_runes:
            self._lbl_ver.setText(f"已加载 {total_runes} 项符文")
        else:
            self._lbl_ver.setText("尚未同步符文数据")

        # Rebuild path buttons
        while self._path_bar.count():
            item = self._path_bar.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._tree_buttons.clear()

        if self._trees:
            keys = [t.get("key", "") for t in self._trees]
            if self._active_tree_key not in keys:
                self._active_tree_key = keys[0]

            for t in self._trees:
                tkey = str(t.get("key", ""))
                tname = str(t.get("name", tkey))
                btn = QPushButton(f" {tname}")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                ip = str(t.get("icon_path", ""))
                if ip and Path(ip).exists():
                    btn.setIcon(QIcon(_load_icon_pixmap(ip, 22)))
                    btn.setIconSize(QSize(22, 22))
                btn.clicked.connect(lambda _chk=False, k=tkey: self._select_tree(k))
                self._path_bar.addWidget(btn, 1)
                self._tree_buttons[tkey] = btn

        self._style_path_buttons()
        self._rebuild_rune_grid()

    def _select_tree(self, tree_key: str) -> None:
        self._active_tree_key = tree_key
        if self._edit_search.text().strip():
            self._edit_search.blockSignals(True)
            self._edit_search.clear()
            self._edit_search.blockSignals(False)
        self._style_path_buttons()
        self._rebuild_rune_grid()

    def _style_path_buttons(self) -> None:
        searching = bool(self._edit_search.text().strip())
        for t in self._trees:
            tkey = str(t.get("key", ""))
            btn = self._tree_buttons.get(tkey)
            if btn is None:
                continue
            col = str(t.get("color", "#D8B268"))
            if not searching and tkey == self._active_tree_key:
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: #243248; color: {col}; font-weight: 700; "
                    f"border: 1.5px solid {col}; border-radius: 6px; padding: 6px 8px; }}"
                )
            else:
                btn.setStyleSheet(
                    "QPushButton { background-color: #161E2C; color: #B4C5DC; font-weight: 500; "
                    "border: 1px solid #28354B; border-radius: 6px; padding: 6px 8px; } "
                    f"QPushButton:hover {{ border-color: {col}; color: #F2F6FC; }}"
                )

    def _clear_grid(self) -> None:
        self._tile_buttons.clear()
        while self._grid_lay.count():
            item = self._grid_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _make_rune_tile(
        self,
        rune: dict[str, Any],
        tree: dict[str, Any],
        tier_label: str,
        show_tree_tag: bool = False,
    ) -> QPushButton:
        is_key = bool(rune.get("is_keystone", False))
        col = str(tree.get("color", "#D8B268"))
        icon_sz = 38 if is_key else 30

        btn = QPushButton()
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        btn.setMinimumHeight(54 if is_key else 46)

        title = str(rune.get("name", ""))
        if show_tree_tag:
            title = f"[{tree.get('name', '')}] {title}"
        btn.setText(f"  {title}")
        btn.setIcon(QIcon(_load_icon_pixmap(str(rune.get("icon_path", "")), icon_sz)))
        btn.setIconSize(QSize(icon_sz, icon_sz))
        btn.setStyleSheet(self._tile_qss(col, selected=False, is_keystone=is_key))
        btn.clicked.connect(
            lambda _chk=False, r=rune, t=tree, tl=tier_label: self._show_rune_detail(r, t, tl)
        )
        self._tile_buttons.append((int(rune.get("id", 0)), tier_label, btn, col))
        return btn

    @staticmethod
    def _tile_qss(color: str, selected: bool, is_keystone: bool) -> str:
        fs = "14.5px" if is_keystone else "13.5px"
        if selected:
            return (
                f"QPushButton {{ text-align: left; padding: 6px 10px; font-size: {fs}; font-weight: 700; "
                f"color: #FFF4D8; background-color: #26354D; border: 1.5px solid {color}; border-radius: 7px; }}"
            )
        return (
            f"QPushButton {{ text-align: left; padding: 6px 10px; font-size: {fs}; font-weight: 600; "
            "color: #DCE6F4; background-color: #131A26; border: 1px solid #243146; border-radius: 7px; } "
            f"QPushButton:hover {{ background-color: #1C273A; border-color: {color}; }}"
        )

    def _rebuild_rune_grid(self) -> None:
        self._clear_grid()
        self._style_path_buttons()

        if not self._trees:
            empty = QLabel("本地尚无英雄联盟符文数据，请点击右上角「刷新最新符文」同步官方数据。")
            empty.setWordWrap(True)
            empty.setStyleSheet("color: #9BB0CE; padding: 20px; font-size: 14px;")
            self._grid_lay.addWidget(empty)
            self._grid_lay.addStretch(1)
            return

        kw = self._edit_search.text().strip().lower()
        first_pick: Optional[tuple[dict[str, Any], dict[str, Any], str]] = None

        if kw:
            # Global search across ALL 5 rune trees + Stat Shards
            hits: list[tuple[dict[str, Any], dict[str, Any], str]] = []
            for t in self._trees:
                tname = str(t.get("name", "")).lower()
                for sl in t.get("slots", []):
                    tlbl = str(sl.get("label", ""))
                    for r in sl.get("runes", []):
                        hay = " ".join(
                            [
                                str(r.get("name", "")),
                                str(r.get("key", "")),
                                str(r.get("short_desc", "")),
                                str(r.get("long_desc", "")),
                                tname,
                                tlbl,
                            ]
                        ).lower()
                        if kw in hay:
                            hits.append((r, t, tlbl))

            hdr = QLabel(f"搜索「{html.escape(self._edit_search.text().strip())}」匹配到 {len(hits)} 个符文：")
            hdr.setStyleSheet("color: #E5C77B; font-size: 13.5px; font-weight: 600; padding: 2px 2px;")
            self._grid_lay.addWidget(hdr)

            if not hits:
                none_lbl = QLabel("未找到匹配的符文，请换个关键词（如：征服者、电刑、护盾、移速、冷却）。")
                none_lbl.setStyleSheet("color: #8CA0BC; padding: 14px;")
                self._grid_lay.addWidget(none_lbl)
            else:
                for i in range(0, len(hits), 2):
                    row = QHBoxLayout()
                    row.setSpacing(6)
                    for r, t, tlbl in hits[i : i + 2]:
                        if first_pick is None:
                            first_pick = (r, t, tlbl)
                        row.addWidget(self._make_rune_tile(r, t, tlbl, show_tree_tag=True), 1)
                    if len(hits[i : i + 2]) == 1:
                        row.addStretch(1)
                    row_w = QWidget()
                    row_w.setLayout(row)
                    self._grid_lay.addWidget(row_w)
        else:
            tree = next((t for t in self._trees if t.get("key") == self._active_tree_key), self._trees[0])
            tcol = str(tree.get("color", "#D8B268"))
            for sl in tree.get("slots", []):
                tlbl = str(sl.get("label", ""))
                runes = sl.get("runes") or []
                if not runes:
                    continue

                card = QFrame()
                card.setObjectName("Card")
                c_lay = QVBoxLayout(card)
                c_lay.setContentsMargins(10, 8, 10, 10)
                c_lay.setSpacing(6)

                lbl = QLabel(f"<b style='color:{tcol}; font-size:13.5px;'>{html.escape(tlbl)}</b>")
                c_lay.addWidget(lbl)

                # Arrange 2 columns if 4 keystones, otherwise 1 neat horizontal row of 3
                if len(runes) == 4:
                    for idx0 in (0, 2):
                        r_row = QHBoxLayout()
                        r_row.setSpacing(6)
                        for r in runes[idx0 : idx0 + 2]:
                            if first_pick is None:
                                first_pick = (r, tree, tlbl)
                            r_row.addWidget(self._make_rune_tile(r, tree, tlbl), 1)
                        c_lay.addLayout(r_row)
                else:
                    r_row = QHBoxLayout()
                    r_row.setSpacing(6)
                    for r in runes:
                        if first_pick is None:
                            first_pick = (r, tree, tlbl)
                        r_row.addWidget(self._make_rune_tile(r, tree, tlbl), 1)
                    c_lay.addLayout(r_row)

                self._grid_lay.addWidget(card)

        self._grid_lay.addStretch(1)

        if first_pick is not None:
            self._show_rune_detail(*first_pick)

    def _show_rune_detail(self, rune: dict[str, Any], tree: dict[str, Any], tier_label: str) -> None:
        self._selected_rune = rune
        self._selected_tree_meta = tree
        self._selected_tier_label = tier_label

        col = str(tree.get("color", "#D8B268"))
        rid = int(rune.get("id", 0))
        self._det_icon.setPixmap(_load_icon_pixmap(str(rune.get("icon_path", "")), 52))
        self._det_icon.setStyleSheet(
            f"border: 2px solid {col}; border-radius: 31px; background-color: #0D131D;"
        )
        self._det_title.setText(str(rune.get("name", "")))
        self._det_sub.setText(f"{tree.get('name', '')} · {tier_label}")
        self._det_sub.setStyleSheet(f"font-size: 13.5px; color: {col}; font-weight: 600;")

        long_d = str(rune.get("long_desc", "") or rune.get("short_desc", "")).strip()
        short_d = str(rune.get("short_desc", "")).strip()
        self._det_long.setText(_highlight_rune_numbers(long_d or "暂无详细说明"))

        if short_d and short_d != long_d:
            self._det_short.setText(f"<b style='color:{col};'>简要效果：</b>{_highlight_rune_numbers(short_d)}")
            self._det_short.setVisible(True)
        else:
            self._det_short.setVisible(False)

        # Highlight selected tile
        for tid_b, tlbl_b, btn, bcol in self._tile_buttons:
            is_sel = (tid_b == rid) and (tlbl_b == tier_label)
            btn.setStyleSheet(self._tile_qss(bcol, selected=is_sel, is_keystone=(tlbl_b == "基石符文")))
