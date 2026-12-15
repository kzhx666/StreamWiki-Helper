"""Interactive Dead by Daylight (黎明杀机) Perks, Items & Add-ons Reference Tab."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.games.dbd.data_sync import DbdDataStore


class DbdRosterTab(QWidget):
    """Searchable Chinese + English encyclopedia for 黎明杀机 Perks, Items & Add-ons."""

    def __init__(
        self,
        get_store_fn: Callable[[], DbdDataStore],
        on_sync_requested: Callable[[], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._get_store = get_store_fn
        self._on_sync_requested = on_sync_requested
        self._view_mode = "survivor"  # "survivor" | "killer" | "items" | "addons"
        self._build_ui()
        self.refresh_data()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(6)
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        for key, lbl in (
            ("survivor", "逃生者技能"),
            ("killer", "杀手技能"),
            ("powers", "杀手力量"),
            ("survivors", "逃生者角色"),
            ("items", "逃生者物品"),
            ("addons", "全部配件"),
        ):
            btn = QPushButton(lbl)
            btn.setCheckable(True)
            btn.setChecked(key == "survivor")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { padding: 5px 10px; font-weight: 600; font-size: 12px; }"
                "QPushButton:checked { background-color: #2A1B38; border-color: #B666FA; color: #F5E8FF; }"
            )
            btn.clicked.connect(lambda _c, k=key: self._set_mode(k))
            self._mode_group.addButton(btn)
            top.addWidget(btn)

        top.addStretch(1)
        self._lbl_ver = QLabel("")
        self._lbl_ver.setStyleSheet("color: #8CA0BC; font-size: 13px;")
        top.addWidget(self._lbl_ver)

        btn_sync = QPushButton("更新数据")
        btn_sync.clicked.connect(self._on_sync_requested)
        top.addWidget(btn_sync)
        root.addLayout(top)

        self._edit_search = QLineEdit()
        self._edit_search.setPlaceholderText("搜索技能 / 物品 / 配件（支持中英文，例如：钢筋铁骨、Dead Hard、毁灭打击、工具箱、医疗箱）...")
        self._edit_search.textChanged.connect(self._rebuild_list)
        root.addWidget(self._edit_search)

        body = QHBoxLayout()
        body.setSpacing(10)

        self._list = QListWidget()
        self._list.setMinimumWidth(280)
        self._list.setMaximumWidth(350)
        self._list.setStyleSheet("QListWidget { font-size: 14px; } QListWidget::item { padding: 6px 8px; }")
        self._list.currentItemChanged.connect(self._on_selected)
        body.addWidget(self._list)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._reset_detail_container()
        body.addWidget(self._scroll, 1)

        root.addLayout(body, 1)

    def _reset_detail_container(self) -> None:
        old = self._scroll.takeWidget()
        if old is not None:
            old.hide()
            old.setParent(None)
            old.deleteLater()
        self._detail_box = QWidget()
        self._detail_lay = QVBoxLayout(self._detail_box)
        self._detail_lay.setContentsMargins(10, 8, 10, 8)
        self._detail_lay.setSpacing(8)
        self._detail_lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._scroll.setWidget(self._detail_box)

    def _set_mode(self, mode: str) -> None:
        self._view_mode = mode
        self._rebuild_list()

    def refresh_data(self) -> None:
        st = self._get_store()
        if not st.perks_by_id and st.db_json_path.exists():
            st.load()
        if st.perks_by_id:
            self._lbl_ver.setText(f"v{st.patch}")
        else:
            self._lbl_ver.setText("未同步")
        self._rebuild_list()

    def _rebuild_list(self) -> None:
        st = self._get_store()
        kw = self._edit_search.text().strip().lower()
        self._list.clear()

        if self._view_mode in ("survivor", "killer"):
            perks = [
                (pid, ab)
                for pid, ab in st.perks_by_id.items()
                if st.perk_role_by_id.get(pid, "survivor") == self._view_mode
            ]
            perks.sort(key=lambda kv: kv[1].name)
            for pid, ab in perks:
                en = st.perk_en_by_id.get(pid, "")
                if kw and kw not in f"{ab.name} {en} {ab.hero_name} {ab.description}".lower():
                    continue
                item = QListWidgetItem(f"{ab.name}  ({en})" if en and en != ab.name else ab.name)
                item.setData(Qt.ItemDataRole.UserRole, ("perk", pid))
                if ab.icon_path and Path(ab.icon_path).exists():
                    item.setIcon(QIcon(ab.icon_path))
                self._list.addItem(item)
        elif self._view_mode == "powers":
            from src.games.dbd.zh_names import KILLER_NAME_ZH, KILLER_POWER_ZH

            for k_en, p_name in sorted(st.power_name_by_killer.items(), key=lambda kv: KILLER_POWER_ZH.get(kv[1], kv[1])):
                p_zh = KILLER_POWER_ZH.get(p_name, p_name)
                k_zh = KILLER_NAME_ZH.get(k_en, k_en)
                p_desc = st.power_desc_by_killer.get(k_en, "")
                if kw and kw not in f"{p_zh} {p_name} {k_zh} {k_en} {p_desc}".lower():
                    continue
                item = QListWidgetItem(f"{p_zh}  ·  {k_zh}")
                item.setData(Qt.ItemDataRole.UserRole, ("power", k_en))
                ic_fn = st.power_icon_by_killer.get(k_en, "")
                ic_p = st.icons_dir / "powers" / ic_fn if ic_fn else None
                if ic_p and ic_p.exists():
                    item.setIcon(QIcon(str(ic_p)))
                self._list.addItem(item)
        elif self._view_mode == "survivors":
            for sid, surv in sorted(st.survivors_by_id.items(), key=lambda kv: kv[1].name):
                ab_names = " ".join(a.name for a in surv.abilities)
                if kw and kw not in f"{surv.name} {surv.english_name} {ab_names}".lower():
                    continue
                item = QListWidgetItem(f"{surv.name}  ({surv.english_name})" if surv.english_name else surv.name)
                item.setData(Qt.ItemDataRole.UserRole, ("survivor_char", sid))
                ic_p = surv.portrait_path or surv.icon_path
                if ic_p and Path(ic_p).exists():
                    item.setIcon(QIcon(ic_p))
                self._list.addItem(item)
        elif self._view_mode == "items":
            for sn, it in sorted(st.items_by_short.items(), key=lambda kv: kv[1].name):
                if kw and kw not in f"{it.name} {it.english_name} {' '.join(it.stats)} {it.description}".lower():
                    continue
                item = QListWidgetItem(f"{it.name}  ({it.english_name})" if it.english_name else it.name)
                item.setData(Qt.ItemDataRole.UserRole, ("item", sn))
                if it.icon_path and Path(it.icon_path).exists():
                    item.setIcon(QIcon(it.icon_path))
                self._list.addItem(item)
        else:
            for sn, it in sorted(st.addons_by_short.items(), key=lambda kv: kv[1].name):
                role_tag = "杀手" if st.addon_role_by_short.get(sn) == "killer" else "逃生者"
                killer_ref = st.addon_killer_by_short.get(sn, "")
                hay = f"{it.name} {it.english_name} {role_tag} {killer_ref} {' '.join(it.stats)} {it.description}".lower()
                if kw and kw not in hay:
                    continue
                item = QListWidgetItem(f"[{role_tag}] {it.name}")
                item.setData(Qt.ItemDataRole.UserRole, ("addon", sn))
                if it.icon_path and Path(it.icon_path).exists():
                    item.setIcon(QIcon(it.icon_path))
                self._list.addItem(item)

        if self._list.count() > 0:
            self._list.setCurrentRow(0)
        else:
            self._clear_detail("暂无匹配条目，可清空搜索词或点击右上角更新数据。")

    def _clear_detail(self, placeholder: str = "") -> None:
        self._reset_detail_container()
        if placeholder:
            lbl = QLabel(f"<span style='color:#7E8CA3; font-size:13px;'>{html.escape(placeholder)}</span>")
            lbl.setWordWrap(True)
            self._detail_lay.addWidget(lbl)

    def _on_selected(self, cur: Optional[QListWidgetItem], _prev) -> None:
        if cur is None:
            return
        data = cur.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        kind, key = data
        st = self._get_store()
        self._clear_detail()

        if kind == "perk":
            ab = st.perks_by_id.get(key)
            if ab is None:
                return
            self._render_card(ab.name, ab.hero_name, ab.icon_path, [], ab.description)
        elif kind == "power":
            from src.games.dbd.zh_names import KILLER_NAME_ZH, KILLER_POWER_ZH

            p_name = st.power_name_by_killer.get(key, key)
            p_zh = KILLER_POWER_ZH.get(p_name, p_name)
            k_zh = KILLER_NAME_ZH.get(key, key)
            p_desc = st.power_desc_by_killer.get(key, "杀手专属力量。")
            ic_fn = st.power_icon_by_killer.get(key, "")
            ic_p = str(st.icons_dir / "powers" / ic_fn) if ic_fn else ""
            # Also list this killer's dedicated add-ons count
            k_addons = [
                it.name
                for sn, it in st.addons_by_short.items()
                if st.addon_killer_by_short.get(sn, "").lower() == str(key).lower()
            ]
            stats = [f"所属杀手：{k_zh} ({key})"]
            if k_addons:
                stats.append(f"专属配件：{len(k_addons)} 件（可切至「全部配件」搜索杀手名查看）")
            self._render_card(p_zh, f"杀手力量 · {p_name} · {k_zh}", ic_p, stats, p_desc)
        elif kind == "survivor_char":
            surv = st.survivors_by_id.get(key)
            if surv is None:
                return
            ic_p = surv.portrait_path or surv.icon_path
            perk_lines = []
            for ab in surv.abilities:
                perk_lines.append(f"【{ab.name}】\n{ab.description}")
            desc = "\n\n".join(perk_lines) if perk_lines else "逃生者角色。"
            stats = [f"专属传承技能：{len(surv.abilities)} 个"]
            self._render_card(surv.name, surv.english_name, ic_p, stats, desc)
        elif kind == "item":
            it = st.items_by_short.get(key)
            if it is None:
                return
            self._render_card(it.name, it.english_name, it.icon_path, it.stats, it.description)
        else:
            it = st.addons_by_short.get(key)
            if it is None:
                return
            self._render_card(it.name, it.english_name, it.icon_path, it.stats, it.description)

    def _render_card(self, title: str, subtitle: str, icon_path: str, stats: list[str], desc: str) -> None:
        hdr = QHBoxLayout()
        hdr.setSpacing(12)
        if icon_path and Path(icon_path).exists():
            pm = QPixmap(icon_path).scaled(64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            ic = QLabel()
            ic.setPixmap(pm)
            ic.setFixedSize(72, 72)
            ic.setAlignment(Qt.AlignmentFlag.AlignCenter)
            ic.setStyleSheet("background-color:#261830; border:1px solid #9652B8; border-radius:8px;")
            hdr.addWidget(ic)
        tb = QVBoxLayout()
        t_lbl = QLabel(f"<b style='font-size:20px; color:#F6E3BA;'>{html.escape(title)}</b>")
        tb.addWidget(t_lbl)
        if subtitle:
            s_lbl = QLabel(f"<span style='color:#C29CE6; font-size:13.5px;'>{html.escape(subtitle)}</span>")
            s_lbl.setWordWrap(True)
            tb.addWidget(s_lbl)
        hdr.addLayout(tb, 1)
        self._detail_lay.addLayout(hdr)

        if stats:
            st_lbl = QLabel(
                f"<span style='color:#8DD1FF; font-size:14px;'>{html.escape('  |  '.join(stats))}</span>"
            )
            st_lbl.setWordWrap(True)
            self._detail_lay.addWidget(st_lbl)

        body = QLabel(f"<div style='font-size:15px; line-height:1.55; color:#E4ECF7;'>{html.escape(desc).replace(chr(10), '<br>')}</div>")
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._detail_lay.addWidget(body)
