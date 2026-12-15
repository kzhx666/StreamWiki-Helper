"""Interactive TFT / JCC (云顶之弈 & 金铲铲之战) Champions, Traits & Item Recipes Query Tab.

Solves 3D board hero lookup effortlessly:
- Automatically receives the live active traits detected on the left Trait Panel!
- One-click active-trait filter pills show ONLY the champions belonging to the streamer's current comp
- Filter by Cost (1~5费), Category (棋子技能 / 羁绊效果 / 装备与合成), or keyword search
- Shows crystal-clear 1/2/3-star scaling, full skill details, trait rosters, and item synthesis formulas
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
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

from src.core.models import AugmentInfo, HeroInfo, ItemInfo, TraitInfo
from src.games.jcc.data_sync import JccDataStore
from src.games.tft.data_sync import TftDataStore

COST_COLORS = {
    1: "#B9C5D6",
    2: "#5CD685",
    3: "#5BA8F5",
    4: "#C678DD",
    5: "#F0B94B",
}


class TftRosterTab(QWidget):
    """Interactive query center for 云顶之弈 / 金铲铲之战 champions, traits, and equipment formulas."""

    def __init__(
        self,
        get_store_fn: Callable[[], TftDataStore],
        on_sync_requested: Callable[[], None],
        title_prefix: str = "云顶之弈",
        is_jcc: bool = False,
        on_jcc_season_selected: Optional[Callable[[str], None]] = None,
        on_jcc_catalog_refresh: Optional[Callable[[], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._get_store = get_store_fn
        self._on_sync_requested = on_sync_requested
        self._title_prefix = title_prefix
        self._is_jcc = is_jcc
        self._on_jcc_season_selected = on_jcc_season_selected
        self._on_jcc_catalog_refresh = on_jcc_catalog_refresh
        self._cmb_season: Optional[QComboBox] = None

        self._view_mode: str = "heroes"  # "heroes" | "traits" | "items" | "augments"
        self._cost_filter: int = 0  # 0 = all, 1..5 = cost tier
        self._trait_filter: str = ""  # active trait name filter
        self._live_traits: list[str] = []

        self._build_ui()
        self.refresh_data()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        # Top bar: mode buttons + season tag + sync button
        top = QHBoxLayout()
        top.setSpacing(6)
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        for key, lbl in (
            ("heroes", "棋子技能与属性"),
            ("traits", "羁绊效果大全"),
            ("items", "装备与合成公式"),
            ("augments", "海克斯强化"),
        ):
            btn = QPushButton(lbl)
            btn.setCheckable(True)
            btn.setChecked(key == "heroes")
            btn.setStyleSheet(
                "QPushButton { padding: 5px 12px; font-weight: 600; font-size: 12px; }"
                "QPushButton:checked { background-color: #18293D; border-color: #38BDF8; color: #E0F2FE; }"
            )
            btn.clicked.connect(lambda _c, k=key: self._set_mode(k))
            self._mode_group.addButton(btn)
            top.addWidget(btn)

        top.addStretch(1)
        self._lbl_season = QLabel("")
        self._lbl_season.setStyleSheet("color: #8CA0BC; font-size: 13px;")
        top.addWidget(self._lbl_season)

        btn_sync = QPushButton(f"更新{self._title_prefix}数据")
        btn_sync.clicked.connect(self._on_sync_requested)
        top.addWidget(btn_sync)
        root.addLayout(top)

        # JCC-exclusive live Season & Returning-Event Switcher bar!
        if self._is_jcc:
            jcc_bar = QFrame()
            jcc_bar.setObjectName("Card")
            jb_lay = QHBoxLayout(jcc_bar)
            jb_lay.setContentsMargins(8, 5, 8, 5)
            jb_lay.setSpacing(6)
            jb_lay.addWidget(QLabel("<b style='color:#62B5FF;'>金铲铲赛季 / 返场活动：</b>"))
            self._cmb_season = QComboBox()
            self._cmb_season.setMinimumWidth(290)
            self._cmb_season.currentIndexChanged.connect(self._on_season_combo_changed)
            jb_lay.addWidget(self._cmb_season, 1)
            btn_ref_cat = QPushButton("刷新最新返场活动目录")
            btn_ref_cat.clicked.connect(self._on_refresh_catalog_clicked)
            jb_lay.addWidget(btn_ref_cat)
            root.addWidget(jcc_bar)

        # Live active traits quick-filter strip (auto-populated from live screen!)
        self._live_bar = QFrame()
        self._live_bar.setObjectName("Card")
        lb_lay = QHBoxLayout(self._live_bar)
        lb_lay.setContentsMargins(8, 5, 8, 5)
        lb_lay.setSpacing(6)
        lbl_live = QLabel("<b style='color:#F3CF86;'>当前画面激活羁绊（点击速查棋子）：</b>")
        lbl_live.setStyleSheet("font-size: 13px;")
        lb_lay.addWidget(lbl_live)
        self._live_pills_lay = QHBoxLayout()
        self._live_pills_lay.setSpacing(5)
        lb_lay.addLayout(self._live_pills_lay)
        lb_lay.addStretch(1)
        self._btn_clear_trait = QPushButton("全部羁绊")
        self._btn_clear_trait.setStyleSheet("padding: 2px 8px; font-size: 12px;")
        self._btn_clear_trait.clicked.connect(lambda: self._set_trait_filter(""))
        lb_lay.addWidget(self._btn_clear_trait)
        root.addWidget(self._live_bar)

        # Search + cost filter row
        flt = QHBoxLayout()
        flt.setSpacing(6)
        self._edit_search = QLineEdit()
        self._edit_search.setPlaceholderText("搜索棋子 / 羁绊 / 装备名称（例如：凯隐、五杀乐队、无尽之刃、大棒）...")
        self._edit_search.textChanged.connect(self._rebuild_list)
        flt.addWidget(self._edit_search, 1)

        self._cost_bar = QWidget()
        c_lay = QHBoxLayout(self._cost_bar)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(4)
        self._cost_group = QButtonGroup(self)
        self._cost_group.setExclusive(True)
        for c_val, c_lbl in ((0, "全费"), (1, "1费"), (2, "2费"), (3, "3费"), (4, "4费"), (5, "5费+")):
            b = QPushButton(c_lbl)
            b.setCheckable(True)
            b.setChecked(c_val == 0)
            b.setStyleSheet(
                "QPushButton { padding: 4px 8px; font-size: 12.5px; }"
                "QPushButton:checked { background-color: #3B4E6B; border-color: #D8A85A; color: #F6E3BA; }"
            )
            b.clicked.connect(lambda _ch, v=c_val: self._set_cost_filter(v))
            self._cost_group.addButton(b)
            c_lay.addWidget(b)
        flt.addWidget(self._cost_bar)
        root.addLayout(flt)

        # Split body: left selectable list + right rich detail card
        body = QHBoxLayout()
        body.setSpacing(10)

        self._list = QListWidget()
        self._list.setMinimumWidth(260)
        self._list.setMaximumWidth(320)
        self._list.setStyleSheet(
            "QListWidget { font-size: 14px; } QListWidget::item { padding: 6px 8px; }"
        )
        self._list.currentItemChanged.connect(self._on_item_selected)
        body.addWidget(self._list)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._detail_box = QWidget()
        self._detail_lay = QVBoxLayout(self._detail_box)
        self._detail_lay.setContentsMargins(10, 8, 10, 8)
        self._detail_lay.setSpacing(8)
        self._detail_lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(self._detail_box)
        body.addWidget(scroll, 1)

        root.addLayout(body, 1)
        self._rebuild_live_pills()

    def set_live_traits(self, trait_names: list[str]) -> None:
        cleaned = [t for t in trait_names if t]
        if cleaned == self._live_traits:
            return
        self._live_traits = cleaned
        self._rebuild_live_pills()

    def _rebuild_live_pills(self) -> None:
        while self._live_pills_lay.count():
            item = self._live_pills_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not self._live_traits:
            hint = QLabel(f"<span style='color:#7E91AD; font-size:12.5px;'>等待识别{self._title_prefix}对局画面...</span>")
            self._live_pills_lay.addWidget(hint)
            return

        for tn in self._live_traits[:7]:
            btn = QPushButton(tn)
            active = tn == self._trait_filter
            btn.setStyleSheet(
                "QPushButton { padding: 2px 9px; font-size: 12.5px; border-radius: 4px; "
                + (
                    "background-color: #4A3818; border: 1px solid #F0B94B; color: #FFE8A3; font-weight: 700; }"
                    if active
                    else "background-color: #1D283A; border: 1px solid #3C506E; color: #DCE6F5; }"
                )
            )
            btn.clicked.connect(lambda _c, name=tn: self._set_trait_filter(name))
            self._live_pills_lay.addWidget(btn)

    def _set_mode(self, mode: str) -> None:
        self._view_mode = mode
        self._cost_bar.setVisible(mode == "heroes")
        self._live_bar.setVisible(mode in ("heroes", "traits"))
        self._rebuild_list()

    def _set_cost_filter(self, cost: int) -> None:
        self._cost_filter = cost
        self._rebuild_list()

    def _set_trait_filter(self, trait_name: str) -> None:
        self._trait_filter = "" if (trait_name and trait_name == self._trait_filter) else trait_name
        if self._trait_filter and self._view_mode == "items":
            self._view_mode = "heroes"
        self._rebuild_live_pills()
        self._rebuild_list()

    def _on_season_combo_changed(self) -> None:
        if self._cmb_season is None or self._on_jcc_season_selected is None:
            return
        key = str(self._cmb_season.currentData() or "")
        if key:
            self._on_jcc_season_selected(key)

    def _on_refresh_catalog_clicked(self) -> None:
        if self._on_jcc_catalog_refresh is not None:
            self._on_jcc_catalog_refresh()

    def refresh_season_dropdown(self) -> None:
        if self._cmb_season is None:
            return
        st = self._get_store()
        if not isinstance(st, JccDataStore):
            return
        seasons = st.list_seasons(limit=24)
        self._cmb_season.blockSignals(True)
        self._cmb_season.clear()
        for entry in seasons:
            cached_mark = " ✓" if st.is_season_cached(entry.key) else ""
            self._cmb_season.addItem(f"{entry.display_label()}{cached_mark}", entry.key)
        idx = self._cmb_season.findData(st.active_season_key)
        if idx >= 0:
            self._cmb_season.setCurrentIndex(idx)
        self._cmb_season.blockSignals(False)

    def refresh_data(self) -> None:
        st = self._get_store()
        if not st.heroes and st.db_json_path.exists():
            st.load()
        if self._is_jcc:
            self.refresh_season_dropdown()
        if st.season or st.version:
            self._lbl_season.setText(
                f"{st.season} (v{st.version}) · {len(st.heroes)}棋子 / {len(st.traits_by_id)}羁绊 / "
                f"{len(st.items_by_short)}装备 / {len(st.augments_by_id)}海克斯"
            )
        else:
            self._lbl_season.setText(f"尚未同步{self._title_prefix}数据")
        self._rebuild_list()

    def _rebuild_list(self) -> None:
        st = self._get_store()
        kw = self._edit_search.text().strip().lower()
        self._list.clear()

        if self._view_mode == "heroes":
            heroes = sorted(st.heroes.values(), key=lambda h: (st.hero_costs.get(h.id, 1), h.name))
            for h in heroes:
                cost = st.hero_costs.get(h.id, 1)
                tnames = st.hero_trait_names.get(h.id, [])
                if self._cost_filter > 0:
                    if self._cost_filter == 5:
                        if cost < 5:
                            continue
                    elif cost != self._cost_filter:
                        continue
                if self._trait_filter and self._trait_filter not in tnames:
                    continue
                if kw:
                    hay = f"{h.name} {h.english_name} {' '.join(tnames)} {h.abilities[0].name if h.abilities else ''}".lower()
                    if kw not in hay:
                        continue
                item = QListWidgetItem(f"[{cost}费] {h.name}  ({ '/'.join(tnames) })")
                item.setData(Qt.ItemDataRole.UserRole, ("hero", h.id))
                if h.portrait_path and Path(h.portrait_path).exists():
                    item.setIcon(QIcon(h.portrait_path))
                self._list.addItem(item)

        elif self._view_mode == "traits":
            traits = sorted(st.traits_by_id.values(), key=lambda t: (t.kind, t.name))
            for tr in traits:
                if self._trait_filter and tr.name != self._trait_filter:
                    continue
                if kw:
                    champs_str = " ".join(c.get("name", "") for c in tr.champions)
                    if kw not in f"{tr.name} {tr.kind} {tr.description} {champs_str}".lower():
                        continue
                item = QListWidgetItem(f"[{tr.kind}] {tr.name}  ({len(tr.champions)}位棋子)")
                item.setData(Qt.ItemDataRole.UserRole, ("trait", tr.id))
                if tr.icon_path and Path(tr.icon_path).exists():
                    item.setIcon(QIcon(tr.icon_path))
                self._list.addItem(item)

        elif self._view_mode == "augments":
            tier_ord = {"棱彩": 0, "黄金": 1, "白银": 2}
            augs = sorted(st.augments_by_id.values(), key=lambda a: (tier_ord.get(a.tier, 9), a.name))
            for aug in augs:
                if kw and kw not in f"{aug.name} {aug.tier} {aug.description}".lower():
                    continue
                item = QListWidgetItem(f"[{aug.tier}] {aug.name}")
                item.setData(Qt.ItemDataRole.UserRole, ("augment", aug.id))
                if aug.icon_path and Path(aug.icon_path).exists():
                    item.setIcon(QIcon(aug.icon_path))
                self._list.addItem(item)

        else:
            items = sorted(
                st.items_by_short.values(),
                key=lambda i: (st.item_type_by_short.get(i.short_name, "9"), i.name),
            )
            for it in items:
                if kw:
                    hay = f"{it.name} {' '.join(it.stats)} {it.description}".lower()
                    if kw not in hay:
                        continue
                tag = it.stats[0].replace("分类：", "") if it.stats else "装备"
                item = QListWidgetItem(f"[{tag}] {it.name}")
                item.setData(Qt.ItemDataRole.UserRole, ("item", it.short_name))
                if it.icon_path and Path(it.icon_path).exists():
                    item.setIcon(QIcon(it.icon_path))
                self._list.addItem(item)

        if self._list.count() > 0:
            self._list.setCurrentRow(0)
        else:
            self._clear_detail("暂无匹配条目，可清空搜索条件或点击右上角更新最新赛季数据。")

    def _clear_detail(self, placeholder: str = "") -> None:
        while self._detail_lay.count():
            it = self._detail_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
        if placeholder:
            lbl = QLabel(f"<span style='color:#8CA0BC; font-size:15px;'>{html.escape(placeholder)}</span>")
            lbl.setWordWrap(True)
            self._detail_lay.addWidget(lbl)

    def _on_item_selected(self, current: Optional[QListWidgetItem], _prev: Optional[QListWidgetItem]) -> None:
        if current is None:
            return
        data = current.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        kind, key = data
        st = self._get_store()
        if kind == "hero":
            h = st.heroes.get(int(key))
            if h is not None:
                self._render_hero_detail(h, st)
        elif kind == "trait":
            tr = st.traits_by_id.get(str(key))
            if tr is not None:
                self._render_trait_detail(tr)
        elif kind == "item":
            it = st.items_by_short.get(str(key))
            if it is not None:
                self._render_item_detail(it)
        elif kind == "augment":
            aug = st.augments_by_id.get(str(key))
            if aug is not None:
                self._render_augment_detail(aug)

    def _render_hero_detail(self, h: HeroInfo, st: TftDataStore) -> None:
        self._clear_detail()
        cost = st.hero_costs.get(h.id, 1)
        cc = COST_COLORS.get(cost, "#F0B94B")
        tnames = st.hero_trait_names.get(h.id, [])

        hdr = QWidget()
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(12)
        pic = QLabel()
        pic.setFixedSize(76, 76)
        if h.portrait_path and Path(h.portrait_path).exists():
            pm = QPixmap(h.portrait_path).scaled(76, 76, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
            pic.setPixmap(pm)
        pic.setStyleSheet(f"border: 2px solid {cc}; border-radius: 6px;")
        hl.addWidget(pic)

        tcol = QVBoxLayout()
        tcol.addWidget(
            QLabel(
                f"<b style='font-size:21px; color:#F6E3BA;'>{html.escape(h.name)}</b> "
                f"<b style='font-size:16px; color:{cc};'>[{cost}费]</b>"
            )
        )
        tcol.addWidget(QLabel(f"<span style='color:#8EC4F5; font-size:15px;'>羁绊：{' / '.join(tnames) or '无'}</span>"))
        tcol.addWidget(QLabel(f"<span style='color:#9EB1CC; font-size:14px;'>{html.escape(h.attack_type)}</span>"))
        hl.addLayout(tcol, 1)
        self._detail_lay.addWidget(hdr)

        life_d = st.hero_life_data.get(h.id) or str(h.base_health)
        atk_d = st.hero_attack_data.get(h.id) or str(h.damage_min)
        mana_d = f"{h.agi_base} / {h.base_mana}" if h.base_mana > 0 else "无蓝条"
        stats_lbl = QLabel(
            f"<b style='color:#F3CF86;'>1/2/3★生命：</b>{html.escape(life_d)} &nbsp;&nbsp; "
            f"<b style='color:#F3CF86;'>1/2/3★攻击：</b>{html.escape(atk_d)}<br>"
            f"<b style='color:#61AFEF;'>法力：</b>{html.escape(mana_d)} &nbsp;&nbsp; "
            f"<b style='color:#9EB1CC;'>护甲/魔抗：</b>{int(h.armor)} / {h.move_speed} &nbsp;&nbsp; "
            f"<b style='color:#9EB1CC;'>攻速/射程：</b>{h.str_gain:.2f} / {h.attack_range}格"
        )
        stats_lbl.setWordWrap(True)
        stats_lbl.setStyleSheet("font-size: 15px; padding: 8px 10px; background-color: rgba(255,255,255,10); border-radius: 6px;")
        self._detail_lay.addWidget(stats_lbl)

        if h.abilities:
            ab = h.abilities[0]
            box = QFrame()
            box.setStyleSheet("QFrame { background-color: rgba(15, 22, 34, 210); border-left: 3px solid #D8A85A; border-radius: 5px; }")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(12, 10, 12, 10)
            bl.setSpacing(6)
            bl.addWidget(QLabel(f"<b style='font-size:17px; color:#F2D79B;'>[{html.escape(ab.damage_type or '技能')}] {html.escape(ab.name)}</b>"))
            desc = QLabel(html.escape(ab.description).replace("\n", "<br>"))
            desc.setWordWrap(True)
            desc.setStyleSheet("font-size: 15.5px; color: #EDF2FA; background: transparent;")
            bl.addWidget(desc)
            self._detail_lay.addWidget(box)

    def _render_trait_detail(self, tr: TraitInfo) -> None:
        self._clear_detail()
        hdr = QWidget()
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(10)
        pic = QLabel()
        pic.setFixedSize(56, 56)
        pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if tr.icon_path and Path(tr.icon_path).exists():
            pm = QPixmap(tr.icon_path).scaled(42, 42, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            pic.setPixmap(pm)
        pic.setStyleSheet("background-color: #202B3D; border: 1px solid #D8A85A; border-radius: 8px;")
        hl.addWidget(pic)
        hl.addWidget(
            QLabel(
                f"<b style='font-size:21px; color:#F6E3BA;'>{html.escape(tr.name)}</b><br>"
                f"<span style='color:#8EC4F5; font-size:14.5px;'>{html.escape(tr.kind)} · 共 {len(tr.champions)} 位棋子</span>"
            ),
            1,
        )
        self._detail_lay.addWidget(hdr)

        if tr.description:
            d = QLabel(html.escape(tr.description).replace("\n", "<br>"))
            d.setWordWrap(True)
            d.setStyleSheet("font-size: 15.5px; color: #EDF2FA;")
            self._detail_lay.addWidget(d)

        if tr.levels:
            lv_box = QFrame()
            lv_box.setStyleSheet("QFrame { background-color: rgba(20, 32, 48, 200); border-left: 3px solid #D8A85A; border-radius: 5px; }")
            ll = QVBoxLayout(lv_box)
            ll.setContentsMargins(10, 8, 10, 8)
            for k, eff in tr.levels:
                pre = "" if eff.strip().startswith(f"({k})") else f"({k}) "
                row = QLabel(f"<b style='color:#F3CF86;'>{html.escape(pre)}</b>{html.escape(eff)}")
                row.setWordWrap(True)
                row.setStyleSheet("font-size: 15px; background: transparent;")
                ll.addWidget(row)
            self._detail_lay.addWidget(lv_box)

        if tr.champions:
            lines = []
            for c in tr.champions:
                cc = COST_COLORS.get(int(c.get("cost", 1)), "#F0B94B")
                lines.append(
                    f"<b style='color:{cc};'>[{html.escape(str(c.get('cost', '1')))}费] {html.escape(c.get('name', ''))}</b>"
                    f" <span style='color:#93A4BE;'>({html.escape(c.get('skill', ''))})</span>"
                )
            cl = QLabel("<b style='color:#7EC8FF;'>◆ 所属棋子：</b><br>" + "<br>".join(lines))
            cl.setWordWrap(True)
            cl.setStyleSheet("font-size: 15px; padding: 8px 10px; background-color: rgba(12, 18, 28, 200); border-radius: 5px;")
            self._detail_lay.addWidget(cl)

    def _render_item_detail(self, it: ItemInfo) -> None:
        self._clear_detail()
        hdr = QWidget()
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(10)
        pic = QLabel()
        pic.setFixedSize(64, 64)
        if it.icon_path and Path(it.icon_path).exists():
            pm = QPixmap(it.icon_path).scaled(64, 64, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
            pic.setPixmap(pm)
        pic.setStyleSheet("border: 1px solid #D8A85A; border-radius: 6px;")
        hl.addWidget(pic)
        hl.addWidget(
            QLabel(
                f"<b style='font-size:21px; color:#F6E3BA;'>{html.escape(it.name)}</b><br>"
                f"<span style='color:#8EC4F5; font-size:14.5px;'>{' &nbsp;|&nbsp; '.join(html.escape(s) for s in it.stats)}</span>"
            ),
            1,
        )
        self._detail_lay.addWidget(hdr)

        if it.description:
            d = QLabel(html.escape(it.description).replace("\n", "<br>"))
            d.setWordWrap(True)
            d.setStyleSheet("font-size: 16px; color: #EDF2FA; padding: 8px 10px; background-color: rgba(15,22,34,210); border-left: 3px solid #D8A85A; border-radius: 5px;")
            self._detail_lay.addWidget(d)

        if it.notes:
            n = QLabel("<br>".join(html.escape(x) for x in it.notes))
            n.setWordWrap(True)
            n.setStyleSheet("font-size: 15px; color: #B8D5F5; padding: 6px 8px;")
            self._detail_lay.addWidget(n)

    def _render_augment_detail(self, aug: AugmentInfo) -> None:
        self._clear_detail()
        tc = {"白银": "#C6D3E6", "黄金": "#F3CF86", "棱彩": "#E28CFF"}.get(aug.tier, "#F3CF86")
        hdr = QWidget()
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(10)
        pic = QLabel()
        pic.setFixedSize(64, 64)
        if aug.icon_path and Path(aug.icon_path).exists():
            pm = QPixmap(aug.icon_path).scaled(
                64, 64, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation
            )
            pic.setPixmap(pm)
        pic.setStyleSheet(f"border: 2px solid {tc}; border-radius: 7px;")
        hl.addWidget(pic)
        hl.addWidget(
            QLabel(
                f"<b style='font-size:21px; color:#F6E3BA;'>{html.escape(aug.name)}</b><br>"
                f"<b style='color:{tc}; font-size:15px;'>海克斯强化符文 · {html.escape(aug.tier)}阶</b>"
            ),
            1,
        )
        self._detail_lay.addWidget(hdr)
        if aug.description:
            d = QLabel(html.escape(aug.description).replace("\n", "<br>"))
            d.setWordWrap(True)
            d.setStyleSheet(
                f"font-size: 16px; color: #EDF2FA; padding: 10px 12px; background-color: rgba(15,22,34,210); border-left: 3px solid {tc}; border-radius: 5px;"
            )
            self._detail_lay.addWidget(d)
