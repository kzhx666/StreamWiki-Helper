"""Unified Minimalist Encyclopedia Tab for DOTA 2 & League of Legends (Heroes, Skills, Items, Neutral Items & Creep Skills)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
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

from src.core.models import AbilityInfo, AugmentInfo, HeroInfo, ItemInfo
from src.games.dota2.aliases import format_hero_search_label, hero_matches_query
from src.games.lol.aliases import format_lol_hero_label, lol_hero_matches_query

NEUTRAL_TIER_COLORS = {
    1: "#94A3B8",
    2: "#4ADE80",
    3: "#60A5FA",
    4: "#C084FC",
    5: "#FBBF24",
}

AUGMENT_TIER_COLORS = {
    "白银": "#CBD5E1",
    "黄金": "#F5B841",
    "棱彩": "#E879F9",
}


def _load_pixmap(path: str, w: int, h: int) -> QPixmap:
    pm = QPixmap()
    if path and Path(path).exists():
        pm.load(path)
    if not pm.isNull():
        return pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    fb = QPixmap(w, h)
    fb.fill(QColor(24, 30, 44))
    return fb


def _load_icon(path: str) -> QIcon:
    if path and Path(path).exists():
        ic = QIcon(path)
        if not ic.isNull():
            return ic
    return QIcon()


class MobaEncyclopediaTab(QWidget):
    """Complete searchable encyclopedia for DOTA 2 (Heroes, Shop Items, Neutral Items, Creep Skills) & LoL (Heroes, Items)."""

    def __init__(
        self,
        game_id: str,  # "dota2" | "lol" | "valorant" | "hearthstone"
        get_heroes_fn: Callable[[], list[HeroInfo]],
        get_items_fn: Callable[[], list[ItemInfo]],
        get_neutral_abilities_fn: Optional[Callable[[], list[AbilityInfo]]] = None,
        get_augments_fn: Optional[Callable[[], list[AugmentInfo]]] = None,
        get_skins_fn: Optional[Callable[[], list[dict]]] = None,
        on_lock_hero: Optional[Callable[[HeroInfo], None]] = None,
        on_unlock_hero: Optional[Callable[[], None]] = None,
        on_preview_hero: Optional[Callable[[HeroInfo], None]] = None,
        on_preview_ability: Optional[Callable[[AbilityInfo, HeroInfo], None]] = None,
        on_sync_requested: Optional[Callable[[], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._game_id = game_id
        self._is_dota2 = game_id == "dota2"
        self._is_lol = game_id == "lol"
        self._is_valorant = game_id == "valorant"
        self._is_hearthstone = game_id == "hearthstone"
        self._get_heroes = get_heroes_fn
        self._get_items = get_items_fn
        self._get_neutral_abilities = get_neutral_abilities_fn
        self._get_augments = get_augments_fn
        self._get_skins = get_skins_fn
        self._on_lock_hero = on_lock_hero
        self._on_unlock_hero = on_unlock_hero
        self._on_preview_hero = on_preview_hero
        self._on_preview_ability = on_preview_ability
        self._on_sync_requested = on_sync_requested

        self._view_mode = "heroes"  # "heroes" | "items" | "neutral_items" | "neutral_abilities" | "augments"
        self._tier_filter = 0  # 0=all, 1..5 for Dota 2 neutral items
        self._aug_tier_filter = ""  # ""=all, "棱彩" | "黄金" | "白银"
        self._selected_hero: Optional[HeroInfo] = None

        self._build_ui()
        self.refresh_data()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        # Top mode switcher + stats + sync button
        top = QHBoxLayout()
        top.setSpacing(6)
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        if self._is_dota2:
            modes = (
                ("heroes", "英雄与技能"),
                ("items", "商店装备"),
                ("neutral_items", "中立物品"),
                ("neutral_abilities", "野怪技能(末日)"),
            )
            accent_bg, accent_bd, accent_fg = "#2D1D1E", "#E84C44", "#FEE2E2"
        elif self._is_valorant:
            modes = (
                ("heroes", "特工与技能"),
                ("items", "武器伤害"),
                ("skins", "枪械与刀具皮肤"),
            )
            accent_bg, accent_bd, accent_fg = "#2E151B", "#FF4655", "#FFE4E6"
        elif self._is_hearthstone:
            modes = (
                ("heroes", "战棋 / 对战英雄"),
                ("items", "随从与法术图鉴"),
            )
            accent_bg, accent_bd, accent_fg = "#2B2212", "#F5B841", "#FEF3C7"
        else:
            modes = (
                ("heroes", "英雄与技能"),
                ("items", "装备图鉴"),
                ("augments", "大乱斗海克斯"),
            )
            accent_bg, accent_bd, accent_fg = "#2B2416", "#D4A84E", "#FEF3C7"

        for key, lbl in modes:
            btn = QPushButton(lbl)
            btn.setCheckable(True)
            btn.setChecked(key == "heroes")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { padding: 5px 12px; font-weight: 600; font-size: 12px; }"
                f"QPushButton:checked {{ background-color: {accent_bg}; border-color: {accent_bd}; color: {accent_fg}; }}"
            )
            btn.clicked.connect(lambda _c=False, k=key: self._set_mode(k))
            self._mode_group.addButton(btn)
            top.addWidget(btn)

        top.addStretch(1)
        self._lbl_stat = QLabel("")
        self._lbl_stat.setStyleSheet("color: #7E8CA3; font-size: 12px;")
        top.addWidget(self._lbl_stat)

        if self._on_unlock_hero is not None:
            self._btn_unlock = QPushButton("取消英雄锁定")
            self._btn_unlock.setObjectName("GhostBtn")
            self._btn_unlock.setCursor(Qt.CursorShape.PointingHandCursor)
            self._btn_unlock.clicked.connect(self._on_unlock_hero)
            top.addWidget(self._btn_unlock)
        else:
            self._btn_unlock = None

        if self._on_sync_requested is not None:
            btn_sync = QPushButton("更新数据")
            btn_sync.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_sync.clicked.connect(self._on_sync_requested)
            top.addWidget(btn_sync)
        root.addLayout(top)

        # Tier filter strip (visible ONLY in DOTA 2 Neutral Items mode)
        self._tier_bar = QWidget()
        tb_lay = QHBoxLayout(self._tier_bar)
        tb_lay.setContentsMargins(0, 0, 0, 0)
        tb_lay.setSpacing(6)
        lbl_t = QLabel("品阶筛选：")
        lbl_t.setStyleSheet("color: #7E8CA3; font-size: 12px;")
        tb_lay.addWidget(lbl_t)
        self._tier_group = QButtonGroup(self)
        self._tier_group.setExclusive(True)
        for t_val, t_lbl in ((0, "全部"), (1, "1阶"), (2, "2阶"), (3, "3阶"), (4, "4阶"), (5, "5阶")):
            tb = QPushButton(t_lbl)
            tb.setCheckable(True)
            tb.setChecked(t_val == 0)
            tb.setCursor(Qt.CursorShape.PointingHandCursor)
            tc = NEUTRAL_TIER_COLORS.get(t_val, "#DFAF5B")
            tb.setStyleSheet(
                "QPushButton { padding: 3px 10px; font-size: 12px; }"
                f"QPushButton:checked {{ background-color: #1F2636; border-color: {tc}; color: {tc}; font-weight: 600; }}"
            )
            tb.clicked.connect(lambda _c=False, tv=t_val: self._set_tier_filter(tv))
            self._tier_group.addButton(tb)
            tb_lay.addWidget(tb)
        tb_lay.addStretch(1)
        self._tier_bar.setVisible(False)
        root.addWidget(self._tier_bar)

        # Augment rarity filter strip (visible ONLY in LoL ARAM: Mayhem Hex Augments mode)
        self._aug_tier_bar = QWidget()
        ab_lay = QHBoxLayout(self._aug_tier_bar)
        ab_lay.setContentsMargins(0, 0, 0, 0)
        ab_lay.setSpacing(6)
        lbl_at = QLabel("品质筛选：")
        lbl_at.setStyleSheet("color: #7E8CA3; font-size: 12px;")
        ab_lay.addWidget(lbl_at)
        self._aug_tier_group = QButtonGroup(self)
        self._aug_tier_group.setExclusive(True)
        for t_key, t_lbl in (("", "全部"), ("棱彩", "棱彩"), ("黄金", "黄金"), ("白银", "白银")):
            abtn = QPushButton(t_lbl)
            abtn.setCheckable(True)
            abtn.setChecked(t_key == "")
            abtn.setCursor(Qt.CursorShape.PointingHandCursor)
            tc = AUGMENT_TIER_COLORS.get(t_key, "#DFAF5B")
            abtn.setStyleSheet(
                "QPushButton { padding: 3px 10px; font-size: 12px; }"
                f"QPushButton:checked {{ background-color: #1F2636; border-color: {tc}; color: {tc}; font-weight: 600; }}"
            )
            abtn.clicked.connect(lambda _c=False, tk=t_key: self._set_aug_tier_filter(tk))
            self._aug_tier_group.addButton(abtn)
            ab_lay.addWidget(abtn)
        ab_lay.addStretch(1)
        self._aug_tier_bar.setVisible(False)
        root.addWidget(self._aug_tier_bar)

        # Search input
        self._edit_search = QLineEdit()
        self._edit_search.textChanged.connect(self._rebuild_list)
        root.addWidget(self._edit_search)

        # Main split: left icon list + right rich scrollable detail panel
        body = QHBoxLayout()
        body.setSpacing(12)

        self._list = QListWidget()
        self._list.setMinimumWidth(268)
        self._list.setMaximumWidth(320)
        self._list.setIconSize(QSize(30, 22))
        self._list.currentItemChanged.connect(self._on_item_selected)
        body.addWidget(self._list)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._reset_detail_container()
        body.addWidget(self._scroll, 1)

        root.addLayout(body, 1)
        self._update_search_placeholder()

    def _reset_detail_container(self) -> None:
        """Atomically replace scroll content widget so previous cards NEVER ghost or overlap."""
        old = self._scroll.takeWidget()
        if old is not None:
            old.hide()
            old.setParent(None)
            old.deleteLater()
        self._detail_box = QWidget()
        self._detail_lay = QVBoxLayout(self._detail_box)
        self._detail_lay.setContentsMargins(12, 8, 12, 12)
        self._detail_lay.setSpacing(10)
        self._detail_lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._scroll.setWidget(self._detail_box)

    def _update_search_placeholder(self) -> None:
        if self._view_mode == "heroes":
            if self._is_dota2:
                self._edit_search.setPlaceholderText("搜索英雄中文 / 英文 / 简称（如：PA、DF、小牛、水人、末日、帕克、卡尔）...")
            elif self._is_valorant:
                self._edit_search.setPlaceholderText("搜索无畏契约特工中文 / 英文 / 定位（如：夜露、捷风、不死鸟、雷兹、决斗、哨卫）...")
            elif self._is_hearthstone:
                self._edit_search.setPlaceholderText("搜索炉石传说战棋/对战英雄（如：米尔豪斯、大范、雷诺、挂机的阿凯、吉安娜）...")
            else:
                self._edit_search.setPlaceholderText("搜索英雄中文 / 英文 / 简称（如：亚索、盲僧、VN、EZ、卡牌、TF、诺手）...")
        elif self._view_mode == "items":
            if self._is_dota2:
                self._edit_search.setPlaceholderText("搜索 DOTA 2 装备名称 / 属性 / 效果（如：黑皇杖、闪烁匕首、林肯、希瓦、刷新球）...")
            elif self._is_valorant:
                self._edit_search.setPlaceholderText("搜索无畏契约武器名称 / 类型（如：狂徒、幻影、冥驹、鬼魅、正义、判官）...")
            elif self._is_hearthstone:
                self._edit_search.setPlaceholderText("搜索炉石随从/法术/战棋卡牌（如：瑞文戴尔、布莱恩、铜须、圣盾、复生、战吼）...")
            else:
                self._edit_search.setPlaceholderText("搜索英雄联盟装备名称 / 属性 / 效果（如：无尽、中娅、三相、破败、饮血、幽梦）...")
        elif self._view_mode == "neutral_items":
            self._edit_search.setPlaceholderText("搜索中立物品名称或效果（如：寂灭、灵匣、永恒之盘、巨人之戒）...")
        elif self._view_mode == "augments":
            self._edit_search.setPlaceholderText("搜索大乱斗海克斯强化名称或效果（如：物理转魔法、有始有终、全能龙魂、升级：狂妄、闪光弹）...")
        elif self._view_mode == "skins":
            self._edit_search.setPlaceholderText("搜索无畏契约枪械/刀具皮肤（如：盖亚、掠夺、紫金、RGX、蝴蝶刀、爪刀、离火刃、狂徒、鬼魅、终极、传奇）...")
        else:
            self._edit_search.setPlaceholderText("搜索中立野怪技能（末日吞噬可用，如：战争践踏、飓风、风飑、河生光环、诱捕、冰甲）...")

    def _set_mode(self, mode: str) -> None:
        self._view_mode = mode
        self._tier_bar.setVisible(self._is_dota2 and mode == "neutral_items")
        self._aug_tier_bar.setVisible(self._is_lol and mode == "augments")
        if self._btn_unlock is not None:
            self._btn_unlock.setVisible(mode == "heroes")
        self._update_search_placeholder()
        self._rebuild_list()

    def _set_tier_filter(self, tier: int) -> None:
        self._tier_filter = tier
        self._rebuild_list()

    def _set_aug_tier_filter(self, tier: str) -> None:
        self._aug_tier_filter = tier
        self._rebuild_list()

    def refresh_data(self) -> None:
        heroes = self._get_heroes()
        items = self._get_items()
        if self._is_dota2:
            shop_cnt = sum(1 for it in items if it.neutral_tier < 0)
            neut_cnt = sum(1 for it in items if it.neutral_tier >= 0)
            na_cnt = len(self._get_neutral_abilities()) if self._get_neutral_abilities else 0
            self._lbl_stat.setText(f"{len(heroes)} 英雄 · {shop_cnt} 装备 · {neut_cnt} 中立 · {na_cnt} 野怪技能")
        elif self._is_valorant:
            sk_cnt = len(self._get_skins()) if self._get_skins else 0
            sk_tag = f" · {sk_cnt} 皮肤" if sk_cnt else ""
            self._lbl_stat.setText(f"{len(heroes)} 特工 · {len(items)} 武器{sk_tag}")
        elif self._is_hearthstone:
            self._lbl_stat.setText(f"{len(heroes)} 英雄 · {len(items)} 随从/法术")
        else:
            aug_cnt = len(self._get_augments()) if self._get_augments else 0
            aug_tag = f" · {aug_cnt} 海克斯" if aug_cnt else ""
            self._lbl_stat.setText(f"{len(heroes)} 英雄 · {len(items)} 装备{aug_tag}")
        self._rebuild_list()

    def _clear_detail(self) -> None:
        self._reset_detail_container()

    def _rebuild_list(self) -> None:
        kw = self._edit_search.text().strip().lower()
        self._list.clear()

        if self._view_mode == "heroes":
            self._list.setIconSize(QSize(34, 22) if self._is_dota2 else QSize(26, 26))
            for h in self._get_heroes():
                if kw:
                    if self._is_dota2:
                        matched = hero_matches_query(h, kw)
                    elif self._is_lol:
                        matched = lol_hero_matches_query(h, kw)
                    else:
                        hay = f"{h.name} {h.english_name} {h.short_name} {h.primary_attr} {h.attack_type}".lower()
                        matched = kw in hay
                    if not matched:
                        continue
                if self._is_dota2:
                    lbl = format_hero_search_label(h)
                elif self._is_lol:
                    lbl = format_lol_hero_label(h)
                else:
                    lbl = f"{h.name} · {h.primary_attr}" if h.primary_attr else h.name
                it = QListWidgetItem(lbl)
                ic = _load_icon(h.portrait_path or h.icon_path)
                if not ic.isNull():
                    it.setIcon(ic)
                it.setData(Qt.ItemDataRole.UserRole, ("hero", h))
                self._list.addItem(it)

        elif self._view_mode == "items":
            self._list.setIconSize(QSize(30, 22) if self._is_dota2 else QSize(26, 26))
            items = self._get_items()
            if self._is_dota2:
                items = [x for x in items if x.neutral_tier < 0]
            # Cap initial unfiltered Hearthstone list to 280 items for instant UI responsiveness (full search when typing!)
            max_rows = 280 if (self._is_hearthstone and not kw) else 600
            added = 0
            for obj in items:
                hay = f"{obj.name} {obj.english_name} {obj.short_name} {' '.join(obj.stats)} {obj.description}".lower()
                if kw and kw not in hay:
                    continue
                if self._is_valorant:
                    price_tag = f"  {obj.cost}誉币" if obj.cost > 0 else "  免费"
                elif self._is_hearthstone:
                    price_tag = f"  {obj.stats[0]}" if obj.stats else (f"  {obj.cost}费" if obj.cost > 0 else "")
                else:
                    price_tag = f"  {obj.cost}G" if obj.cost > 0 else ""
                it = QListWidgetItem(f"{obj.name}{price_tag}")
                ic = _load_icon(obj.icon_path)
                if not ic.isNull():
                    it.setIcon(ic)
                it.setData(Qt.ItemDataRole.UserRole, ("item", obj))
                self._list.addItem(it)
                added += 1
                if added >= max_rows:
                    break

        elif self._view_mode == "neutral_items":
            self._list.setIconSize(QSize(28, 22))
            items = [x for x in self._get_items() if x.neutral_tier >= 0]
            items.sort(key=lambda x: (x.neutral_tier, x.name))
            for obj in items:
                if self._tier_filter > 0 and obj.neutral_tier != self._tier_filter:
                    continue
                hay = f"{obj.name} {obj.english_name} {' '.join(obj.stats)} {obj.description}".lower()
                if kw and kw not in hay:
                    continue
                tier_lbl = f"[{obj.neutral_tier}阶]" if obj.neutral_tier > 0 else "[中立]"
                it = QListWidgetItem(f"{tier_lbl} {obj.name}")
                ic = _load_icon(obj.icon_path)
                if not ic.isNull():
                    it.setIcon(ic)
                it.setData(Qt.ItemDataRole.UserRole, ("item", obj))
                self._list.addItem(it)

        elif self._view_mode == "augments" and self._get_augments is not None:
            self._list.setIconSize(QSize(26, 26))
            for aug in self._get_augments():
                if self._aug_tier_filter and aug.tier != self._aug_tier_filter:
                    continue
                hay = f"{aug.name} {aug.id} {aug.tier} {aug.description}".lower()
                if kw and kw not in hay:
                    continue
                it = QListWidgetItem(f"[{aug.tier}] {aug.name}")
                ic = _load_icon(aug.icon_path)
                if not ic.isNull():
                    it.setIcon(ic)
                it.setData(Qt.ItemDataRole.UserRole, ("augment", aug))
                self._list.addItem(it)

        elif self._view_mode == "skins" and self._get_skins is not None:
            self._list.setIconSize(QSize(26, 26))
            tier_rank = {"终极": 5, "传奇": 4, "卓越": 3, "豪华": 2, "精选": 1}
            skins = sorted(self._get_skins(), key=lambda s: (-tier_rank.get(str(s.get("tier", "")), 0), str(s.get("name", ""))))
            max_sk = 300 if not kw else 600
            added = 0
            for sk in skins:
                hay = f"{sk.get('name', '')} {sk.get('weapon_name', '')} {sk.get('category', '')} {sk.get('tier', '')}".lower()
                if kw and kw not in hay:
                    continue
                t_lbl = sk.get("tier", "普通")
                it = QListWidgetItem(f"[{t_lbl}] {sk.get('name', '')}  · {sk.get('weapon_name', '')}")
                it.setData(Qt.ItemDataRole.UserRole, ("val_skin", sk))
                self._list.addItem(it)
                added += 1
                if added >= max_sk:
                    break

        elif self._view_mode == "neutral_abilities" and self._get_neutral_abilities is not None:
            self._list.setIconSize(QSize(26, 26))
            for ab in self._get_neutral_abilities():
                hay = f"{ab.name} {ab.internal_name} {ab.description}".lower()
                if kw and kw not in hay:
                    continue
                cd_tag = f"  CD:{ab.cooldowns}" if ab.cooldowns else ""
                it = QListWidgetItem(f"{ab.name}{cd_tag}")
                ic = _load_icon(ab.icon_path)
                if not ic.isNull():
                    it.setIcon(ic)
                it.setData(Qt.ItemDataRole.UserRole, ("neutral_ab", ab))
                self._list.addItem(it)

        if self._list.count() > 0:
            self._list.setCurrentRow(0)
        else:
            self._clear_detail()
            empty = QLabel("未找到匹配条目，请更换关键词或点击右上角「更新数据」")
            empty.setStyleSheet("color: #64748B; padding: 16px;")
            self._detail_lay.addWidget(empty)

    def _on_item_selected(self, current: Optional[QListWidgetItem], _prev) -> None:
        if current is None:
            return
        payload = current.data(Qt.ItemDataRole.UserRole)
        if not payload:
            return
        kind, obj = payload
        if kind == "hero":
            self._render_hero_detail(obj)
        elif kind == "item":
            self._render_item_detail(obj)
        elif kind == "neutral_ab":
            self._render_neutral_ability_detail(obj)
        elif kind == "augment":
            self._render_augment_detail(obj)
        elif kind == "val_skin":
            self._render_val_skin_detail(obj)

    def _render_val_skin_detail(self, sk: dict) -> None:
        self._clear_detail()
        tier_colors = {"终极": "#F5B841", "传奇": "#FB7185", "卓越": "#C084FC", "豪华": "#38BDF8", "精选": "#94A3B8"}
        t_name = str(sk.get("tier", "普通"))
        tc = tier_colors.get(t_name, "#CBD5E1")
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        lay.addWidget(
            QLabel(
                f"<b style='font-size:18px; color:#F8FAFC;'>{html.escape(str(sk.get('name', '')))}</b>  "
                f"<span style='color:{tc}; font-size:13px; font-weight:700;'>[{html.escape(t_name)}品质]</span>"
            )
        )
        lay.addWidget(
            QLabel(
                f"<span style='color:#94A3B8;'>所属武器：</span><b style='color:#E2E8F0;'>{html.escape(str(sk.get('weapon_name', '')))}</b>"
                f" &nbsp;·&nbsp; <span style='color:#94A3B8;'>类型：</span><span style='color:#CBD5E1;'>{html.escape(str(sk.get('category', '')))}</span>"
                f" &nbsp;·&nbsp; <span style='color:#94A3B8;'>炫彩款式：</span><b style='color:#F5B841;'>{int(sk.get('chromas_count', 1))} 款</b>"
            )
        )
        # Find parent weapon damage stats if loaded
        w_uuid = str(sk.get("weapon_uuid", ""))
        parent_w = next((w for w in self._get_items() if w.short_name == w_uuid), None)
        if parent_w is not None:
            if parent_w.stats:
                st_l = QLabel("<br>".join(f"<span style='color:#6EE7B7;'>{html.escape(s)}</span>" for s in parent_w.stats))
                st_l.setWordWrap(True)
                st_l.setStyleSheet("font-size: 13px; padding: 8px 10px; background: #0D1017; border-radius: 6px;")
                lay.addWidget(st_l)
            if parent_w.description:
                dl = QLabel(html.escape(parent_w.description).replace("\n", "<br>"))
                dl.setWordWrap(True)
                dl.setStyleSheet("color: #CBD5E1; font-size: 13px; line-height: 1.5;")
                lay.addWidget(dl)
        self._detail_lay.addWidget(card)

    def _render_hero_detail(self, hero: HeroInfo) -> None:
        self._selected_hero = hero
        self._clear_detail()

        # Header card: Portrait + Name + Base Stats + Quick Actions
        head_card = QFrame()
        head_card.setObjectName("Card")
        hc_lay = QVBoxLayout(head_card)
        hc_lay.setContentsMargins(14, 12, 14, 12)
        hc_lay.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setSpacing(12)
        ic_lbl = QLabel()
        pw, ph = (88, 50) if self._is_dota2 else (56, 56)
        ic_lbl.setPixmap(_load_pixmap(hero.portrait_path or hero.icon_path, pw, ph))
        ic_lbl.setFixedSize(pw, ph)
        ic_lbl.setStyleSheet("border: 1px solid #2C3548; border-radius: 6px; background: #0D1017;")
        top_row.addWidget(ic_lbl)

        meta_col = QVBoxLayout()
        meta_col.setSpacing(3)
        title = QLabel(
            f"<b style='font-size:16px; color:#F8FAFC;'>{html.escape(hero.name)}</b> "
            f"<span style='color:#7E8CA3; font-size:12px;'>{html.escape(hero.english_name)}</span>"
        )
        meta_col.addWidget(title)
        stat_parts = [f"{hero.primary_attr} · {hero.attack_type}"]
        if hero.base_health:
            stat_parts.append(f"生命 {hero.base_health}")
        if hero.base_mana:
            stat_parts.append(f"法力 {hero.base_mana}")
        if hero.damage_max:
            stat_parts.append(f"攻击 {hero.damage_min}-{hero.damage_max}")
        if hero.move_speed:
            stat_parts.append(f"移速 {hero.move_speed}")
        if hero.armor:
            stat_parts.append(f"护甲 {hero.armor}")
        stat_lbl = QLabel("  |  ".join(stat_parts))
        stat_lbl.setWordWrap(True)
        stat_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
        meta_col.addWidget(stat_lbl)
        top_row.addLayout(meta_col, 1)
        hc_lay.addLayout(top_row)

        # Quick action buttons
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        if self._on_lock_hero is not None:
            btn_lock = QPushButton("锁定为主视角英雄")
            btn_lock.setObjectName("PrimaryBtn")
            btn_lock.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_lock.clicked.connect(lambda _c=False, h=hero: self._on_lock_hero(h))
            act_row.addWidget(btn_lock)
        if self._on_preview_hero is not None:
            btn_prev = QPushButton("预览悬浮窗卡片")
            btn_prev.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_prev.clicked.connect(lambda _c=False, h=hero: self._on_preview_hero(h))
            act_row.addWidget(btn_prev)
        act_row.addStretch(1)
        hc_lay.addLayout(act_row)
        self._detail_lay.addWidget(head_card)

        # Facets (DOTA 2 命石)
        if hero.facets:
            f_card = QFrame()
            f_card.setObjectName("Card")
            fl = QVBoxLayout(f_card)
            fl.setContentsMargins(14, 10, 14, 10)
            fl.setSpacing(6)
            fl.addWidget(QLabel("<span style='color:#94A3B8; font-size:11px; font-weight:600;'>命石（Facets）</span>"))
            for fac in hero.facets:
                ft = QLabel(
                    f"<b style='color:#E2B765;'>{html.escape(fac.title)}</b>："
                    f"<span style='color:#CBD5E1;'>{html.escape(fac.description)}</span>"
                )
                ft.setWordWrap(True)
                ft.setStyleSheet("font-size: 12px;")
                fl.addWidget(ft)
            self._detail_lay.addWidget(f_card)

        # Abilities list (full Chinese descriptions + CD/Mana + Scepter/Shard + 1-click tooltip preview)
        for ab in hero.abilities:
            ab_card = QFrame()
            ab_card.setObjectName("Card")
            al = QVBoxLayout(ab_card)
            al.setContentsMargins(14, 10, 14, 10)
            al.setSpacing(6)

            ab_top = QHBoxLayout()
            ab_top.setSpacing(10)
            aic = QLabel()
            aic.setPixmap(_load_pixmap(ab.icon_path, 38, 38))
            aic.setFixedSize(38, 38)
            aic.setStyleSheet("border: 1px solid #2C3548; border-radius: 6px; background: #0D1017;")
            ab_top.addWidget(aic)

            if self._is_valorant:
                inm = (ab.internal_name or "").lower()
                tag = (
                    "C" if inm.endswith("_grenade")
                    else ("Q" if inm.endswith("_ability1")
                          else ("E" if inm.endswith("_ability2")
                                else ("X·终极" if inm.endswith("_ultimate") else "被动")))
                )
            elif self._is_hearthstone:
                tag = "英雄技能"
            else:
                tag = (
                    "先天"
                    if ab.is_innate
                    else ("神杖" if ab.is_granted_by_scepter else ("魔晶" if ab.is_granted_by_shard else "技能"))
                )
            tag_color = "#60A5FA" if tag in ("神杖", "魔晶") else ("#E2B765" if tag == "先天" else "#94A3B8")
            meta_bits = []
            if ab.cooldowns:
                meta_bits.append(f"冷却 {ab.cooldowns}s")
            if ab.mana_costs:
                meta_bits.append(f"消耗 {ab.mana_costs}")
            if ab.damage_type:
                meta_bits.append(ab.damage_type)
            if ab.pierces_immunity:
                meta_bits.append(f"无视魔免:{ab.pierces_immunity}")
            meta_str = " · ".join(meta_bits)

            ab_title_col = QVBoxLayout()
            ab_title_col.setSpacing(2)
            ab_title_col.addWidget(
                QLabel(
                    f"<span style='color:{tag_color}; font-size:11px; font-weight:600;'>[{tag}]</span> "
                    f"<b style='font-size:14px; color:#F8FAFC;'>{html.escape(ab.name)}</b>"
                )
            )
            if meta_str:
                ml = QLabel(meta_str)
                ml.setStyleSheet("color: #7E8CA3; font-size: 11px;")
                ab_title_col.addWidget(ml)
            ab_top.addLayout(ab_title_col, 1)

            if self._on_preview_ability is not None:
                bp = QPushButton("预览")
                bp.setObjectName("GhostBtn")
                bp.setFixedHeight(26)
                bp.setCursor(Qt.CursorShape.PointingHandCursor)
                bp.clicked.connect(lambda _c=False, a=ab, h=hero: self._on_preview_ability(a, h))
                ab_top.addWidget(bp)
            al.addLayout(ab_top)

            if ab.description:
                dl = QLabel(html.escape(ab.description).replace("\n", "<br>"))
                dl.setWordWrap(True)
                dl.setStyleSheet("color: #D5DCE6; font-size: 12px; line-height: 1.45;")
                al.addWidget(dl)

            if ab.special_values:
                sv_lines = [f"<span style='color:#7E8CA3;'>{html.escape(sv.label)}：</span><span style='color:#E2B765;'>{html.escape(sv.values)}</span>" for sv in ab.special_values[:8]]
                svl = QLabel("  &nbsp;·&nbsp;  ".join(sv_lines))
                svl.setWordWrap(True)
                svl.setStyleSheet("font-size: 12px;")
                al.addWidget(svl)

            if ab.scepter_desc:
                sl = QLabel(
                    f"<b style='color:#60A5FA;'>神杖升级：</b>"
                    f"<span style='color:#BFDBFE;'>{html.escape(ab.scepter_desc)}</span>"
                )
                sl.setWordWrap(True)
                sl.setStyleSheet("font-size: 12px;")
                al.addWidget(sl)
            if ab.shard_desc:
                shl = QLabel(
                    f"<b style='color:#38BDF8;'>魔晶升级：</b>"
                    f"<span style='color:#BAE6FD;'>{html.escape(ab.shard_desc)}</span>"
                )
                shl.setWordWrap(True)
                shl.setStyleSheet("font-size: 12px;")
                al.addWidget(shl)

            self._detail_lay.addWidget(ab_card)

        # Talent Tree (DOTA 2 天赋树)
        if hero.talents:
            t_card = QFrame()
            t_card.setObjectName("Card")
            tl = QVBoxLayout(t_card)
            tl.setContentsMargins(14, 10, 14, 10)
            tl.setSpacing(5)
            tl.addWidget(QLabel("<span style='color:#94A3B8; font-size:11px; font-weight:600;'>天赋树</span>"))
            lvls = (10, 15, 20, 25)
            for idx_lvl, lv in enumerate(lvls):
                i_r = idx_lvl * 2
                i_l = idx_lvl * 2 + 1
                if i_r >= len(hero.talents):
                    break
                left_t = hero.talents[i_l] if i_l < len(hero.talents) else ""
                right_t = hero.talents[i_r]
                row_lbl = QLabel(
                    f"<span style='color:#E2B765; font-weight:600;'>Lv.{lv}</span>  "
                    f"<span style='color:#E2E8F0;'>{html.escape(left_t)}</span>  "
                    f"<span style='color:#475569;'>|</span>  "
                    f"<span style='color:#E2E8F0;'>{html.escape(right_t)}</span>"
                )
                row_lbl.setWordWrap(True)
                row_lbl.setStyleSheet("font-size: 12px;")
                tl.addWidget(row_lbl)
            self._detail_lay.addWidget(t_card)

    def _render_item_detail(self, item: ItemInfo) -> None:
        self._clear_detail()

        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(12)
        ic = QLabel()
        iw, ih = (66, 48) if self._is_dota2 else (54, 54)
        ic.setPixmap(_load_pixmap(item.icon_path, iw, ih))
        ic.setFixedSize(iw, ih)
        ic.setStyleSheet("border: 1px solid #2C3548; border-radius: 6px; background: #0D1017;")
        top.addWidget(ic)

        col = QVBoxLayout()
        col.setSpacing(3)
        col.addWidget(
            QLabel(
                f"<b style='font-size:17px; color:#F8FAFC;'>{html.escape(item.name)}</b>  "
                f"<span style='color:#7E8CA3; font-size:12px;'>{html.escape(item.english_name)}</span>"
            )
        )
        badges: list[str] = []
        if item.neutral_tier > 0 and not (self._is_valorant or self._is_hearthstone):
            tc = NEUTRAL_TIER_COLORS.get(item.neutral_tier, "#E2B765")
            badges.append(f"<span style='color:{tc}; font-weight:600;'>{item.neutral_tier} 阶中立物品</span>")
        elif item.cost > 0:
            unit = "誉币" if self._is_valorant else ("费" if self._is_hearthstone else "金币")
            badges.append(f"<span style='color:#E2B765; font-weight:600;'>{item.cost} {unit}</span>")
        if item.cooldowns:
            badges.append(f"<span style='color:#94A3B8;'>冷却 {html.escape(item.cooldowns)}s</span>")
        if item.mana_costs:
            badges.append(f"<span style='color:#60A5FA;'>魔法消耗 {html.escape(item.mana_costs)}</span>")
        if badges:
            bl = QLabel("  &nbsp;·&nbsp;  ".join(badges))
            bl.setWordWrap(True)
            bl.setStyleSheet("font-size: 12px;")
            col.addWidget(bl)
        top.addLayout(col, 1)
        lay.addLayout(top)

        if item.stats:
            st_box = QFrame()
            st_box.setStyleSheet("background-color: #0E131D; border: 1px solid #1E2636; border-radius: 8px;")
            sl = QVBoxLayout(st_box)
            sl.setContentsMargins(12, 8, 12, 8)
            st_lbl = QLabel("<br>".join(f"<span style='color:#86EFAC;'>• {html.escape(s)}</span>" for s in item.stats))
            st_lbl.setWordWrap(True)
            st_lbl.setStyleSheet("font-size: 13px;")
            sl.addWidget(st_lbl)
            lay.addWidget(st_box)

        if item.description:
            dl = QLabel(html.escape(item.description).replace("\n", "<br>"))
            dl.setWordWrap(True)
            dl.setStyleSheet("color: #E2E8F0; font-size: 13px; line-height: 1.55;")
            lay.addWidget(dl)

        if item.notes:
            nl = QLabel("<br>".join(f"※ {html.escape(n)}" for n in item.notes))
            nl.setWordWrap(True)
            nl.setStyleSheet("color: #94A3B8; font-size: 12px;")
            lay.addWidget(nl)

        if item.lore:
            ll = QLabel(html.escape(item.lore))
            ll.setWordWrap(True)
            ll.setStyleSheet("color: #64748B; font-size: 12px; font-style: italic;")
            lay.addWidget(ll)

        self._detail_lay.addWidget(card)

    def _render_augment_detail(self, aug: AugmentInfo) -> None:
        self._clear_detail()
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(12)
        ic = QLabel()
        ic.setPixmap(_load_pixmap(aug.icon_path, 54, 54))
        ic.setFixedSize(58, 58)
        ic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tc = AUGMENT_TIER_COLORS.get(aug.tier, "#F5B841")
        ic.setStyleSheet(f"border: 1px solid {tc}; border-radius: 8px; background: #0E131B;")
        top.addWidget(ic)

        col = QVBoxLayout()
        col.setSpacing(4)
        col.addWidget(
            QLabel(
                f"<b style='font-size:17px; color:#F8FAFC;'>{html.escape(aug.name)}</b>  "
                f"<span style='color:{tc}; font-size:12px; font-weight:600;'>[{html.escape(aug.tier)}海克斯]</span>"
            )
        )
        mode_tag = "海克斯大乱斗 · ARAM" if aug.id.startswith("ARAM_") else "海克斯大乱斗 / 斗魂竞技场"
        ml = QLabel(f"{mode_tag}  ·  {html.escape(aug.id)}")
        ml.setStyleSheet("color: #7E8CA3; font-size: 12px;")
        col.addWidget(ml)
        top.addLayout(col, 1)
        lay.addLayout(top)

        if aug.description:
            dl = QLabel(html.escape(aug.description).replace("\n", "<br>"))
            dl.setWordWrap(True)
            dl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            dl.setStyleSheet("color: #E2E8F0; font-size: 13.5px; line-height: 1.6;")
            lay.addWidget(dl)

        self._detail_lay.addWidget(card)

    def _render_neutral_ability_detail(self, ab: AbilityInfo) -> None:
        self._clear_detail()
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(12)
        ic = QLabel()
        ic.setPixmap(_load_pixmap(ab.icon_path, 54, 54))
        ic.setFixedSize(54, 54)
        ic.setStyleSheet("border: 1px solid #2C3548; border-radius: 6px; background: #0D1017;")
        top.addWidget(ic)

        col = QVBoxLayout()
        col.setSpacing(3)
        col.addWidget(
            QLabel(
                f"<b style='font-size:17px; color:#F8FAFC;'>{html.escape(ab.name)}</b>  "
                f"<span style='color:#7E8CA3; font-size:12px;'>{html.escape(ab.internal_name)}</span>"
            )
        )
        meta_bits = ["中立野怪技能（末日吞噬可获得）"]
        if ab.cooldowns:
            meta_bits.append(f"冷却 {ab.cooldowns}s")
        if ab.mana_costs:
            meta_bits.append(f"法力 {ab.mana_costs}")
        if ab.damage_type:
            meta_bits.append(ab.damage_type)
        ml = QLabel("  ·  ".join(meta_bits))
        ml.setStyleSheet("color: #E2B765; font-size: 12px;")
        col.addWidget(ml)
        top.addLayout(col, 1)
        lay.addLayout(top)

        if ab.description:
            dl = QLabel(html.escape(ab.description).replace("\n", "<br>"))
            dl.setWordWrap(True)
            dl.setStyleSheet("color: #E2E8F0; font-size: 13px; line-height: 1.55;")
            lay.addWidget(dl)

        if ab.special_values:
            sv_box = QFrame()
            sv_box.setStyleSheet("background-color: #0E131D; border: 1px solid #1E2636; border-radius: 8px;")
            sl = QVBoxLayout(sv_box)
            sl.setContentsMargins(12, 8, 12, 8)
            sv_html = "<br>".join(
                f"<span style='color:#94A3B8;'>{html.escape(sv.label)}：</span>"
                f"<span style='color:#E2B765; font-weight:600;'>{html.escape(sv.values)}</span>"
                for sv in ab.special_values
            )
            svl = QLabel(sv_html)
            svl.setWordWrap(True)
            svl.setStyleSheet("font-size: 12px;")
            sl.addWidget(svl)
            lay.addWidget(sv_box)

        self._detail_lay.addWidget(card)

    def _render_augment_detail(self, aug: AugmentInfo) -> None:
        self._clear_detail()
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(12)
        ic = QLabel()
        ic.setPixmap(_load_pixmap(aug.icon_path, 54, 54))
        ic.setFixedSize(58, 58)
        ic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tc = AUGMENT_TIER_COLORS.get(aug.tier, "#F5B841")
        ic.setStyleSheet(f"border: 1px solid {tc}; border-radius: 8px; background: #0E131B;")
        top.addWidget(ic)

        col = QVBoxLayout()
        col.setSpacing(4)
        col.addWidget(
            QLabel(
                f"<b style='font-size:17px; color:#F8FAFC;'>{html.escape(aug.name)}</b>  "
                f"<span style='color:{tc}; font-size:12px; font-weight:600;'>[{html.escape(aug.tier)}海克斯]</span>"
            )
        )
        mode_tag = "海克斯大乱斗 · ARAM" if aug.id.startswith("ARAM_") else "海克斯大乱斗 / 斗魂竞技场"
        ml = QLabel(f"{mode_tag}  ·  {html.escape(aug.id)}")
        ml.setStyleSheet("color: #7E8CA3; font-size: 12px;")
        col.addWidget(ml)
        top.addLayout(col, 1)
        lay.addLayout(top)

        if aug.description:
            dl = QLabel(html.escape(aug.description).replace("\n", "<br>"))
            dl.setWordWrap(True)
            dl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            dl.setStyleSheet("color: #E2E8F0; font-size: 13.5px; line-height: 1.6;")
            lay.addWidget(dl)

        self._detail_lay.addWidget(card)
