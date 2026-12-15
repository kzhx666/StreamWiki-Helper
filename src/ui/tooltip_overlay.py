"""Always-on-top, click-through Dota 2 style skill, item & hero tooltip overlay."""

from __future__ import annotations

import html
from pathlib import Path
import re
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.core.models import AbilityInfo, AugmentInfo, HeroInfo, HoverResult, ItemInfo, Rect, TraitInfo
from src.ui.dpi_utils import apply_win32_click_through, phys_point_to_qt

DAMAGE_COLORS = {
    "物理": "#E05252",
    "魔法": "#5BA8F5",
    "纯粹": "#E6C15A",
}

ATTR_COLORS = {
    "力量": "#E05252",
    "敏捷": "#4CD964",
    "智力": "#5BA8F5",
    "全才": "#E6A84C",
}


def _format_rich_desc(raw_text: str) -> str:
    """Format clean text with highlighted 【主动/被动】 headings."""
    escaped = html.escape(raw_text)
    escaped = re.sub(
        r"【([^】]+)】",
        r"<span style='color:#F3CF86; font-weight:700;'>【\1】</span>",
        escaped,
    )
    return escaped.replace("\n", "<br>")


class SkillTooltipOverlay(QWidget):
    """Floating glassmorphism dark card showing Dota 2 ability, item, or hero details.

    Uses atomic single-container replacement so old text can NEVER overlap new cards.
    """

    def __init__(self, opacity: float = 0.96) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setWindowOpacity(opacity)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)

        self._card = QFrame(self)
        self._card.setObjectName("TooltipCard")
        self._card.setStyleSheet(
            """
            QFrame#TooltipCard {
                background-color: rgba(15, 20, 29, 246);
                border: 1px solid rgba(216, 168, 90, 185);
                border-radius: 10px;
            }
            QLabel {
                color: #DCE3EE;
                font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
                background: transparent;
            }
            """
        )
        shadow = QGraphicsDropShadowEffect(self._card)
        shadow.setBlurRadius(22)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(0, 0, 0, 195))
        self._card.setGraphicsEffect(shadow)

        self._card_layout = QVBoxLayout(self._card)
        self._card_layout.setContentsMargins(0, 0, 0, 0)
        self._card_layout.setSpacing(0)
        self._content_widget: Optional[QWidget] = None
        self._current_card_w: int = 600

        outer.addWidget(self._card)
        self.setFixedWidth(600)
        self._last_phys_pos: tuple[int, int] = (0, 0)
        self._last_prefer_below: bool = False
        self._last_anchor_rect: Optional[Rect] = None

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        apply_win32_click_through(self)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        # Re-clamp whenever Qt asynchronously expands wrapped rich text height so card NEVER clips off bottom!
        if self.isVisible() and self._last_phys_pos != (0, 0):
            self._position_smartly(
                self._last_phys_pos[0],
                self._last_phys_pos[1],
                self._last_anchor_rect,
                prefer_below=self._last_prefer_below,
            )

    def _replace_content(self) -> QVBoxLayout:
        """Atomically detach & destroy the previous content container and create a fresh one."""
        if self._content_widget is not None:
            old = self._content_widget
            self._card_layout.removeWidget(old)
            old.hide()
            old.setParent(None)
            old.deleteLater()
            self._content_widget = None

        container = QWidget(self._card)
        container.setStyleSheet("background: transparent;")
        body = QVBoxLayout(container)
        body.setContentsMargins(12, 10, 12, 10)
        body.setSpacing(6)
        self._card_layout.addWidget(container)
        self._content_widget = container
        return body

    def _make_rich_label(
        self,
        html_text: str,
        style: str = "",
        pad_x: int = 0,
        fixed_w: Optional[int] = None,
    ) -> QLabel:
        lbl = QLabel(html_text)
        lbl.setTextFormat(Qt.TextFormat.RichText)
        lbl.setWordWrap(True)
        lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        # Lock exact wrapping width so Qt6 computes exact pixel-tight heightForWidth with ZERO vertical bloat!
        inner_w = fixed_w if fixed_w is not None else max(220, self._current_card_w - 38 - pad_x)
        lbl.setFixedWidth(inner_w)
        lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        if style:
            lbl.setStyleSheet(style)
        lbl.adjustSize()
        return lbl

    def show_result(self, result: HoverResult, phys_x: int, phys_y: int) -> None:
        # Set target width BEFORE building child widgets so word-wrap heightForWidth is exact on frame 1!
        card_w = 720 if result.kind == "hero" else (660 if result.kind in ("talents", "aghanims", "trait") else 600)
        self._current_card_w = card_w
        self.setFixedWidth(card_w)
        if result.kind == "ability" and result.ability is not None:
            self._render_ability(result.ability, result.slot_label, result.source, result.confidence)
        elif result.kind == "trait" and result.trait is not None:
            self._render_trait(result.trait, result.slot_label, result.source, result.confidence)
        elif result.kind == "augment" and result.augment is not None:
            self._render_augment(result.augment, result.slot_label, result.source, result.confidence)
        elif result.kind == "talents" and result.hero is not None:
            self._render_talents(result.hero, result.slot_label, result.source, result.confidence)
        elif result.kind == "aghanims" and result.hero is not None:
            self._render_aghanims(result.hero, result.slot_label, result.source, result.confidence)
        elif result.kind == "item" and result.item is not None:
            self._render_item(result.item, result.slot_label, result.source, result.confidence)
        elif result.kind == "hero" and result.hero is not None:
            self._render_hero(result.hero, result.slot_label, result.source, result.confidence)
        else:
            return

        self._last_phys_pos = (phys_x, phys_y)
        self._last_anchor_rect = result.anchor_rect
        is_non_top_bar = result.slot_label.startswith(("商店", "场上", "推算", "排行", "己方英雄", "逃生者"))
        self._last_prefer_below = (result.source == "topbar_slot") and (not is_non_top_bar)

        # Compute EXACT tight wrapped height for card_w (never carry over stale height from a previous card!)
        self.setMinimumHeight(0)
        self.setMaximumHeight(16777215)
        if self._content_widget is not None:
            self._content_widget.setFixedWidth(card_w - 14)
        lay = self.layout()
        lay.invalidate()
        lay.activate()
        hfw = lay.totalHeightForWidth(card_w) if lay.hasHeightForWidth() else 0
        target_h = max(hfw if hfw > 0 else self.sizeHint().height(), 80) + 4
        self.resize(card_w, target_h)
        self._position_smartly(phys_x, phys_y, result.anchor_rect, prefer_below=self._last_prefer_below)
        if not self.isVisible():
            self.show()
            apply_win32_click_through(self)
        lay.invalidate()
        lay.activate()
        hfw2 = lay.totalHeightForWidth(card_w) if lay.hasHeightForWidth() else 0
        final_h = max(hfw2 if hfw2 > 0 else self.sizeHint().height(), 80) + 4
        if abs(final_h - self.height()) > 2:
            self.resize(card_w, final_h)
        self._position_smartly(phys_x, phys_y, result.anchor_rect, prefer_below=self._last_prefer_below)
        self.update()

    def _load_pixmap(self, path: str, w: int, h: int) -> QPixmap:
        pm = QPixmap()
        if path and Path(path).exists():
            pm.load(path)
        if not pm.isNull():
            return pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
        fallback = QPixmap(w, h)
        fallback.fill(QColor(35, 44, 60))
        return fallback

    def _render_ability(self, ab: AbilityInfo, slot_label: str, source: str, conf: float) -> None:
        body = self._replace_content()

        header = QHBoxLayout()
        header.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setFixedSize(66, 66)
        icon_lbl.setPixmap(self._load_pixmap(ab.icon_path, 66, 66))
        icon_lbl.setStyleSheet("border: 1px solid #C9A05B; border-radius: 5px;")
        header.addWidget(icon_lbl)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)

        slot_tag = f"[{slot_label}] " if slot_label else ""
        title_lbl = QLabel(
            f"<span style='font-size:24px; font-weight:700; color:#F6E3BA;'>{html.escape(slot_tag + ab.name)}</span>"
        )
        title_lbl.setWordWrap(True)
        title_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        title_col.addWidget(title_lbl)

        sub_parts = [f"<span style='color:#9EB0C9;'>{html.escape(ab.hero_name)}</span>"]
        if ab.is_innate:
            sub_parts.append("<span style='color:#E5C07B;'>被动 / 先天</span>")
        if ab.is_granted_by_scepter:
            sub_parts.append("<span style='color:#5BA8F5;'>神杖新增</span>")
        if ab.is_granted_by_shard:
            sub_parts.append("<span style='color:#4CE0D2;'>魔晶新增</span>")
        sub_lbl = self._make_rich_label(" · ".join(sub_parts), "font-size: 17.5px;", pad_x=80)
        sub_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        title_col.addWidget(sub_lbl)
        header.addLayout(title_col, 1)
        body.addLayout(header)

        # Meta tags
        meta_lines: list[str] = []
        if ab.behavior:
            meta_lines.append(f"<span style='color:#8D9EB8;'>技能：</span><span style='color:#E3EBF6;'>{html.escape(ab.behavior)}</span>")
        if ab.damage_type:
            c = DAMAGE_COLORS.get(ab.damage_type, "#E3EBF6")
            meta_lines.append(f"<span style='color:#8D9EB8;'>伤害：</span><span style='color:{c}; font-weight:600;'>{html.escape(ab.damage_type)}</span>")
        if ab.pierces_immunity:
            meta_lines.append(f"<span style='color:#8D9EB8;'>无视减益免疫：</span><span style='color:#E3EBF6;'>{html.escape(ab.pierces_immunity)}</span>")
        if ab.dispellable:
            meta_lines.append(f"<span style='color:#8D9EB8;'>驱散：</span><span style='color:#E3EBF6;'>{html.escape(ab.dispellable)}</span>")

        if meta_lines:
            meta_lbl = self._make_rich_label(
                " &nbsp;|&nbsp; ".join(meta_lines),
                "font-size: 17px; padding: 6px 10px; background-color: rgba(255,255,255,10); border-radius: 5px;",
            )
            meta_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            body.addWidget(meta_lbl)

        if ab.description:
            desc_lbl = self._make_rich_label(_format_rich_desc(ab.description), "font-size: 18px; color: #EDF2FA;")
            body.addWidget(desc_lbl)

        if ab.special_values:
            sv_rows = [
                f"<span style='color:#93A4BE;'>{html.escape(sv.label)}：</span>"
                f"<span style='color:#F3F6FA; font-weight:600;'>{html.escape(sv.values)}</span>"
                for sv in ab.special_values[:10]
            ]
            sv_lbl = self._make_rich_label(
                "<br>".join(sv_rows),
                "font-size: 17.5px; padding: 8px 11px; background-color: rgba(10, 14, 21, 195); "
                "border-left: 3px solid #D8A85A; border-radius: 4px;",
            )
            body.addWidget(sv_lbl)

        cost_parts = []
        if ab.cooldowns:
            cost_parts.append(f"<span style='color:#9BB0CE;'>冷却：</span><b style='color:#FFFFFF;'>{html.escape(ab.cooldowns)}</b>")
        if ab.mana_costs:
            cost_parts.append(f"<span style='color:#69B7FF;'>消耗：</span><b style='color:#9DD1FF;'>{html.escape(ab.mana_costs)}</b>")
        if cost_parts:
            cost_lbl = self._make_rich_label(" &nbsp;&nbsp;&nbsp; ".join(cost_parts), "font-size: 17.5px; padding-top: 2px;")
            cost_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            body.addWidget(cost_lbl)

        if ab.scepter_desc:
            s_lbl = self._make_rich_label(
                f"<b style='color:#62B5FF;'>◆ 阿哈利姆神杖升级：</b><br>{_format_rich_desc(ab.scepter_desc)}",
                "font-size: 17px; color: #CFE6FF; padding: 8px 10px; "
                "background-color: rgba(31, 78, 130, 85); border: 1px solid rgba(98, 181, 255, 110); border-radius: 5px;",
            )
            body.addWidget(s_lbl)

        if ab.shard_desc:
            sh_lbl = self._make_rich_label(
                f"<b style='color:#52E2D5;'>◆ 阿哈利姆魔晶升级：</b><br>{_format_rich_desc(ab.shard_desc)}",
                "font-size: 17px; color: #D2FAF6; padding: 8px 10px; "
                "background-color: rgba(20, 96, 98, 85); border: 1px solid rgba(82, 226, 213, 110); border-radius: 5px;",
            )
            body.addWidget(sh_lbl)

        src_map = {
            "anchored_slot": "定锚坐标映射",
            "roi_fallback": "局部视觉识别",
            "preview": "图鉴预览",
        }
        foot = QLabel(f"观赛百科助手 · {src_map.get(source, source)} ({int(round(conf * 100))}%)")
        foot.setStyleSheet("font-size: 14px; color: #7B8CA8;")
        foot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        foot.setAlignment(Qt.AlignmentFlag.AlignRight)
        body.addWidget(foot)

    def _render_item(self, it: ItemInfo, slot_label: str, source: str, conf: float) -> None:
        body = self._replace_content()

        header = QHBoxLayout()
        header.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setFixedSize(72, 52)
        icon_lbl.setPixmap(self._load_pixmap(it.icon_path, 72, 52))
        icon_lbl.setStyleSheet("border: 1px solid #59B4D1; border-radius: 5px;")
        header.addWidget(icon_lbl)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)

        slot_tag = f"[{slot_label}] " if slot_label else ""
        title_lbl = QLabel(
            f"<span style='font-size:24px; font-weight:700; color:#F6E3BA;'>{html.escape(slot_tag + it.name)}</span>"
        )
        title_lbl.setWordWrap(True)
        title_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        title_col.addWidget(title_lbl)

        sub_parts: list[str] = []
        it_path_low = (it.icon_path or "").lower()
        is_lol_item = (it.internal_name or "").startswith("lol_item_")
        is_val_weapon = ("\\valorant\\" in it_path_low) or ("/valorant/" in it_path_low) or (it.internal_name or "").startswith("val_")
        is_hs_card = ("\\hearthstone\\" in it_path_low) or ("/hearthstone/" in it_path_low) or (it.internal_name or "").startswith("hs_")
        if is_val_weapon:
            if it.cost > 0:
                sub_parts.append(f"<span style='color:#FF8B94; font-weight:700;'>誉币 {it.cost}</span>")
            else:
                sub_parts.append("<span style='color:#93A4BE; font-weight:600;'>免费配枪</span>")
        elif is_hs_card:
            if it.cost > 0 and not any(("酒馆" in s or "费用" in s) for s in it.stats):
                sub_parts.append(f"<span style='color:#61AFEF; font-weight:700;'>费用 {it.cost}</span>")
        else:
            if it.cost > 0:
                sub_parts.append(f"<span style='color:#F0C351; font-weight:700;'>金币 {it.cost}</span>")
            if 0 <= it.neutral_tier <= 5:
                tier_txt = "饰品 / 守卫" if is_lol_item else f"中立物品 · 第 {it.neutral_tier + 1} 级"
                sub_parts.append(f"<span style='color:#A58BF5; font-weight:600;'>{tier_txt}</span>")
        if it.english_name:
            sub_parts.append(f"<span style='color:#8D9EB8;'>{html.escape(it.english_name)}</span>")
        default_item_sub = (
            "无畏契约 武器"
            if is_val_weapon
            else ("炉石传说 卡牌" if is_hs_card else ("英雄联盟 装备" if is_lol_item else "DOTA 2 物品"))
        )
        sub_lbl = self._make_rich_label(" · ".join(sub_parts) or default_item_sub, "font-size: 17px;", pad_x=86)
        sub_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        title_col.addWidget(sub_lbl)
        header.addLayout(title_col, 1)
        body.addLayout(header)

        # Item attribute bonuses
        if it.stats:
            stat_lines = [f"<span style='color:#6EE28B; font-weight:600;'>{html.escape(s)}</span>" for s in it.stats[:8]]
            stat_lbl = self._make_rich_label(
                "<br>".join(stat_lines),
                "font-size: 17.5px; padding: 7px 11px; background-color: rgba(16, 36, 28, 150); "
                "border-left: 3px solid #57C974; border-radius: 4px;",
            )
            body.addWidget(stat_lbl)

        # Item active / passive description
        if it.description:
            desc_lbl = self._make_rich_label(
                _format_rich_desc(it.description),
                "font-size: 17.5px; color: #EDF2FA; padding: 9px 11px; "
                "background-color: rgba(10, 14, 21, 185); border-radius: 5px;",
            )
            body.addWidget(desc_lbl)

        # Cooldown & Mana Cost
        cost_parts = []
        if it.cooldowns:
            cost_parts.append(f"<span style='color:#9BB0CE;'>冷却：</span><b style='color:#FFFFFF;'>{html.escape(it.cooldowns)}</b>")
        if it.mana_costs:
            cost_parts.append(f"<span style='color:#69B7FF;'>魔法：</span><b style='color:#9DD1FF;'>{html.escape(it.mana_costs)}</b>")
        if cost_parts:
            cost_lbl = self._make_rich_label(" &nbsp;&nbsp;&nbsp; ".join(cost_parts), "font-size: 14px; padding-top: 2px;")
            body.addWidget(cost_lbl)

        if it.lore:
            lore_lbl = self._make_rich_label(f"<i>{html.escape(it.lore[:110])}</i>", "font-size: 12.5px; color: #7C8EA8;")
            body.addWidget(lore_lbl)

        it_src_map = {
            "item_slot": "场上卡牌识别" if is_hs_card else ("武器图鉴" if is_val_weapon else "装备栏映射"),
            "item_slot_cd": "冷却抗遮挡识别",
        }
        foot_game = "炉石传说" if is_hs_card else ("无畏契约" if is_val_weapon else "观赛百科助手")
        foot = QLabel(f"{foot_game} · {it_src_map.get(source, source)} ({int(round(conf * 100))}%)")
        foot.setStyleSheet("font-size: 12px; color: #7B8CA8;")
        foot.setAlignment(Qt.AlignmentFlag.AlignRight)
        body.addWidget(foot)

    def _render_talents(self, hero: HeroInfo, slot_label: str, source: str, conf: float) -> None:
        """Render native Dota 2 style 25/20/15/10 2-column Talent Tree card."""
        body = self._replace_content()

        header = QHBoxLayout()
        header.setSpacing(10)
        p_lbl = QLabel()
        p_lbl.setFixedSize(78, 44)
        p_lbl.setPixmap(self._load_pixmap(hero.portrait_path, 78, 44))
        p_lbl.setStyleSheet("border: 1px solid #D8A85A; border-radius: 5px;")
        header.addWidget(p_lbl)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_col.addWidget(
            self._make_rich_label(
                f"<span style='font-size:22px; font-weight:700; color:#F6E3BA;'>{html.escape(hero.name)} · 天赋树</span>",
                pad_x=96,
            )
        )
        title_col.addWidget(
            self._make_rich_label(
                "10 / 15 / 20 / 25 级左右升级分支效果",
                "font-size: 15.5px; color: #9EB0C9;",
                pad_x=96,
            )
        )
        header.addLayout(title_col, 1)
        body.addLayout(header)

        # Valve talents list order: [10R, 10L, 15R, 15L, 20R, 20L, 25R, 25L]
        # Display top-to-bottom: 25 -> 20 -> 15 -> 10 with symmetric [Left | Level | Right]
        talents = hero.talents
        tiers = [(25, 7, 6), (20, 5, 4), (15, 3, 2), (10, 1, 0)]
        col_w = max(180, (self._current_card_w - 38 - 24 - 40 - 24) // 2)
        for lvl, left_idx, right_idx in tiers:
            left_txt = talents[left_idx] if left_idx < len(talents) else "—"
            right_txt = talents[right_idx] if right_idx < len(talents) else "—"

            row_frame = QFrame()
            row_frame.setStyleSheet(
                "QFrame { background-color: rgba(10, 14, 21, 200); border: 1px solid rgba(216, 168, 90, 85); border-radius: 6px; }"
            )
            r_lay = QHBoxLayout(row_frame)
            r_lay.setContentsMargins(12, 9, 12, 9)
            r_lay.setSpacing(12)

            l_lbl = self._make_rich_label(
                html.escape(left_txt),
                "font-size: 16.5px; color: #EDF2FA; border: none;",
                fixed_w=col_w,
            )
            l_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            r_lay.addWidget(l_lbl, 1)

            lvl_lbl = QLabel(str(lvl))
            lvl_lbl.setFixedSize(40, 40)
            lvl_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lvl_lbl.setStyleSheet(
                "background-color: rgba(216, 168, 90, 48); color: #F7D98C; font-weight: 700; "
                "font-size: 16px; border: 1px solid #D8A85A; border-radius: 20px;"
            )
            r_lay.addWidget(lvl_lbl)

            rt_lbl = self._make_rich_label(
                html.escape(right_txt),
                "font-size: 16.5px; color: #EDF2FA; border: none;",
                fixed_w=col_w,
            )
            rt_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            r_lay.addWidget(rt_lbl, 1)
            body.addWidget(row_frame)

        foot = QLabel(f"DOTA 2 天赋树 · 定锚映射 ({int(round(conf * 100))}%)")
        foot.setStyleSheet("font-size: 13.5px; color: #7B8CA8;")
        foot.setAlignment(Qt.AlignmentFlag.AlignRight)
        body.addWidget(foot)

    def _render_aghanims(self, hero: HeroInfo, slot_label: str, source: str, conf: float) -> None:
        """Render dedicated Aghanim's Scepter & Aghanim's Shard upgrade card for a hero."""
        body = self._replace_content()

        header = QHBoxLayout()
        header.setSpacing(10)
        p_lbl = QLabel()
        p_lbl.setFixedSize(78, 44)
        p_lbl.setPixmap(self._load_pixmap(hero.portrait_path, 78, 44))
        p_lbl.setStyleSheet("border: 1px solid #62B5FF; border-radius: 5px;")
        header.addWidget(p_lbl)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)
        t_lbl = self._make_rich_label(
            f"<span style='font-size:24px; font-weight:700; color:#F6E3BA;'>{html.escape(hero.name)} · 神杖与魔晶</span>",
            pad_x=96,
        )
        title_col.addWidget(t_lbl)
        sub_lbl = self._make_rich_label(
            "<span style='color:#62B5FF;'>阿哈利姆神杖</span> &nbsp;/&nbsp; <span style='color:#52E2D5;'>阿哈利姆魔晶</span> 升级详情",
            "font-size: 17px; color: #9EB0C9;",
            pad_x=96,
        )
        title_col.addWidget(sub_lbl)
        header.addLayout(title_col, 1)
        body.addLayout(header)

        # Collect Scepter upgrades & Scepter-granted abilities
        scep_blocks: list[str] = []
        for ab in hero.abilities:
            if ab.is_granted_by_scepter:
                meta = []
                if ab.cooldowns:
                    meta.append(f"冷却 {ab.cooldowns}")
                if ab.mana_costs:
                    meta.append(f"魔法 {ab.mana_costs}")
                meta_txt = f" <span style='color:#9DD1FF;'>({' | '.join(meta)})</span>" if meta else ""
                sv_txt = ""
                if ab.special_values:
                    sv_items = [f"{sv.label}：{sv.values}" for sv in ab.special_values[:4]]
                    sv_txt = f"<br><span style='color:#B8D9FF; font-size:16px;'>{' · '.join(html.escape(x) for x in sv_items)}</span>"
                scep_blocks.append(
                    f"<b style='color:#8CCBFF; font-size:18.5px;'>[新增技能] {html.escape(ab.name)}</b>{meta_txt}<br>"
                    f"{_format_rich_desc(ab.description)}{sv_txt}"
                )
            elif ab.scepter_desc:
                scep_blocks.append(
                    f"<b style='color:#8CCBFF; font-size:18.5px;'>[技能升级] {html.escape(ab.name)}</b><br>"
                    f"{_format_rich_desc(ab.scepter_desc)}"
                )

        if scep_blocks:
            s_lbl = self._make_rich_label(
                f"<b style='color:#62B5FF; font-size:19px;'>◆ 阿哈利姆神杖 (Aghanim's Scepter)</b><br>"
                + "<br><br>".join(scep_blocks),
                "font-size: 18px; color: #E2F0FF; padding: 10px 12px; "
                "background-color: rgba(25, 66, 115, 115); border: 1px solid rgba(98, 181, 255, 135); border-radius: 6px;",
            )
            body.addWidget(s_lbl)
        else:
            body.addWidget(self._make_rich_label("◆ 阿哈利姆神杖：暂无升级数据", "font-size: 16.5px; color: #7C8EA8;"))

        # Collect Shard upgrades & Shard-granted abilities
        shard_blocks: list[str] = []
        for ab in hero.abilities:
            if ab.is_granted_by_shard:
                meta = []
                if ab.cooldowns:
                    meta.append(f"冷却 {ab.cooldowns}")
                if ab.mana_costs:
                    meta.append(f"魔法 {ab.mana_costs}")
                meta_txt = f" <span style='color:#8BF2E8;'>({' | '.join(meta)})</span>" if meta else ""
                sv_txt = ""
                if ab.special_values:
                    sv_items = [f"{sv.label}：{sv.values}" for sv in ab.special_values[:4]]
                    sv_txt = f"<br><span style='color:#B4F5EE; font-size:16px;'>{' · '.join(html.escape(x) for x in sv_items)}</span>"
                shard_blocks.append(
                    f"<b style='color:#72F0E5; font-size:18.5px;'>[新增技能] {html.escape(ab.name)}</b>{meta_txt}<br>"
                    f"{_format_rich_desc(ab.description)}{sv_txt}"
                )
            elif ab.shard_desc:
                shard_blocks.append(
                    f"<b style='color:#72F0E5; font-size:18.5px;'>[技能升级] {html.escape(ab.name)}</b><br>"
                    f"{_format_rich_desc(ab.shard_desc)}"
                )

        if shard_blocks:
            sh_lbl = self._make_rich_label(
                f"<b style='color:#52E2D5; font-size:19px;'>◆ 阿哈利姆魔晶 (Aghanim's Shard)</b><br>"
                + "<br><br>".join(shard_blocks),
                "font-size: 18px; color: #E2FAF8; padding: 10px 12px; "
                "background-color: rgba(18, 84, 88, 115); border: 1px solid rgba(82, 226, 213, 135); border-radius: 6px;",
            )
            body.addWidget(sh_lbl)
        else:
            body.addWidget(self._make_rich_label("◆ 阿哈利姆魔晶：暂无升级数据", "font-size: 16.5px; color: #7C8EA8;"))

        foot = QLabel(f"DOTA 2 神杖与魔晶 · 定锚映射 ({int(round(conf * 100))}%)")
        foot.setStyleSheet("font-size: 14px; color: #7B8CA8;")
        foot.setAlignment(Qt.AlignmentFlag.AlignRight)
        body.addWidget(foot)

    def _render_hero(self, hero: HeroInfo, slot_label: str, source: str, conf: float) -> None:
        body = self._replace_content()

        header = QHBoxLayout()
        header.setSpacing(10)

        p_low = (hero.portrait_path or "").lower()
        is_tft_hero = ("\\tft\\" in p_low) or ("/tft/" in p_low)
        is_dbd_surv = "逃生者" in (hero.primary_attr or "")
        is_val_agent = ("\\valorant\\" in p_low) or ("/valorant/" in p_low) or (hero.primary_attr in ("决斗", "先锋", "控场", "哨卫"))
        is_hs_hero = ("\\hearthstone\\" in p_low) or ("/hearthstone/" in p_low) or ("战棋" in (hero.primary_attr or "")) or ("炉石" in (hero.primary_attr or ""))
        is_lol_style = (
            (not is_tft_hero)
            and (not is_dbd_surv)
            and (not is_val_agent)
            and (not is_hs_hero)
            and hero.str_base == 0
            and hero.agi_base == 0
            and hero.int_base == 0
        )
        p_lbl = QLabel()
        pw, ph = (72, 72) if (is_lol_style or is_tft_hero or is_dbd_surv or is_val_agent or is_hs_hero) else (104, 58)
        p_lbl.setFixedSize(pw, ph)
        p_lbl.setPixmap(self._load_pixmap(hero.portrait_path, pw, ph))
        p_lbl.setStyleSheet("border: 1px solid #C9A05B; border-radius: 5px;")
        header.addWidget(p_lbl)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)
        attr_color = ATTR_COLORS.get(hero.primary_attr, "#E6C15A")
        clean_slot = slot_label.split(":")[0] if (is_tft_hero and ":" in slot_label) else slot_label
        slot_prefix = f"[{clean_slot}] " if clean_slot else ""
        en_part = "" if is_tft_hero else f" <span style='font-size:16.5px; color:#8D9EB8;'>{html.escape(hero.english_name)}</span>"
        t_lbl = QLabel(
            f"<span style='font-size:24px; font-weight:700; color:#F6E3BA;'>{html.escape(slot_prefix + hero.name)}</span>{en_part}"
        )
        t_lbl.setWordWrap(True)
        t_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        title_col.addWidget(t_lbl)

        if is_tft_hero or is_dbd_surv or is_val_agent or is_hs_hero:
            sub_html = (
                f"<span style='color:{attr_color}; font-weight:700;'>{html.escape(hero.primary_attr)}</span> · "
                f"<span style='color:#C6D3E6;'>{html.escape(hero.attack_type)}</span>"
            )
        else:
            sub_html = (
                f"<span style='color:{attr_color}; font-weight:700;'>{hero.primary_attr}</span> · "
                f"<span style='color:#C6D3E6;'>{hero.attack_type}</span> · "
                f"<span style='color:#93A4BE;'>移速 {hero.move_speed} / 射程 {hero.attack_range}</span>"
            )
        sub_lbl = QLabel(sub_html)
        sub_lbl.setStyleSheet("font-size: 17.5px;")
        sub_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        title_col.addWidget(sub_lbl)
        header.addLayout(title_col, 1)
        body.addLayout(header)

        dmg_txt = f"{hero.damage_min}" if hero.damage_min == hero.damage_max else f"{hero.damage_min}-{hero.damage_max}"
        # Dead by Daylight Survivor card: portrait + Chinese/English name + all 3 Exclusive Teachable Perks with icons!
        if is_dbd_surv:
            for ab in hero.abilities[:3]:
                p_box = QFrame()
                p_box.setObjectName("AbBox")
                p_box.setStyleSheet(
                    "QFrame#AbBox { background-color: rgba(10, 14, 21, 200); border-left: 3px solid #C990FF; border-radius: 4px; }"
                )
                p_row = QHBoxLayout(p_box)
                p_row.setContentsMargins(8, 7, 10, 7)
                p_row.setSpacing(10)

                ic_lbl = QLabel()
                ic_lbl.setFixedSize(46, 46)
                ic_lbl.setPixmap(self._load_pixmap(ab.icon_path, 46, 46))
                ic_lbl.setStyleSheet("border: 1px solid #8E63C9; border-radius: 4px; background: rgba(30, 16, 48, 180);")
                p_row.addWidget(ic_lbl, 0, Qt.AlignmentFlag.AlignTop)

                p_txt = QVBoxLayout()
                p_txt.setSpacing(3)
                p_txt.addWidget(
                    self._make_rich_label(
                        f"<b style='color:#F2D79B; font-size:18.5px;'>{html.escape(ab.name)}</b>",
                        "background: transparent; border: none;",
                        pad_x=78,
                    )
                )
                short_desc = ab.description.strip()
                if len(short_desc) > 210:
                    short_desc = short_desc[:208].rstrip() + "…"
                p_txt.addWidget(
                    self._make_rich_label(
                        _format_rich_desc(short_desc),
                        "font-size: 16px; color: #E4ECF8; background: transparent; border: none;",
                        pad_x=78,
                    )
                )
                p_row.addLayout(p_txt, 1)
                body.addWidget(p_box)

            foot = QLabel(f"黎明杀机逃生者档案 · 左侧头像识别 ({int(round(conf * 100))}%)")
            foot.setStyleSheet("font-size: 14px; color: #7B8CA8;")
            foot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            foot.setAlignment(Qt.AlignmentFlag.AlignRight)
            body.addWidget(foot)
            return

        # VALORANT Agent / Hearthstone Hero card: clean portrait + role + full skills (no 0-value MOBA stats!)
        if is_val_agent or is_hs_hero:
            if is_hs_hero and (hero.base_health > 0 or hero.armor > 0):
                hp_parts = []
                if hero.base_health > 0:
                    hp_parts.append(f"<span style='color:#93A4BE;'>初始生命</span> <b>{hero.base_health}</b>")
                if hero.armor > 0:
                    hp_parts.append(f"<span style='color:#F5B841;'>初始护甲</span> <b>{int(hero.armor)}</b>")
                st_lbl = QLabel(" &nbsp;&nbsp;|&nbsp;&nbsp; ".join(hp_parts))
                st_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                st_lbl.setStyleSheet(
                    "font-size: 17px; padding: 6px 10px; background-color: rgba(255,255,255,10); border-radius: 5px;"
                )
                body.addWidget(st_lbl)
            elif is_val_agent and getattr(hero, "lore", ""):
                body.addWidget(
                    self._make_rich_label(
                        html.escape(str(getattr(hero, "lore", ""))),
                        "font-size: 15.5px; color: #A9B8CF; padding: 2px 2px;",
                    )
                )

            if hero.abilities:
                accent_bd = "#FF4655" if is_val_agent else "#F5B841"
                ab_box = QFrame()
                ab_box.setObjectName("AbBox")
                ab_box.setStyleSheet(
                    f"QFrame#AbBox {{ background-color: rgba(10, 14, 21, 198); border-left: 3px solid {accent_bd}; border-radius: 4px; }}"
                )
                ab_lay = QVBoxLayout(ab_box)
                ab_lay.setContentsMargins(10, 8, 10, 8)
                ab_lay.setSpacing(6)
                for ab in hero.abilities[:6]:
                    if is_val_agent:
                        inm = (ab.internal_name or "").lower()
                        tag = (
                            "C" if inm.endswith("_grenade")
                            else ("Q" if inm.endswith("_ability1")
                                  else ("E" if inm.endswith("_ability2")
                                        else ("X·终极" if inm.endswith("_ultimate") else "被动")))
                        )
                    else:
                        tag = "英雄技能"
                    full_desc = re.sub(r"\s+", " ", (ab.description or "").replace("\n", " ")).strip()
                    cost_txt = f" ({ab.mana_costs})" if ab.mana_costs else ""
                    row_html = (
                        f"<b style='color:#F2D79B; font-size:18.5px;'>[{tag}] {html.escape(ab.name)}</b>"
                        f"<span style='color:#8FA6C4; font-size:15.5px;'>{html.escape(cost_txt)}</span><br>"
                        f"<span style='color:#EDF2FA; font-size:17px;'>{html.escape(full_desc)}</span>"
                    )
                    ab_lay.addWidget(self._make_rich_label(row_html, "background: transparent; border: none;", pad_x=24))
                body.addWidget(ab_box)

            if is_val_agent:
                src_txt = "顶部特工栏识别" if source == "topbar_slot" else ("特工图鉴预览" if source == "preview" else "定锚坐标映射")
                foot = QLabel(f"无畏契约 特工档案 · {src_txt} ({int(round(conf * 100))}%)")
            else:
                src_txt = "对局英雄头像识别" if source == "topbar_slot" else ("英雄图鉴预览" if source == "preview" else "定锚坐标映射")
                foot = QLabel(f"炉石传说 英雄档案 · {src_txt} ({int(round(conf * 100))}%)")
            foot.setStyleSheet("font-size: 14px; color: #7B8CA8;")
            foot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            foot.setAlignment(Qt.AlignmentFlag.AlignRight)
            body.addWidget(foot)
            return

        # TFT / JCC Champion rendering (clean 1/2/3-star scaling + single main ability + traits!)
        is_tft_hero = ("\\tft\\" in (hero.portrait_path or "").lower()) or ("/tft/" in (hero.portrait_path or "").lower())
        if is_tft_hero:
            mana_txt = f"{hero.agi_base}/{hero.base_mana}" if hero.base_mana > 0 else "无蓝条"
            stats_html = (
                f"<span style='color:#93A4BE;'>生命</span> <b>{hero.base_health}</b> &nbsp;&nbsp; "
                f"<span style='color:#61AFEF;'>法力</span> <b>{mana_txt}</b> &nbsp;&nbsp; "
                f"<span style='color:#93A4BE;'>攻击</span> <b>{hero.damage_min}</b> &nbsp;&nbsp; "
                f"<span style='color:#93A4BE;'>攻速</span> <b>{hero.str_gain:.2f}</b><br>"
                f"<span style='color:#93A4BE;'>护甲</span> <b>{int(hero.armor)}</b> &nbsp;&nbsp; "
                f"<span style='color:#93A4BE;'>魔抗</span> <b>{hero.move_speed}</b> &nbsp;&nbsp; "
                f"<span style='color:#93A4BE;'>射程</span> <b>{hero.attack_range}格</b>"
            )
            stats_lbl = QLabel(stats_html)
            stats_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            stats_lbl.setStyleSheet(
                "font-size: 17.5px; padding: 6px 10px; background-color: rgba(255,255,255,10); border-radius: 5px;"
            )
            body.addWidget(stats_lbl)

            if hero.abilities:
                ab = hero.abilities[0]
                ab_box = QFrame()
                ab_box.setObjectName("AbBox")
                ab_box.setStyleSheet(
                    "QFrame#AbBox { background-color: rgba(10, 14, 21, 200); border-left: 3px solid #D8A85A; border-radius: 4px; }"
                )
                ab_lay = QVBoxLayout(ab_box)
                ab_lay.setContentsMargins(10, 8, 10, 8)
                ab_lay.setSpacing(6)
                sv_lines = " &nbsp;|&nbsp; ".join(
                    f"<span style='color:#95A8C4;'>{html.escape(sv.label)}:</span> <b style='color:#F7E5B7;'>{html.escape(sv.values)}</b>"
                    for sv in ab.special_values[:3]
                )
                title_html = (
                    f"<b style='color:#F2D79B; font-size:19px;'>[{html.escape(ab.damage_type or '技能')}] {html.escape(ab.name)}</b>"
                )
                ab_lay.addWidget(self._make_rich_label(title_html, "background: transparent; border: none;", pad_x=24))
                if sv_lines:
                    ab_lay.addWidget(
                        self._make_rich_label(sv_lines, "font-size: 15.5px; background: transparent; border: none;", pad_x=24)
                    )
                ab_lay.addWidget(
                    self._make_rich_label(
                        _format_rich_desc(ab.description),
                        "font-size: 17.5px; color: #EDF2FA; background: transparent; border: none;",
                        pad_x=24,
                    )
                )
                body.addWidget(ab_box)

            src_txt = (
                "场上伤害栏识别"
                if slot_label.startswith("场上")
                else ("羁绊精准推算上场棋子" if slot_label.startswith("推算") else "棋子图鉴预览")
            )
            foot = QLabel(f"云顶 / 金铲铲棋子 · {src_txt} ({int(round(conf * 100))}%)")
            foot.setStyleSheet("font-size: 14px; color: #7B8CA8;")
            foot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            foot.setAlignment(Qt.AlignmentFlag.AlignRight)
            body.addWidget(foot)
            return

        if is_lol_style:
            stats_html = (
                f"<span style='color:#93A4BE;'>基础生命</span> <b>{hero.base_health}</b> &nbsp;&nbsp; "
                f"<span style='color:#93A4BE;'>法力</span> <b>{hero.base_mana}</b> &nbsp;&nbsp; "
                f"<span style='color:#93A4BE;'>攻击</span> <b>{dmg_txt}</b> &nbsp;&nbsp; "
                f"<span style='color:#93A4BE;'>护甲</span> <b>{hero.armor}</b>"
            )
        else:
            stats_html = (
                f"<span style='color:#E06C75;'>力 {hero.str_base}+{hero.str_gain}</span> &nbsp;|&nbsp; "
                f"<span style='color:#61D672;'>敏 {hero.agi_base}+{hero.agi_gain}</span> &nbsp;|&nbsp; "
                f"<span style='color:#61AFEF;'>智 {hero.int_base}+{hero.int_gain}</span><br>"
                f"<span style='color:#93A4BE;'>血量</span> <b>{hero.base_health}</b> &nbsp; "
                f"<span style='color:#93A4BE;'>魔法</span> <b>{hero.base_mana}</b> &nbsp; "
                f"<span style='color:#93A4BE;'>攻击</span> <b>{dmg_txt}</b> &nbsp; "
                f"<span style='color:#93A4BE;'>护甲</span> <b>{hero.armor}</b>"
            )
        stats_lbl = QLabel(stats_html)
        stats_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        stats_lbl.setStyleSheet(
            "font-size: 17.5px; padding: 6px 10px; background-color: rgba(255,255,255,10); border-radius: 5px;"
        )
        body.addWidget(stats_lbl)

        # Render each ability as its own QLabel inside a uniquely named QFrame#AbBox (clean single gold bar,
        # large readable fonts, tight packing with ZERO wasted vertical empty space!)
        shown_abs = hero.abilities[:6]
        if shown_abs:
            ab_box = QFrame()
            ab_box.setObjectName("AbBox")
            ab_box.setStyleSheet(
                "QFrame#AbBox { background-color: rgba(10, 14, 21, 195); border-left: 3px solid #D8A85A; border-radius: 4px; }"
            )
            ab_lay = QVBoxLayout(ab_box)
            ab_lay.setContentsMargins(10, 8, 10, 8)
            ab_lay.setSpacing(6)
            qwer_idx = 0
            qwer_keys = ["Q", "W", "E", "R"]
            for ab in shown_abs:
                if is_lol_style:
                    if ab.is_innate:
                        tag = "被动"
                    else:
                        tag = qwer_keys[qwer_idx] if qwer_idx < 4 else "技能"
                        qwer_idx += 1
                else:
                    tag = "先天" if ab.is_innate else ("神杖" if ab.is_granted_by_scepter else ("魔晶" if ab.is_granted_by_shard else "技能"))
                full_desc = re.sub(r"\s+", " ", (ab.description or "").replace("\n", " ")).strip()
                cd_txt = f" (CD: {ab.cooldowns})" if ab.cooldowns else ""
                row_html = (
                    f"<b style='color:#F2D79B; font-size:18.5px;'>[{tag}] {html.escape(ab.name)}</b>"
                    f"<span style='color:#8FA6C4; font-size:16px;'>{html.escape(cd_txt)}</span><br>"
                    f"<span style='color:#EDF2FA; font-size:17.5px;'>{html.escape(full_desc)}</span>"
                )
                row_lbl = self._make_rich_label(row_html, "background: transparent; border: none;", pad_x=24)
                ab_lay.addWidget(row_lbl)
            body.addWidget(ab_box)

        # Full Scepter & Shard upgrades inside Hero Overview Card (no arbitrary truncation)
        agh_parts: list[str] = []
        for ab in hero.abilities:
            if ab.is_granted_by_scepter:
                txt = re.sub(r"\s+", " ", (ab.description or "").replace("\n", " ")).strip()
                agh_parts.append(f"<b style='color:#62B5FF;'>◆ 神杖新增 [{html.escape(ab.name)}]：</b>{html.escape(txt)}")
            elif ab.scepter_desc:
                txt = re.sub(r"\s+", " ", ab.scepter_desc.replace("\n", " ")).strip()
                agh_parts.append(f"<b style='color:#62B5FF;'>◆ 神杖 [{html.escape(ab.name)}]：</b>{html.escape(txt)}")
        for ab in hero.abilities:
            if ab.is_granted_by_shard:
                txt = re.sub(r"\s+", " ", (ab.description or "").replace("\n", " ")).strip()
                agh_parts.append(f"<b style='color:#52E2D5;'>◆ 魔晶新增 [{html.escape(ab.name)}]：</b>{html.escape(txt)}")
            elif ab.shard_desc:
                txt = re.sub(r"\s+", " ", ab.shard_desc.replace("\n", " ")).strip()
                agh_parts.append(f"<b style='color:#52E2D5;'>◆ 魔晶 [{html.escape(ab.name)}]：</b>{html.escape(txt)}")
        if agh_parts:
            agh_box = QFrame()
            agh_box.setObjectName("AghBox")
            agh_box.setStyleSheet(
                "QFrame#AghBox { background-color: rgba(20, 52, 86, 110); border: 1px solid rgba(98, 181, 255, 110); border-radius: 5px; }"
            )
            agh_lay = QVBoxLayout(agh_box)
            agh_lay.setContentsMargins(10, 7, 10, 7)
            agh_lay.setSpacing(4)
            for part in agh_parts[:4]:
                agh_lay.addWidget(self._make_rich_label(part, "font-size: 16.5px; color: #D4E8FA; background: transparent; border: none;", pad_x=24))
            body.addWidget(agh_box)

        if hero.facets:
            for f in hero.facets[:2]:
                f_lbl = self._make_rich_label(
                    f"<b style='color:#9DD1FF;'>命石 · {html.escape(f.title)}：</b>{html.escape(f.description)}",
                    "font-size: 16.5px; color: #B8C8DF;",
                )
                body.addWidget(f_lbl)

        is_lol_hero = ("\\lol\\" in (hero.portrait_path or "").lower()) or ("/lol/" in (hero.portrait_path or "").lower())
        game_label = "英雄联盟" if is_lol_hero else "DOTA 2"
        src_map = {
            "topbar_slot": "队友栏识别" if is_lol_hero else "顶部英雄栏",
            "anchored_slot": "定锚坐标映射",
            "preview": "图鉴预览",
        }
        foot = QLabel(f"{game_label} 英雄速览 · {src_map.get(source, source)} ({int(round(conf * 100))}%)")
        foot.setStyleSheet("font-size: 14px; color: #7B8CA8;")
        foot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        foot.setAlignment(Qt.AlignmentFlag.AlignRight)
        body.addWidget(foot)

    def _render_trait(self, trait: TraitInfo, slot_label: str, source: str, conf: float) -> None:
        """Render rich TFT / JCC Trait synergy tooltip with tier breakpoints & full champion roster."""
        body = self._replace_content()

        header = QHBoxLayout()
        header.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setFixedSize(56, 56)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pm = QPixmap()
        if trait.icon_path and Path(trait.icon_path).exists():
            pm.load(trait.icon_path)
        if not pm.isNull():
            icon_lbl.setPixmap(
                pm.scaled(42, 42, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
        icon_lbl.setStyleSheet(
            "background-color: rgba(34, 43, 58, 220); border: 1px solid #D8A85A; border-radius: 8px;"
        )
        header.addWidget(icon_lbl)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)
        name_lbl = QLabel(f"<b style='font-size:22px; color:#F6E3BA;'>{html.escape(trait.name)}</b>")
        title_col.addWidget(name_lbl)
        tiers_str = " / ".join(k for k, _ in trait.levels) if trait.levels else ""
        sub_txt = f"云顶 / 金铲铲 · {trait.kind}" + (f" · 阶层 ({tiers_str})" if tiers_str else "")
        sub_lbl = QLabel(f"<span style='color:#8EC4F5; font-size:15.5px;'>{html.escape(sub_txt)}</span>")
        title_col.addWidget(sub_lbl)
        header.addLayout(title_col, 1)
        body.addLayout(header)

        if trait.description:
            body.addWidget(
                self._make_rich_label(
                    _format_rich_desc(trait.description),
                    "font-size: 17px; color: #EDF2FA; padding: 6px 2px;",
                )
            )

        if trait.levels:
            lv_box = QFrame()
            lv_box.setObjectName("TraitLvBox")
            lv_box.setStyleSheet(
                "QFrame#TraitLvBox { background-color: rgba(20, 32, 48, 195); border-left: 3px solid #D8A85A; border-radius: 5px; }"
            )
            lv_lay = QVBoxLayout(lv_box)
            lv_lay.setContentsMargins(10, 7, 10, 7)
            lv_lay.setSpacing(4)
            for k, eff in trait.levels:
                # Avoid duplicating "(2)" if Tencent already prefixed it
                eff_txt = eff.strip()
                prefix = "" if eff_txt.startswith(f"({k})") else f"({k}) "
                row_html = f"<b style='color:#F3CF86;'>{html.escape(prefix)}</b><span style='color:#E5EEF9;'>{html.escape(eff_txt)}</span>"
                lv_lay.addWidget(
                    self._make_rich_label(row_html, "font-size: 16.5px; background: transparent; border: none;", pad_x=24)
                )
            body.addWidget(lv_box)

        if trait.champions:
            cost_colors = {
                "1": "#B9C5D6",
                "2": "#5CD685",
                "3": "#5BA8F5",
                "4": "#C678DD",
                "5": "#F0B94B",
            }
            ch_box = QFrame()
            ch_box.setObjectName("TraitChampBox")
            ch_box.setStyleSheet(
                "QFrame#TraitChampBox { background-color: rgba(12, 18, 28, 210); border: 1px solid rgba(98, 181, 255, 95); border-radius: 5px; }"
            )
            ch_lay = QVBoxLayout(ch_box)
            ch_lay.setContentsMargins(10, 7, 10, 7)
            ch_lay.setSpacing(4)
            ch_lay.addWidget(
                self._make_rich_label(
                    f"<b style='color:#7EC8FF; font-size:15.5px;'>◆ 所属棋子 ({len(trait.champions)} 位)：</b>",
                    "background: transparent; border: none;",
                    pad_x=24,
                )
            )
            pills: list[str] = []
            for c in trait.champions:
                cc = cost_colors.get(str(c.get("cost", "1")), "#F0B94B")
                sk = f"({c['skill']})" if c.get("skill") else ""
                pills.append(
                    f"<b style='color:{cc};'>[{html.escape(str(c.get('cost', '1')))}费] {html.escape(c.get('name', ''))}</b>"
                    f"<span style='color:#93A4BE;'>{html.escape(sk)}</span>"
                )
            ch_lay.addWidget(
                self._make_rich_label(
                    " &nbsp;·&nbsp; ".join(pills),
                    "font-size: 16px; background: transparent; border: none;",
                    pad_x=24,
                )
            )
            body.addWidget(ch_box)

        foot = QLabel(f"云顶 / 金铲铲羁绊 · 左侧羁绊栏 ({int(round(conf * 100))}%)")
        foot.setStyleSheet("font-size: 14px; color: #7B8CA8;")
        foot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        foot.setAlignment(Qt.AlignmentFlag.AlignRight)
        body.addWidget(foot)

    def _render_augment(self, aug: AugmentInfo, slot_label: str, source: str, conf: float) -> None:
        """Render TFT / JCC Hexcore Augment (海克斯强化符文) tooltip card."""
        body = self._replace_content()

        tier_colors = {"白银": "#C6D3E6", "黄金": "#F3CF86", "棱彩": "#E28CFF"}
        tc = tier_colors.get(aug.tier, "#F3CF86")

        header = QHBoxLayout()
        header.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setFixedSize(60, 60)
        icon_lbl.setPixmap(self._load_pixmap(aug.icon_path, 60, 60))
        icon_lbl.setStyleSheet(f"border: 2px solid {tc}; border-radius: 7px;")
        header.addWidget(icon_lbl)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)
        title_col.addWidget(QLabel(f"<b style='font-size:22px; color:#F6E3BA;'>{html.escape(aug.name)}</b>"))
        title_col.addWidget(
            QLabel(f"<b style='font-size:15.5px; color:{tc};'>海克斯强化符文 · {html.escape(aug.tier)}阶</b>")
        )
        header.addLayout(title_col, 1)
        body.addLayout(header)

        if aug.description:
            desc_box = QFrame()
            desc_box.setObjectName("AugBox")
            desc_box.setStyleSheet(
                f"QFrame#AugBox {{ background-color: rgba(18, 26, 40, 210); border-left: 3px solid {tc}; border-radius: 5px; }}"
            )
            d_lay = QVBoxLayout(desc_box)
            d_lay.setContentsMargins(11, 9, 11, 9)
            d_lay.addWidget(
                self._make_rich_label(
                    _format_rich_desc(aug.description),
                    "font-size: 17.5px; color: #EDF2FA; background: transparent; border: none;",
                    pad_x=24,
                )
            )
            body.addWidget(desc_box)

        ic_low = (aug.icon_path or "").lower()
        is_lol_aug = ("\\lol\\" in ic_low) or ("/lol/" in ic_low) or (aug.id or "").startswith("ARAM_")
        foot_prefix = "英雄联盟海克斯大乱斗 · 强化符文识别" if is_lol_aug else "云顶 / 金铲铲海克斯强化 · 柱体图标识别"
        foot = QLabel(f"{foot_prefix} ({int(round(conf * 100))}%)")
        foot.setStyleSheet("font-size: 14px; color: #7B8CA8;")
        foot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        foot.setAlignment(Qt.AlignmentFlag.AlignRight)
        body.addWidget(foot)

    def _position_smartly(
        self,
        phys_x: int,
        phys_y: int,
        anchor_rect: Optional[Rect],
        prefer_below: bool = False,
    ) -> None:
        pt = phys_point_to_qt(phys_x, phys_y)
        sc = QGuiApplication.screenAt(pt) or QGuiApplication.primaryScreen()
        avail = sc.availableGeometry()

        w = self.width()
        h = max(self.height(), self.sizeHint().height())
        margin = 14

        if prefer_below:
            x = pt.x() - w // 2
            y = pt.y() + 26
        else:
            # Always place bottom HUD tooltips strictly ABOVE the hovered icon so they never fall off-screen
            x = pt.x() - w // 2
            y = pt.y() - h - 26
            if y < avail.top() + margin:
                y = avail.top() + margin

        # Strictly clamp inside visible screen bounds (both X and Y)
        if x + w > avail.right() - margin:
            x = avail.right() - w - margin
        if x < avail.left() + margin:
            x = avail.left() + margin
        if y + h > avail.bottom() - margin:
            y = avail.bottom() - h - margin
        if y < avail.top() + margin:
            y = avail.top() + margin

        self.move(int(x), int(y))
