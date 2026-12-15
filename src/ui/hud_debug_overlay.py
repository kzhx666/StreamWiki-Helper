"""Optional click-through wireframe overlay showing anchored Dota 2 HUD slots (skills, items, topbar)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPointF, QRect, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QWidget

from src.core.models import AnchorSnapshot
from src.ui.dpi_utils import apply_win32_click_through, phys_rect_to_qt


class HudDebugOverlay(QWidget):
    """Draws subtle click-through bounding boxes over anchored skill, item & topbar slots."""

    def __init__(self) -> None:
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
        self._snapshot: Optional[AnchorSnapshot] = None

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        apply_win32_click_through(self)

    def update_snapshot(self, snap: AnchorSnapshot, enabled: bool) -> None:
        self._snapshot = snap
        if not enabled or snap.viewport is None:
            self.hide()
            return
        union = QRect()
        for sc in QGuiApplication.screens():
            union = union.united(sc.geometry())
        self.setGeometry(union)
        if not self.isVisible():
            self.show()
            apply_win32_click_through(self)
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        snap = self._snapshot
        if snap is None or snap.viewport is None:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        offset = self.geometry().topLeft()

        vp_q = phys_rect_to_qt(snap.viewport).translated(-offset)
        vp_pen = QPen(QColor(82, 226, 213, 180), 2, Qt.PenStyle.DashLine)
        painter.setPen(vp_pen)
        painter.drawRect(vp_q)

        is_tft = ("羁绊:" in snap.source) or any(s.kind == "trait" for s in snap.ability_slots)
        is_dbd = snap.source.startswith("DBD")
        is_val = snap.source.startswith(("VAL", "无畏契约"))
        is_hs = snap.source.startswith(("HS", "炉石"))
        if is_tft:
            ac_tag = "金铲铲" if snap.source.startswith("JCC") else "云顶"
            tr_cnt = sum(1 for s in snap.ability_slots if s.kind == "trait")
            hx_cnt = sum(1 for s in snap.ability_slots if s.kind == "augment")
            badge_txt = f"{ac_tag} · 羁{tr_cnt} 装{len(snap.item_slots)} 海{hx_cnt}"
            dot_color = QColor(56, 189, 248) if ac_tag == "云顶" else QColor(245, 166, 35)
        elif is_dbd:
            badge_txt = f"DBD · 技{len(snap.ability_slots)} 物{len(snap.item_slots)} 人{len(snap.topbar_slots)}"
            dot_color = QColor(182, 102, 250)
        elif is_hs:
            hs_tag = "战棋" if "战棋" in snap.source else "炉石"
            badge_txt = f"{hs_tag} · 场{len(snap.item_slots)} 技{len(snap.ability_slots)} 英{len(snap.topbar_slots)}"
            dot_color = QColor(245, 184, 65)
        elif is_val:
            if snap.active_hero:
                pct = int(round(snap.active_hero_confidence * 100))
                badge_txt = f"无畏 · {snap.active_hero.name} {pct}%"
                dot_color = QColor(255, 70, 85)
            else:
                badge_txt = f"无畏 · 顶栏{len(snap.topbar_slots)}"
                dot_color = QColor(255, 70, 85)
        else:
            game_tag = "LoL" if snap.source.startswith("LOL") else "D2"
            if snap.active_hero:
                pct = int(round(snap.active_hero_confidence * 100))
                badge_txt = f"{game_tag} · {snap.active_hero.name} {pct}%"
                dot_color = QColor(16, 185, 129)
            else:
                badge_txt = f"{game_tag} · 待定锚"
                dot_color = QColor(245, 158, 11)

        # Ultra-compact rounded pill strictly inside top-left margin (<= 19% width) so it NEVER covers topbar heroes
        pill_font = QFont("Microsoft YaHei UI", 8)
        painter.setFont(pill_font)
        fm = QFontMetrics(pill_font)
        max_pill_w = max(96, min(210, int(vp_q.width() * 0.19)))
        text_w = fm.horizontalAdvance(badge_txt)
        pill_w = min(max_pill_w, text_w + 22)
        pill_h = 18
        badge_rect = QRect(vp_q.left() + 6, vp_q.top() + 6, pill_w, pill_h)

        painter.save()
        painter.setPen(QPen(QColor(255, 255, 255, 34), 1))
        painter.setBrush(QColor(11, 14, 21, 185))
        painter.drawRoundedRect(badge_rect, 9, 9)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_color)
        painter.drawEllipse(badge_rect.left() + 6, badge_rect.top() + 6, 6, 6)
        painter.setPen(QColor(240, 232, 210, 235))
        elided = fm.elidedText(badge_txt, Qt.TextElideMode.ElideRight, pill_w - 20)
        painter.drawText(badge_rect.adjusted(15, 0, -5, 0), Qt.AlignmentFlag.AlignVCenter, elided)
        painter.restore()

        slot_font = QFont("Microsoft YaHei UI", 8)
        painter.setFont(slot_font)

        # Draw anchored bottom ability slots (amber), Talent Tree (gold), & Aghanim's Scepter/Shard (sapphire)
        ab_pen = QPen(QColor(245, 194, 92, 220), 2)
        tal_pen = QPen(QColor(240, 178, 72, 230), 2)
        agh_pen = QPen(QColor(98, 181, 255, 230), 2)
        for slot in snap.ability_slots:
            r = phys_rect_to_qt(slot.rect).translated(-offset)
            if slot.kind == "talents":
                painter.setPen(tal_pen)
                painter.drawRect(r)
                painter.drawText(r.left() - 2, r.top() - 4, "天赋树")
            elif slot.kind == "aghanims":
                painter.setPen(agh_pen)
                painter.drawRect(r)
                painter.drawText(r.left() - 2, r.top() - 4, "A杖/魔晶")
            elif slot.kind == "trait":
                painter.setPen(tal_pen)
                painter.drawRect(r)
                tname = slot.trait.name if slot.trait else slot.label
                painter.drawText(r.right() + 4, r.top() + 14, tname)
            elif slot.kind == "augment":
                painter.setPen(QPen(QColor(226, 140, 255, 235), 2))
                painter.drawRect(r)
                aname = slot.augment.name if slot.augment else slot.label
                # Stagger odd/even Hex labels vertically so 3/4/5 adjacent Hex names never collide!
                digits = "".join(ch for ch in slot.label if ch.isdigit())
                idx_num = int(digits) if digits else 1
                ty = (r.top() - 4) if (idx_num % 2 == 1) else (r.top() - 16)
                painter.drawText(r.left() - 2, ty, aname[:4])
            elif slot.kind == "hero":
                painter.setPen(QPen(QColor(118, 198, 255, 220), 2))
                painter.drawRect(r)
                hname = slot.hero.name if slot.hero else ""
                painter.drawText(r.left() + 1, r.top() - 4, f"{slot.label}:{hname[:4]}")
            elif slot.shape == "diamond":
                painter.setPen(ab_pen)
                cx = r.left() + r.width() * 0.5
                cy = r.top() + r.height() * 0.5
                diamond = QPolygonF(
                    [
                        QPointF(cx, r.top()),
                        QPointF(r.right(), cy),
                        QPointF(cx, r.bottom()),
                        QPointF(r.left(), cy),
                    ]
                )
                painter.drawPolygon(diamond)
                ab_name = slot.ability.name if slot.ability else slot.label
                short_nm = ab_name[:5]
                if "上" in slot.label:
                    painter.drawText(int(cx - 22), r.top() - 5, short_nm)
                elif "下" in slot.label:
                    painter.drawText(int(cx - 22), r.bottom() + 14, short_nm)
                elif "左" in slot.label:
                    painter.drawText(r.left() - 48, int(cy + 4), short_nm)
                elif "右" in slot.label:
                    painter.drawText(r.right() + 4, int(cy + 4), short_nm)
                else:
                    painter.drawText(r.left() + 1, r.top() - 4, short_nm)
            else:
                painter.setPen(ab_pen)
                painter.drawRect(r)
                ab_name = slot.ability.name if slot.ability else ""
                painter.drawText(r.left() + 1, r.top() - 4, f"{slot.label}:{ab_name[:4]}")

        # Draw anchored inventory / neutral / TP / Killer Power slots
        it_pen = QPen(QColor(89, 200, 245, 220), 2)
        for slot in snap.item_slots:
            r = phys_rect_to_qt(slot.rect).translated(-offset)
            if slot.kind == "ability" and slot.ability is not None:
                painter.setPen(ab_pen)
                painter.drawRect(r)
                painter.drawText(r.left() + 1, r.bottom() + 11, slot.ability.name[:5])
            else:
                painter.setPen(it_pen)
                if is_hs:
                    painter.drawRoundedRect(r, r.width() * 0.32, r.height() * 0.28)
                    it_name = slot.item.name if slot.item else ""
                    painter.drawText(r.left() + 1, r.top() - 4, it_name[:5])
                else:
                    painter.drawRect(r)
                    it_name = slot.item.name if slot.item else ""
                    if slot.label.startswith("配件"):
                        painter.drawText(max(2, r.left() - 44), r.top() + r.height() // 2 + 4, it_name[:4])
                    else:
                        painter.drawText(r.left() + 1, r.bottom() + 11, it_name[:4])

        # Draw anchored topbar / LoL teammate hero portraits in cool sky-blue (B > G > R, NEVER green/bronze!)
        # so Windows 10 layered-window capture can NEVER feed debug wireframes back into green HP-bar detectors!
        tb_pen = QPen(QColor(118, 198, 255, 205), 1.5)
        painter.setPen(tb_pen)
        is_lol = snap.source.startswith("LOL")
        for slot in snap.topbar_slots:
            r = phys_rect_to_qt(slot.rect).translated(-offset)
            painter.setPen(tb_pen)
            if slot.label.startswith("逃生者"):
                painter.drawEllipse(r)
                if slot.hero:
                    painter.drawText(r.right() + 5, r.top() + r.height() // 2 + 4, slot.hero.name[:6])
            else:
                painter.drawRect(r)
                if slot.hero:
                    if slot.label.startswith("场上"):
                        painter.drawText(r.left() - 44, r.top() + 14, slot.hero.name[:4])
                    elif slot.label.startswith("排行"):
                        painter.drawText(r.right() + 4, r.top() + r.height() // 2 + 4, slot.hero.name[:5])
                    else:
                        ty = (r.top() - 4) if (is_lol or is_hs) else (r.bottom() + 12)
                        painter.drawText(r.left() + 1, ty, slot.hero.name[:6])
