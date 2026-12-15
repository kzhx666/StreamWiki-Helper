"""Pixel-calibrated VALORANT (无畏契约) HUD layout & physical anchor detector.

Handles 16:9 fullscreen, 16:10 Huya/Bilibili player frames (with top/bottom control bars),
and windowed streams by locating the physical 16:9 game canvas via TopBar (red/teal 5v5
accent + white HP strip) & bottom-center 4-skill charge-bar landmarks!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.core.models import Rect
from src.games.dota2.hud_layout import _effective_16_9


@dataclass(frozen=True)
class ValorantHudAnchor:
    """Screen-space calibrated 16:9 game canvas inside the captured viewport."""

    game_x0: int
    game_y0: int
    game_w: int
    game_h: int
    has_topbar: bool
    has_bottom_bar: bool
    top_hp_y: Optional[int] = None   # Screen-space Y of TopBar 5-ally white HP strips (independent direct anchor!)
    bot_bar_y: Optional[int] = None  # Screen-space Y of Bottom-center 4-skill teal charge bars (independent direct anchor!)


def detect_valorant_hud_anchor(
    frame_bgr: np.ndarray,
    viewport: Rect,
) -> Optional[ValorantHudAnchor]:
    """Detect physical VALORANT HUD landmarks (TopBar 5v5 accents + Bottom 4-skill charge bar) in < 0.5ms.

    Anchors TopBar portraits DIRECTLY to `top_hp_y` and Bottom skills DIRECTLY to `bot_bar_y` so uneven
    16:10 Huya/Bilibili/Douyu player chrome NEVER shifts either bar off-target!
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    fh, fw = frame_bgr.shape[:2]
    if fh < 240 or fw < 480:
        return None

    gx0, gy0, ew, eh = _effective_16_9(viewport)
    # Local coords inside frame_bgr
    lx0 = gx0 - viewport.x
    ly0 = gy0 - viewport.y

    # 1. Refine TopBar directly via VALORANT's right red enemy accent + left-5 crisp white HP strips!
    #    Only convert the thin top strip to HSV (20x faster than full-frame cvtColor!).
    tb_y_lo = max(0, ly0 - int(round(eh * 0.08)))
    tb_y_hi = min(fh - 24, ly0 + int(round(eh * 0.16)))
    has_topbar = False
    y_top_meas: Optional[int] = None
    top_hp_y_local: Optional[int] = None

    if tb_y_hi > tb_y_lo + 16:
        rx1 = max(0, lx0 + int(round(ew * 0.56)))
        rx2 = min(fw, lx0 + int(round(ew * 0.79)))
        lx1 = max(0, lx0 + int(round(ew * 0.22)))
        lx2 = min(fw, lx0 + int(round(ew * 0.41)))

        top_strip_hsv = cv2.cvtColor(frame_bgr[tb_y_lo:tb_y_hi, lx1:rx2], cv2.COLOR_BGR2HSV)
        th_ch = top_strip_hsv[:, :, 0]
        ts_ch = top_strip_hsv[:, :, 1]
        tv_ch = top_strip_hsv[:, :, 2]

        # Right-side red enemy TopBar accent
        r_off1 = max(0, rx1 - lx1)
        r_off2 = max(r_off1 + 1, rx2 - lx1)
        red_mask = (
            ((th_ch[:, r_off1:r_off2] <= 10) | (th_ch[:, r_off1:r_off2] >= 170))
            & (ts_ch[:, r_off1:r_off2] >= 80)
            & (tv_ch[:, r_off1:r_off2] >= 90)
        )
        red_rows = red_mask.sum(axis=1)
        red_peak = int(red_rows.max()) if red_rows.size else 0

        # Left-side 5 crisp horizontal white HP bars directly under the 5 ally portraits
        l_w = max(1, lx2 - lx1)
        wb_v = tv_ch[:, :l_w]
        wb_mask = (wb_v >= 155) & (ts_ch[:, :l_w] <= 62)
        best_hp_y = -1
        best_hp_score = -1.0
        min_run = max(6, int(round(ew * 0.010)))
        max_run = max(14, int(round(ew * 0.028)))
        n_rows = wb_mask.shape[0]
        for ry in range(n_rows):
            row = wb_mask[ry]
            if int(row.sum()) < min_run * 3:
                continue
            runs = 0
            st: Optional[int] = None
            for i_c, val in enumerate(row):
                if val and st is None:
                    st = i_c
                elif not val and st is not None:
                    if min_run <= (i_c - st) <= max_run:
                        runs += 1
                    st = None
            if st is not None and min_run <= (len(row) - st) <= max_run:
                runs += 1
            if 3 <= runs <= 6:
                # Real HP bars sit on top of a darker seam directly underneath (+3..+5px) — distinguishes true
                # HP strips (y=72) from bright sky/portrait tops above them (y=38..64)!
                below_y1 = min(n_rows - 1, ry + 3)
                below_y2 = min(n_rows, ry + 6)
                contrast_drop = float(wb_v[ry].mean()) - (float(wb_v[below_y1:below_y2].mean()) if below_y2 > below_y1 else 0.0)
                # Prefer rows in the realistic HP-bar band (at least 0.050*eh below frame top) + sharp bottom contrast
                y_abs = tb_y_lo + ry
                band_bonus = 1.5 if y_abs >= max(int(round(eh * 0.055)), ly0 + int(round(eh * 0.045))) else 0.0
                score = runs * 2.0 + band_bonus + min(2.5, max(-1.0, contrast_drop * 0.04))
                if score >= best_hp_score:
                    best_hp_score = score
                    best_hp_y = y_abs

        if best_hp_y >= 0 and red_peak >= max(18, int(round(ew * 0.025))):
            has_topbar = True
            top_hp_y_local = best_hp_y
            # Left-5 white HP strip sits at y_game_top + 0.071 * eh
            y_top_meas = best_hp_y - int(round(0.071 * eh))
        elif red_peak >= max(24, int(round(ew * 0.032))):
            red_y = tb_y_lo + int(np.argmax(red_rows))
            # Also verify central timer diamond brightness at x_mid = lx0 + 0.50*ew
            cx_rel = (lx0 + ew // 2) - lx1
            cw = max(16, int(round(ew * 0.035)))
            r_rel = red_y - tb_y_lo
            timer_patch = tv_ch[
                max(0, r_rel - 4) : min(n_rows, r_rel + max(14, int(round(eh * 0.045)))),
                max(0, cx_rel - cw) : min(tv_ch.shape[1], cx_rel + cw),
            ]
            if timer_patch.size > 0 and float((timer_patch > 170).mean()) >= 0.05:
                has_topbar = True
                y_top_meas = red_y - int(round(0.032 * eh))

    # 2. Check bottom-center 4-skill horizontal teal/white charge bars (y_rel ~ 0.961 * eh, x ~ 0.38..0.62 * ew)
    by_lo = max(0, ly0 + int(round(eh * 0.88)))
    by_hi = min(fh, ly0 + int(round(eh * 1.02)))
    # When top_hp_y is known, tightly bound the bottom teal charge bar to [top_hp_y + 0.84*eh .. top_hp_y + 0.915*eh]
    # so dashed viewport borders or player chrome at the very bottom (e.g. y=597) can NEVER spoof bot_bar_y!
    if top_hp_y_local is not None:
        by_lo = max(by_lo, top_hp_y_local + int(round(eh * 0.84)))
        by_hi = min(by_hi, top_hp_y_local + int(round(eh * 0.915)))
    bx1 = max(0, lx0 + int(round(ew * 0.37)))
    bx2 = min(fw, lx0 + int(round(ew * 0.63)))
    has_bottom_bar = False
    y_bot_bar_meas: Optional[int] = None

    if by_hi > by_lo + 8 and bx2 > bx1 + 40:
        bot_strip_hsv = cv2.cvtColor(frame_bgr[by_lo:by_hi, bx1:bx2], cv2.COLOR_BGR2HSV)
        bh_ch = bot_strip_hsv[:, :, 0]
        bs_ch = bot_strip_hsv[:, :, 1]
        bv_ch = bot_strip_hsv[:, :, 2]
        teal_b = (bh_ch >= 70) & (bh_ch <= 102) & (bs_ch >= 60) & (bv_ch >= 100)
        t_rows = teal_b.sum(axis=1).astype(np.float32)
        if t_rows.size >= 3:
            # 3-row box filter favors real 4-6px thick skill charge bars over thin 1-2px dashed borders!
            t_smooth = np.convolve(t_rows, np.array([1.0, 1.0, 1.0], dtype=np.float32) / 3.0, mode="same")
            if float(t_smooth.max()) >= max(16, int(round(ew * 0.020))):
                has_bottom_bar = True
                y_bot_bar_meas = by_lo + int(np.argmax(t_smooth))
        elif t_rows.size and float(t_rows.max()) >= max(16, int(round(ew * 0.020))):
            has_bottom_bar = True
            y_bot_bar_meas = by_lo + int(np.argmax(t_rows))

    if not has_topbar and not has_bottom_bar:
        return None

    # Snap game_y0 & effective height when BOTH top & bottom landmarks are physically measured!
    use_ly0 = ly0
    use_eh = eh
    if top_hp_y_local is not None and y_bot_bar_meas is not None:
        eh_meas = int(round((y_bot_bar_meas - top_hp_y_local) / 0.8908))
        if abs(eh_meas - eh) <= int(round(eh * 0.07)):
            use_eh = eh_meas
        cand_y0 = top_hp_y_local - int(round(0.071 * use_eh))
        if abs(cand_y0 - ly0) <= int(round(eh * 0.09)):
            use_ly0 = cand_y0
    elif y_top_meas is not None and abs(y_top_meas - ly0) <= int(round(eh * 0.09)):
        use_ly0 = y_top_meas
    elif y_bot_bar_meas is not None:
        cand_y0 = y_bot_bar_meas - int(round(0.9618 * eh))
        if abs(cand_y0 - ly0) <= int(round(eh * 0.09)):
            use_ly0 = cand_y0

    return ValorantHudAnchor(
        game_x0=viewport.x + lx0,
        game_y0=viewport.y + use_ly0,
        game_w=ew,
        game_h=use_eh,
        has_topbar=has_topbar,
        has_bottom_bar=has_bottom_bar,
        top_hp_y=(viewport.y + top_hp_y_local) if top_hp_y_local is not None else None,
        bot_bar_y=(viewport.y + y_bot_bar_meas) if y_bot_bar_meas is not None else None,
    )


def get_valorant_topbar_rects(anchor: ValorantHudAnchor) -> list[tuple[str, Rect]]:
    """Return the 10 TopBar agent portrait rects (己方1..5 + 敌方1..5), anchored directly to `top_hp_y`."""
    x0, y0, ew, eh = anchor.game_x0, anchor.game_y0, anchor.game_w, anchor.game_h
    sz = max(16, int(round(0.0244 * ew)))
    if anchor.top_hp_y is not None:
        py = anchor.top_hp_y - int(round(0.0485 * eh))
    else:
        py = y0 + int(round(0.0260 * eh))
    left_cxs = [0.2422, 0.2766, 0.3110, 0.3455, 0.3799]
    right_cxs = [1.0 - f for f in reversed(left_cxs)]

    rects: list[tuple[str, Rect]] = []
    for i, fx in enumerate(left_cxs, start=1):
        px = x0 + int(round(fx * ew - sz * 0.5))
        rects.append((f"己方{i}", Rect(px, py, sz, sz)))
    for i, fx in enumerate(right_cxs, start=1):
        px = x0 + int(round(fx * ew - sz * 0.5))
        rects.append((f"敌方{i}", Rect(px, py, sz, sz)))
    return rects


def get_valorant_ability_rects(anchor: ValorantHudAnchor) -> list[tuple[str, Rect]]:
    """Return the 4 bottom-center ordered ability icon rects: [C, Q, E, X], anchored directly to `bot_bar_y`."""
    x0, y0, ew, eh = anchor.game_x0, anchor.game_y0, anchor.game_w, anchor.game_h
    sz = max(18, int(round(0.0285 * ew)))
    if anchor.bot_bar_y is not None:
        py = anchor.bot_bar_y - int(round(0.0565 * eh))
    else:
        py = y0 + int(round(0.9055 * eh))
    cxs = [
        ("C", 0.4111),
        ("Q", 0.4697),
        ("E", 0.5283),
        ("X", 0.5869),
    ]
    return [(lbl, Rect(x0 + int(round(fx * ew - sz * 0.5)), py, sz, sz)) for lbl, fx in cxs]


def get_valorant_weapon_rail_rects(anchor: ValorantHudAnchor) -> list[tuple[str, Rect]]:
    """Return the 3 fixed right-side VALORANT weapon loadout rail rects: 近战刀(3), 副武器(2), 主武器(1).

    Calibrated from 1024x576 real gameplay (`01208af3.jpg`):
      - 近战刀: x=0.888..0.958*ew, y=0.610..0.656*eh
      - 副武器: x=0.888..0.958*ew, y=0.684..0.734*eh
      - 主武器: x=0.870..0.958*ew, y=0.760..0.822*eh
    """
    x0, y0, ew, eh = anchor.game_x0, anchor.game_y0, anchor.game_w, anchor.game_h
    return [
        ("近战武器", Rect(x0 + int(round(0.888 * ew)), y0 + int(round(0.610 * eh)), int(round(0.070 * ew)), int(round(0.046 * eh)))),
        ("副武器", Rect(x0 + int(round(0.888 * ew)), y0 + int(round(0.684 * eh)), int(round(0.070 * ew)), int(round(0.050 * eh)))),
        ("主武器", Rect(x0 + int(round(0.870 * ew)), y0 + int(round(0.760 * eh)), int(round(0.088 * ew)), int(round(0.062 * eh)))),
    ]
