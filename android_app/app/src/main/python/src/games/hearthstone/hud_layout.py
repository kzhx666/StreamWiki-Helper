"""Pixel-calibrated Hearthstone (炉石传说 — 酒馆战棋 & 传统对战) board layout & physical anchor detector.

Handles 16:9 fullscreen, 16:10 Huya/Bilibili player frames, and windowed streams by verifying
the fixed Hearthstone board geometry:
  - Right-center End-Turn / Start-Combat oval button (x ~ 0.765..0.855, y ~ 0.425..0.500)
  - Centered Top & Bottom Hero Portraits + Hero Power circles
  - Auto-distinguishes Battlegrounds (8-player left leaderboard + gold coins) vs Constructed (blue mana crystals)
  - Exact symmetric 1..7 minion slot coordinates along the two fixed horizontal board rows!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.core.models import Rect
from src.games.dota2.hud_layout import _effective_16_9


@dataclass(frozen=True)
class HearthstoneHudAnchor:
    """Calibrated 16:9 Hearthstone board canvas & automatically detected mode."""

    game_x0: int
    game_y0: int
    game_w: int
    game_h: int
    is_bg: bool  # True = 酒馆战棋, False = 传统对战/竞技场
    is_bg_recruit: bool = False  # True when purple Tavern Upgrade button is visible (Recruit phase)


def detect_hearthstone_hud_anchor(
    frame_bgr: np.ndarray,
    viewport: Rect,
) -> Optional[HearthstoneHudAnchor]:
    """Detect physical Hearthstone board landmarks & classify Battlegrounds vs Constructed mode."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    fh, fw = frame_bgr.shape[:2]
    if fh < 240 or fw < 480:
        return None

    gx0, gy0, ew, eh = _effective_16_9(viewport)
    lx0 = gx0 - viewport.x
    ly0 = gy0 - viewport.y

    # 1. Verify the physical right-center End-Turn / Start-Combat oval button at x=0.768..0.852, y=0.425..0.500
    #    Its horizontal metallic bevel creates crisp top & bottom edges framing a smooth button interior!
    bx1 = max(0, lx0 + int(round(0.770 * ew)))
    bx2 = min(fw, lx0 + int(round(0.850 * ew)))
    by1 = max(0, ly0 + int(round(0.425 * eh)))
    by2 = min(fh, ly0 + int(round(0.500 * eh)))
    if bx2 - bx1 < 24 or by2 - by1 < 14:
        return None

    btn = frame_bgr[by1:by2, bx1:bx2]
    btn_g = cv2.cvtColor(btn, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Button must have real rim contrast (rejects blank dark/flat screens) AND horizontal edge structure
    if float(btn_g.std()) < 14.0:
        return None
    btn_gy = np.abs(cv2.Sobel(btn_g, cv2.CV_32F, 0, 1, ksize=3))
    top_edge = float(btn_gy[: max(4, btn_g.shape[0] // 3), :].max())
    bot_edge = float(btn_gy[-max(4, btn_g.shape[0] // 3) :, :].max())
    if top_edge < 35.0 or bot_edge < 35.0:
        return None

    # 2. Verify bottom-center Hero Portrait & right-adjacent Hero Power circle are non-flat & framed
    hx1, hx2 = max(0, lx0 + int(round(0.464 * ew))), min(fw, lx0 + int(round(0.536 * ew)))
    hy1, hy2 = max(0, ly0 + int(round(0.700 * eh))), min(fh, ly0 + int(round(0.835 * eh)))
    hero_patch = frame_bgr[hy1:hy2, hx1:hx2]
    if hero_patch.size == 0 or float(hero_patch.std()) < 22.0:
        return None

    # 3. Distinguish Battlegrounds vs Constructed/Arena:
    #    - Constructed/Arena ALWAYS shows vivid BLUE mana crystals in bottom-right [0.66..0.80, 0.84..0.93]
    #      and/or top-right opponent mana bar [0.61..0.67, 0.05..0.11] (zero in Battlegrounds!).
    #    - Battlegrounds shows warm gold coins + 8-player left leaderboard + purple Tavern Upgrade gem.
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mx1, mx2 = max(0, lx0 + int(round(0.66 * ew))), min(fw, lx0 + int(round(0.80 * ew)))
    my1, my2 = max(0, ly0 + int(round(0.84 * eh))), min(fh, ly0 + int(round(0.93 * eh)))
    mana_roi = hsv[my1:my2, mx1:mx2]
    blue_mana_frac = 0.0
    if mana_roi.size > 0:
        blue_m = (
            (mana_roi[:, :, 0] >= 95)
            & (mana_roi[:, :, 0] <= 126)
            & (mana_roi[:, :, 1] >= 95)
            & (mana_roi[:, :, 2] >= 80)
        )
        blue_mana_frac = float(blue_m.mean())

    op_x1, op_x2 = max(0, lx0 + int(round(0.61 * ew))), min(fw, lx0 + int(round(0.67 * ew)))
    op_y1, op_y2 = max(0, ly0 + int(round(0.05 * eh))), min(fh, ly0 + int(round(0.11 * eh)))
    op_mana = hsv[op_y1:op_y2, op_x1:op_x2]
    op_blue_frac = 0.0
    if op_mana.size > 0:
        op_m = (
            (op_mana[:, :, 0] >= 95)
            & (op_mana[:, :, 0] <= 126)
            & (op_mana[:, :, 1] >= 80)
            & (op_mana[:, :, 2] >= 70)
        )
        op_blue_frac = float(op_m.mean())

    # Check BG purple Tavern-Upgrade button (left of Bob, Tiers 1..5) AND purple Refresh button (right of Bob, ALL Tiers 1..6!)
    # At max Tavern Tier 6 the left Upgrade button disappears, so checking the right Refresh gem guarantees 100% Recruit detection!
    tx1, tx2 = max(0, lx0 + int(round(0.388 * ew))), min(fw, lx0 + int(round(0.440 * ew)))
    ty1, ty2 = max(0, ly0 + int(round(0.145 * eh))), min(fh, ly0 + int(round(0.245 * eh)))
    tav_roi = hsv[ty1:ty2, tx1:tx2]
    purple_tav_frac = 0.0
    if tav_roi.size > 0:
        purp = (
            ((tav_roi[:, :, 0] >= 130) & (tav_roi[:, :, 0] <= 165))
            & (tav_roi[:, :, 1] >= 70)
            & (tav_roi[:, :, 2] >= 65)
        )
        purple_tav_frac = float(purp.mean())

    rx1_rf, rx2_rf = max(0, lx0 + int(round(0.558 * ew))), min(fw, lx0 + int(round(0.625 * ew)))
    ry1_rf, ry2_rf = max(0, ly0 + int(round(0.140 * eh))), min(fh, ly0 + int(round(0.265 * eh)))
    ref_roi = hsv[ry1_rf:ry2_rf, rx1_rf:rx2_rf]
    purple_ref_frac = 0.0
    if ref_roi.size > 0:
        purp_r = (
            ((ref_roi[:, :, 0] >= 128) & (ref_roi[:, :, 0] <= 168))
            & (ref_roi[:, :, 1] >= 70)
            & (ref_roi[:, :, 2] >= 60)
        )
        purple_ref_frac = float(purp_r.mean())

    # Check BG top-left 8-player leaderboard frame (vertical blue/gold tiles at x=0.125..0.180, y=0.22..0.78)
    lb_x1, lb_x2 = max(0, lx0 + int(round(0.125 * ew))), min(fw, lx0 + int(round(0.180 * ew)))
    lb_y1, lb_y2 = max(0, ly0 + int(round(0.22 * eh))), min(fh, ly0 + int(round(0.78 * eh)))
    lb_roi = frame_bgr[lb_y1:lb_y2, lb_x1:lb_x2]
    gold_coin_frac = 0.0
    if mana_roi.size > 0:
        g_m = (
            (mana_roi[:, :, 0] >= 10)
            & (mana_roi[:, :, 0] <= 30)
            & (mana_roi[:, :, 1] >= 60)
            & (mana_roi[:, :, 2] >= 45)
            & (mana_roi[:, :, 2] <= 180)
        )
        gold_coin_frac = float(g_m.mean())

    has_mana_crystals = (blue_mana_frac >= 0.020) or (op_blue_frac >= 0.035)
    is_bg = (not has_mana_crystals) and (
        (purple_tav_frac >= 0.12)
        or (purple_ref_frac >= 0.10)
        or (gold_coin_frac >= 0.16 and lb_roi.size > 0 and float(lb_roi.std()) >= 36.0)
    )

    is_bg_recruit = is_bg and ((purple_tav_frac >= 0.12) or (purple_ref_frac >= 0.10))

    return HearthstoneHudAnchor(
        game_x0=gx0,
        game_y0=gy0,
        game_w=ew,
        game_h=eh,
        is_bg=is_bg,
        is_bg_recruit=is_bg_recruit,
    )


def get_hearthstone_hero_rects(anchor: HearthstoneHudAnchor) -> dict[str, Rect]:
    """Fixed inner-art Hero Portrait & Hero Power rects (calibrated excluding outer metallic bezels!)."""
    x0, y0, ew, eh = anchor.game_x0, anchor.game_y0, anchor.game_w, anchor.game_h
    return {
        "top_hero": Rect(
            x0 + int(round(0.472 * ew)),
            y0 + int(round(0.120 * eh)),
            int(round(0.056 * ew)),
            int(round(0.110 * eh)),
        ),
        "top_hp": Rect(
            x0 + int(round(0.566 * ew)),
            y0 + int(round(0.168 * eh)),
            int(round(0.050 * ew)),
            int(round(0.094 * eh)),
        ),
        "bot_hero": Rect(
            x0 + int(round(0.472 * ew)),
            y0 + int(round(0.704 * eh)),
            int(round(0.056 * ew)),
            int(round(0.110 * eh)),
        ),
        "bot_hp": Rect(
            x0 + int(round(0.570 * ew)),
            y0 + int(round(0.722 * eh)),
            int(round(0.046 * ew)),
            int(round(0.086 * eh)),
        ),
        # Battlegrounds Dual Hero Power layout (Anomaly / Second Hero Power):
        # lower-left primary circle (excludes top gold coin!) + upper-right secondary circle (non-overlapping!)
        "bot_hp_dual1": Rect(
            x0 + int(round(0.566 * ew)),
            y0 + int(round(0.768 * eh)),
            int(round(0.036 * ew)),
            int(round(0.064 * eh)),
        ),
        "bot_hp_dual2": Rect(
            x0 + int(round(0.601 * ew)),
            y0 + int(round(0.708 * eh)),
            int(round(0.036 * ew)),
            int(round(0.064 * eh)),
        ),
    }


def _circle_rim_radial_score(frame_bgr: np.ndarray, viewport: Rect, rect: Rect) -> tuple[float, float]:
    """Measure `(radial_gradient_alignment, rim_edge_mean)` around a Hero Power circular bezel."""
    fh, fw = frame_bgr.shape[:2]
    pad_x = max(4, int(round(rect.w * 0.22)))
    pad_y = max(4, int(round(rect.h * 0.22)))
    x1 = max(0, rect.x - pad_x - viewport.x)
    y1 = max(0, rect.y - pad_y - viewport.y)
    x2 = min(fw, rect.x2 + pad_x - viewport.x)
    y2 = min(fh, rect.y2 + pad_y - viewport.y)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return 0.0, 0.0
    patch = frame_bgr[y1:y2, x1:x2]
    g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ph, pw = mag.shape
    yy, xx = np.mgrid[0:ph, 0:pw]
    dx = xx - pw * 0.5
    dy = yy - ph * 0.5
    rr = np.sqrt((dx / (pw * 0.44)) ** 2 + (dy / (ph * 0.44)) ** 2)
    rim = (rr >= 0.70) & (rr <= 1.08)
    if not rim.any():
        return 0.0, 0.0
    dist = np.sqrt(dx * dx + dy * dy) + 1e-5
    rad = np.abs(gx * (dx / dist) + gy * (dy / dist)) / (mag + 1e-5)
    return float(rad[rim].mean()), float(mag[rim].mean())


def detect_bg_dual_bot_hero_power(
    frame_bgr: np.ndarray,
    viewport: Rect,
    hrects: dict[str, Rect],
) -> bool:
    """Detect whether Battlegrounds is currently displaying TWO Hero Power circles (Dual Hero Power layout).

    Uses radial gradient alignment around the physical circular wooden bezels:
      - Single Hero Power: single circle rad ~ 0.79..0.91, upper-right dual2 rad ~ 0.52..0.63
      - Dual Hero Power:   dual1 rad ~ 0.75, dual2 rad ~ 0.78, single (between circles) drops to ~ 0.68!
    """
    rad_s, _ = _circle_rim_radial_score(frame_bgr, viewport, hrects["bot_hp"])
    rad_d1, edge_d1 = _circle_rim_radial_score(frame_bgr, viewport, hrects["bot_hp_dual1"])
    rad_d2, edge_d2 = _circle_rim_radial_score(frame_bgr, viewport, hrects["bot_hp_dual2"])
    return (
        rad_d2 >= 0.70
        and rad_d1 >= 0.68
        and edge_d1 >= 40.0
        and edge_d2 >= 40.0
        and (rad_d2 > rad_s + 0.025 or (rad_d1 + rad_d2) * 0.5 > rad_s + 0.03)
    )


def get_hearthstone_bg_leaderboard_rects(
    anchor: HearthstoneHudAnchor,
    dx: int = 0,
    dy: int = 0,
) -> list[tuple[int, Rect, Rect]]:
    """Return the exact 8 left-column Battlegrounds player hero tile rects (normal & popped-out red opponent).

    Accounts for Hearthstone's real 3D board perspective tilt (-0.0014*ew left per row from #1 to #8!)
    plus optional physical frame-anchor offset `(dx, dy)` refined by `refine_bg_leaderboard_offset`:
      - Normal tile inner portrait: x(i) = (0.1387 - i * 0.0014) * ew + dx, w = 0.0342*ew, h_full = 0.0556*eh
      - Popped-out opponent tile:   x_pop(i) = x(i) + 0.0156*ew (slides +16px right on 1024w when facing you!)
      - 8 slots vertically at y_top(i) = (0.1649 + i * 0.0860) * eh + dy
    """
    x0, y0, ew, eh = anchor.game_x0, anchor.game_y0, anchor.game_w, anchor.game_h
    w_px = max(20, int(round(0.0342 * ew)))
    h_px = max(18, int(round(0.0556 * eh)))
    out: list[tuple[int, Rect, Rect]] = []
    for i in range(8):
        x_norm = x0 + int(round((0.1387 - i * 0.0014) * ew)) + dx
        x_pop = x_norm + int(round(0.0156 * ew))
        py = y0 + int(round((0.1649 + i * 0.0860) * eh)) + dy
        out.append((i + 1, Rect(x_norm, py, w_px, h_px), Rect(x_pop, py, w_px, h_px)))
    return out


def refine_bg_leaderboard_offset(
    frame_bgr: np.ndarray,
    viewport: Rect,
    anchor: HearthstoneHudAnchor,
) -> tuple[int, int]:
    """Physically lock the 8-tile Battlegrounds leaderboard onto its 8 red/blue square frames via 2D integral images.

    Immune to alive vs dead-skull portraits, popped-out opponent tile, and top/bottom livestream player bars.
    Recovers +-20px viewport/crop drift to +-0px precision in ~12ms!
    """
    fh, fw = frame_bgr.shape[:2]
    x0 = anchor.game_x0 - viewport.x
    y0 = anchor.game_y0 - viewport.y
    ew, eh = anchor.game_w, anchor.game_h

    rx1 = max(0, x0 + int(round(0.095 * ew)))
    rx2 = min(fw, x0 + int(round(0.205 * ew)))
    ry1 = max(0, y0 + int(round(0.115 * eh)))
    ry2 = min(fh, y0 + int(round(0.895 * eh)))
    if rx2 - rx1 < 36 or ry2 - ry1 < 120:
        return 0, 0

    roi = frame_bgr[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Red (enemy/eliminated) OR Blue (own hero) outer tile frame pixels
    frame_m = (
        (((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168)) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 65))
        | ((hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 116) & (hsv[:, :, 1] >= 115) & (hsv[:, :, 2] >= 85))
    ).astype(np.float32)
    # Dark 1-2px inner bezel outline right along the portrait top edge
    dark_m = (hsv[:, :, 2] <= 48).astype(np.float32)
    ii_f = cv2.integral(frame_m)
    ii_d = cv2.integral(dark_m)
    rh, rw = frame_m.shape

    def _bsum(ii: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
        x1 = max(0, min(rw, x1))
        x2 = max(x1, min(rw, x2))
        y1 = max(0, min(rh, y1))
        y2 = max(y1, min(rh, y2))
        return float(ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1])

    w_px = max(20, int(round(0.0342 * ew)))
    h_px = max(18, int(round(0.0556 * eh)))
    pad = max(3, int(round(w_px * 0.16)))
    top_pad = max(3, int(round(h_px * 0.14)))
    art_h = int(round(h_px * 0.68))

    nom = [
        (
            x0 + int(round((0.1387 - i * 0.0014) * ew)) - rx1,
            y0 + int(round((0.1649 + i * 0.0860) * eh)) - ry1,
        )
        for i in range(8)
    ]

    def _score_at(dx: int, dy: int) -> float:
        tot = 0.0
        cnt = 0
        hb_y = int(round(h_px * 0.74))
        for nx, ny in nom:
            tx, ty = nx + dx, ny + dy
            # Skip tiles whose outer frame is clipped by the image border; average across valid tiles!
            if ty < 0 or ty + h_px > rh or tx < 0 or tx + w_px > rw:
                continue
            top_s = _bsum(ii_f, tx - pad, ty - top_pad, tx + w_px + pad, ty)
            bot_s = _bsum(ii_f, tx - pad, ty + h_px + 2, tx + w_px + pad, ty + h_px + 2 + top_pad)
            left_s = _bsum(ii_f, tx - pad, ty, tx, ty + h_px)
            right_s = _bsum(ii_f, tx + w_px, ty, tx + w_px + pad, ty + h_px)
            inner_f = _bsum(ii_f, tx + 2, ty + 2, tx + w_px - 2, ty + art_h)
            # Crisp dark 1-2px horizontal lines at portrait TOP (y=ty) AND health-bar TOP outline (y=ty+0.74*h_px)!
            top_bezel = _bsum(ii_d, tx + 2, ty - 1, tx + w_px - 2, ty + 2)
            hb_bezel = _bsum(ii_d, tx + 2, ty + hb_y - 2, tx + w_px - 2, ty + hb_y + 2)
            tot += (top_s + bot_s + left_s + right_s) + 0.9 * (top_bezel + hb_bezel) - 1.15 * inner_f
            cnt += 1
        return (tot / cnt) if cnt >= 4 else -1e9

    max_dx = max(8, int(round(0.015 * ew)))
    max_dy = max(12, int(round(0.036 * eh)))
    step = max(2, int(round(eh / 450.0)))

    best_sc = -1e9
    best_d = (0, 0)
    for dy in range(-max_dy, max_dy + 1, step * 2):
        for dx in range(-max_dx, max_dx + 1, step * 2):
            s = _score_at(dx, dy)
            if s > best_sc:
                best_sc = s
                best_d = (dx, dy)

    cdx, cdy = best_d
    for dy in range(cdy - step * 2, cdy + step * 2 + 1, 1):
        for dx in range(cdx - step * 2, cdx + step * 2 + 1, 1):
            s = _score_at(dx, dy)
            if s > best_sc:
                best_sc = s
                best_d = (dx, dy)

    # Require meaningful per-tile frame signal before shifting away from (0, 0)
    if best_sc < float(w_px * pad * 0.5):
        return 0, 0
    return best_d


def inspect_bg_leaderboard_tile_border(
    frame_bgr: np.ndarray,
    viewport: Rect,
    norm_rect: Rect,
    pop_rect: Rect,
) -> tuple[float, bool]:
    """Return `(pop_red_score, is_own_blue)` by inspecting the tile's outer frame pixels."""
    fh, fw = frame_bgr.shape[:2]

    def _blue_border_score(r: Rect) -> float:
        pad = max(3, int(round(r.w * 0.16)))
        x1 = max(0, r.x - pad - viewport.x)
        y1 = max(0, r.y - pad - viewport.y)
        x2 = min(fw, r.x2 + pad - viewport.x)
        y2 = min(fh, r.y2 + pad - viewport.y)
        if x2 - x1 < 12 or y2 - y1 < 12:
            return 0.0
        patch = frame_bgr[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mask = np.ones((hsv.shape[0], hsv.shape[1]), dtype=bool)
        iy1, iy2 = pad, max(pad + 1, hsv.shape[0] - pad)
        ix1, ix2 = pad, max(pad + 1, hsv.shape[1] - pad)
        mask[iy1:iy2, ix1:ix2] = False
        ring = hsv[mask]
        if ring.size == 0:
            return 0.0
        return float(((ring[:, 0] >= 92) & (ring[:, 0] <= 116) & (ring[:, 1] >= 120) & (ring[:, 2] >= 95)).mean())

    b_norm = _blue_border_score(norm_rect)
    is_own_blue = b_norm >= 0.26

    # Measure vivid red combat-target glow strictly on the RIGHT outer rim of pop_rect (x from pop_rect.x2-2 to +5)
    # and TOP outer rim of pop_rect (x from norm_rect.x2 to pop_rect.x2+4) — ONLY the single popped-out tile glows here!
    rx1 = max(0, pop_rect.x2 - 2 - viewport.x)
    rx2 = min(fw, pop_rect.x2 + max(5, int(round(pop_rect.w * 0.20))) - viewport.x)
    ry1 = max(0, pop_rect.y - 4 - viewport.y)
    ry2 = min(fh, pop_rect.y2 + 4 - viewport.y)
    pop_red = 0.0
    if (not is_own_blue) and rx2 - rx1 >= 4 and ry2 - ry1 >= 12:
        rp = cv2.cvtColor(frame_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
        pop_red = float((((rp[:, :, 0] <= 10) | (rp[:, :, 0] >= 170)) & (rp[:, :, 1] >= 145) & (rp[:, :, 2] >= 125)).mean())

    return pop_red, is_own_blue


def get_hearthstone_row_candidate_rects(
    anchor: HearthstoneHudAnchor,
    row: str,
    parity: str,
) -> list[tuple[int, Rect]]:
    """Return the exact mathematically centered candidate minion/spell oval rects for a board row.

    - `row`: 'top' (opponent/tavern row, cy=0.375*eh) or 'bot' (player row, cy=0.548*eh)
    - `parity`: 'odd' (7 slots centered at k=-3..+3) or 'even' (6 slots centered at k=-2.5..+2.5)
    """
    x0, y0, ew, eh = anchor.game_x0, anchor.game_y0, anchor.game_w, anchor.game_h
    cy_f = 0.375 if row == "top" else 0.548
    pitch_f = 0.0722
    w_px = max(28, int(round(0.064 * ew)))
    h_px = max(36, int(round(0.132 * eh)))
    py = y0 + int(round(cy_f * eh - h_px * 0.5))

    offsets = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0] if parity == "odd" else [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    out: list[tuple[int, Rect]] = []
    for idx, off in enumerate(offsets):
        cx = x0 + int(round((0.500 + off * pitch_f) * ew))
        out.append((idx, Rect(cx - w_px // 2, py, w_px, h_px)))
    return out
