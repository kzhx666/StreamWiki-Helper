"""Pixel-calibrated Dota 2 (7.36+) 16:9 HUD geometry with automatic HP-bar sub-pixel anchoring.

Automatically detects the invariant green HP bar + blue Mana bar at the bottom of the Dota 2 HUD
to achieve +-1px alignment across 4-skill, 5-skill (e.g. Shard/Scepter), and 6-skill heroes,
even on 16:10 streams, Douyu/Huya/Bilibili player chrome, or slightly loose manual box selections.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.core.models import Rect


@dataclass(frozen=True)
class BottomHudAnchor:
    """Screen-space landmark detected directly from Dota 2's bottom green HP bar."""

    x_left: int         # Screen-space left edge of HP bar (378u for 4-sk, 371u for 5-sk, 364u for 6-sk)
    x_right: int        # Screen-space right edge of HP bar (601u for 4-sk, 608u for 5-sk, 615u for 6-sk)
    y_hp_top: int       # Screen-space top edge of HP bar (542u from game top)
    u: float            # Scale factor = eff_h / 576.0
    inferred_slots: int # 4, 5, or 6 inferred directly from exact HP bar width
    game_x0: int        # Screen-space left edge of 16:9 game plane
    game_y0: int        # Screen-space top edge of 16:9 game plane (calibrated via y_hp_top - 542u!)
    game_w: int         # Effective 16:9 width
    game_h: int         # Effective 16:9 height
    shield_dy: int = 0  # Upward pixel shift (~6.5u) when a Barrier/Shield bar sits directly above HP bar!
    tb_y_top: Optional[int] = None  # Directly anchored TopBar top edge (independent of bottom HP bar!)


def _effective_16_9(viewport: Rect) -> tuple[int, int, int, int]:
    """Return (x_offset, y_offset, eff_w, eff_h) fitting the exact 16:9 game plane inside viewport.

    - Wider than 16:9 (e.g. 21:9 ultrawide): fit height, center horizontally.
    - Taller than 16:9 (e.g. 16:10 2560x1600 fullscreen or loose box with top/bottom player bars):
      fit width, center vertically.
    """
    vw, vh = viewport.w, viewport.h
    target = 16.0 / 9.0
    cur = vw / max(1.0, float(vh))
    if cur > target + 0.015:
        eff_h = vh
        eff_w = int(round(vh * target))
        x_offset = viewport.x + (vw - eff_w) // 2
        y_offset = viewport.y
    elif cur < target - 0.015:
        eff_w = vw
        eff_h = int(round(vw / target))
        x_offset = viewport.x
        y_offset = viewport.y + (vh - eff_h) // 2
    else:
        eff_w, eff_h = vw, vh
        x_offset, y_offset = viewport.x, viewport.y
    return x_offset, y_offset, eff_w, eff_h


def detect_bottom_hud_anchor(
    frame_bgr: np.ndarray,
    viewport: Rect,
) -> Optional[BottomHudAnchor]:
    """Detect Dota 2's bottom green HP bar + blue Mana bar in < 1.5ms for +-1px HUD auto-calibration.

    Returns None when no valid Dota 2 bottom HUD is present (e.g. menu, hero select, synthetic tests).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    fh, fw = frame_bgr.shape[:2]
    if fh < 200 or fw < 360:
        return None

    x0, y0, ew, eh = _effective_16_9(viewport)
    u = eh / 576.0
    if u < 0.35:
        return None

    # Search bottom 22% of frame (covers exact 16:9 AND 16:10/loose boxes with player bars)
    y_start = max(0, int(fh * 0.78))
    h_bar = max(6, int(round(13.0 * u)))
    gap_mp = max(2, int(round(3.0 * u)))
    if fh - y_start < 2 * h_bar + gap_mp + 8:
        return None

    roi = frame_bgr[y_start:fh, :]
    b = roi[:, :, 0].astype(np.int16)
    gr = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    # Covers allied green HP bar, Colorblind Mode cyan HP bar, AND enemy/spectator red HP bar!
    hp_green = ((gr > 16) & ((gr - r) > 6) & ((gr - b) > 6)).astype(np.float32)
    hp_colorblind = ((b > 24) & (gr > 24) & ((b - r) > 14) & ((gr - r) > 14) & (np.abs(b - gr) <= 55)).astype(np.float32)
    hp_red = ((r > 18) & ((r - gr) > 6) & ((r - b) > 6)).astype(np.float32)
    mp_any = ((b > 18) & ((b - r) > 7) & ((b - gr) >= -3)).astype(np.float32)
    # Strict MP mask for horizontal right-edge measurement so dark blue-slate HUD bevel & backpack
    # panel immediately right of the MP bar NEVER bloat x_right into the inventory grid!
    mp_strict = ((b > 28) & ((b - r) > 16) & ((b - gr) >= 1)).astype(np.float32)

    # Horizontal search window centered on expected HUD center (0.478 * ew)
    cx_local = (x0 - viewport.x) + int(round(0.478 * ew))
    xlo = max(0, cx_local - int(round(145.0 * u)))
    xhi = min(fw, cx_local + int(round(145.0 * u)))
    if xhi - xlo < int(150 * u):
        return None

    mp_row = mp_any[:, xlo:xhi].mean(axis=1)
    above_h = max(3, int(round(4.0 * u)))
    max_y_rel = len(mp_row) - h_bar - gap_mp - max(4, int(round(8.0 * u)))
    if max_y_rel <= above_h:
        return None

    hp_any = hp_green
    hp_row = hp_green[:, xlo:xhi].mean(axis=1)
    best_sc = 0.0
    best_y = -1
    best_x1 = 0
    best_x2 = 0
    best_y1 = 0

    xl2 = max(0, cx_local - int(round(205.0 * u)))
    xh2 = min(fw, cx_local + int(round(205.0 * u)))

    def _longest_bar_run(
        sub_band: np.ndarray,
        close_u: float = 5.0,
        col_thr: float = 0.25,
    ) -> tuple[int, int]:
        if sub_band.size == 0:
            return 0, 0
        col_ok = sub_band.mean(axis=0) > col_thr
        k = max(2, int(round(close_u * u)))
        closed = (
            cv2.morphologyEx(
                col_ok.astype(np.uint8).reshape(1, -1),
                cv2.MORPH_CLOSE,
                np.ones((1, k), np.uint8),
            )[0]
            > 0
        )
        best_r = (0, 0)
        cur_s: Optional[int] = None
        for i, v in enumerate(closed):
            if v and cur_s is None:
                cur_s = i
            elif not v and cur_s is not None:
                if (i - cur_s) > (best_r[1] - best_r[0]):
                    best_r = (cur_s, i)
                cur_s = None
        if cur_s is not None and (len(closed) - cur_s) > (best_r[1] - best_r[0]):
            best_r = (cur_s, len(closed))
        return best_r[0] + xl2, best_r[1] + xl2

    # Evaluate ALL 3 HP bar color regimes (allied green, enemy red, colorblind cyan) and validate width
    # BEFORE accepting — so a bright cyan skill icon can NEVER shadow a valid red/green HP bar!
    for cand_hp in (hp_green, hp_red, hp_colorblind):
        c_hp_row = cand_hp[:, xlo:xhi].mean(axis=1)
        c_ng_row = 1.0 - c_hp_row
        c_best_sc = 0.0
        c_best_y = -1
        for y in range(above_h, max_y_rel):
            s_hp = float(c_hp_row[y : y + h_bar].mean())
            s_mp = float(mp_row[y + h_bar + gap_mp : y + 2 * h_bar + gap_mp].mean())
            min_hp = 0.25 if s_mp >= 0.35 else 0.35
            if s_hp < min_hp or s_mp < 0.16:
                continue
            s_above = float(c_ng_row[y - above_h : y].mean())
            sc = s_hp * 1.0 + s_above * 0.6 + s_mp * 0.8
            if sc > c_best_sc:
                c_best_sc = sc
                c_best_y = y
        if c_best_y < 0 or c_best_sc < 1.05 or c_best_sc <= best_sc:
            continue

        bar_mean = float(c_hp_row[c_best_y : c_best_y + h_bar].mean())
        cy1 = c_best_y
        while cy1 > 0 and c_hp_row[cy1 - 1] >= bar_mean * 0.55:
            cy1 -= 1
        while cy1 < c_best_y + 3 and cy1 + 1 < len(c_hp_row) and c_hp_row[cy1] < bar_mean * 0.55:
            cy1 += 1
        cy2 = min(len(c_hp_row) - 1, cy1 + h_bar)

        band = cand_hp[cy1 : cy2 + 1, xl2:xh2]
        if band.size == 0:
            continue
        hx1, hx2 = _longest_bar_run(band)
        my1 = min(len(mp_any) - 1, cy2 + gap_mp)
        my2 = min(len(mp_any), my1 + h_bar)
        # Measure MP horizontal bounds with strict blue mask + tight closing kernel so blue-grey
        # HUD bevel / backpack background NEVER bridges across the seam and bloats x_right!
        mx1, mx2 = (
            _longest_bar_run(mp_strict[my1:my2, xl2:xh2], close_u=3.0, col_thr=0.30)
            if my2 > my1 + 2
            else (0, 0)
        )
        if mx2 - mx1 < int(160 * u) and my2 > my1 + 2:
            mx1, mx2 = _longest_bar_run(mp_any[my1:my2, xl2:xh2], close_u=3.0, col_thr=0.32)

        cx1, cx2 = hx1, hx2
        hw_px = hx2 - hx1
        mw_px = mx2 - mx1
        if mw_px >= int(160 * u):
            if abs(mx1 - cx1) <= int(10 * u):
                cx1 = max(cx1, mx1)
            if hw_px >= int(214 * u):
                # Full-width HP bar already detected: NEVER allow MP bar to bloat x_right into items!
                # Only permit a tiny <=2.5u nudge when strict MP cleanly confirms the right cap.
                if (
                    mx2 > cx2
                    and (mx2 - cx2) <= int(round(2.5 * u))
                    and mw_px <= hw_px + int(round(4.0 * u))
                ):
                    cx2 = mx2
            else:
                # Truncated/low-HP bar fallback: recover right edge from strict MP bar (capped to valid HUD width)
                if mx2 > cx2 and (mx2 - cx2) <= int(42 * u) and (mx2 - cx1) <= int(268 * u):
                    cx2 = mx2
                elif hw_px < int(204 * u) and int(204 * u) <= mw_px <= int(268 * u):
                    cx1 = mx1
                    cx2 = mx2

        cw_u = (cx2 - cx1) / u
        if not (204.0 <= cw_u <= 296.0):
            continue

        hp_any = cand_hp
        hp_row = c_hp_row
        best_sc = c_best_sc
        best_y = c_best_y
        best_y1 = cy1
        best_x1 = cx1
        best_x2 = cx2

    if best_y < 0 or best_sc < 1.05:
        # Dead-Hero Fallback Tier 1: HP is 0 (pitch-black/dark empty bar), but Blue Mana bar directly
        # underneath is STILL filled! Recovers exact +-1px x_left/x_right/y_hp_top & 4/5/6 skill count.
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mp_best_sc = 0.0
        mp_best_y = -1
        for y_mp in range(above_h + h_bar + gap_mp, len(mp_row) - h_bar - 1):
            s_mp = float(mp_row[y_mp : y_mp + h_bar].mean())
            if s_mp < 0.34:
                continue
            y_hp_cand = y_mp - h_bar - gap_mp
            # Directly above MP bar MUST be the dark empty dead HP bar container (p40 <= 40, not bright terrain!)
            hp_strip = roi_gray[y_hp_cand : y_hp_cand + h_bar, xlo:xhi]
            if hp_strip.size == 0 or float(np.percentile(hp_strip, 40)) > 40.0:
                continue
            sc_m = s_mp + (40.0 - float(np.percentile(hp_strip, 40))) * 0.015
            if sc_m > mp_best_sc:
                mp_best_sc = sc_m
                mp_best_y = y_mp

        if mp_best_y >= 0:
            my1_d = mp_best_y
            while my1_d > h_bar + gap_mp and mp_row[my1_d - 1] >= float(mp_row[mp_best_y : mp_best_y + h_bar].mean()) * 0.55:
                my1_d -= 1
            my2_d = min(len(mp_any), my1_d + h_bar)
            mx1_d, mx2_d = _longest_bar_run(mp_strict[my1_d:my2_d, xl2:xh2], close_u=3.0, col_thr=0.30)
            if not (194.0 <= (mx2_d - mx1_d) / u <= 268.0):
                mx1_d, mx2_d = _longest_bar_run(mp_any[my1_d:my2_d, xl2:xh2], close_u=3.0, col_thr=0.32)
            mw_u = (mx2_d - mx1_d) / u
            if 194.0 <= mw_u <= 268.0:
                best_y = max(0, my1_d - h_bar - gap_mp)
                best_y1 = best_y
                best_x1 = mx1_d
                best_x2 = mx2_d
                best_sc = 1.20

    if best_y < 0 or best_sc < 1.05:
        # Dead-Hero Fallback Tier 2: BOTH HP=0 and MP=0 (or zero-mana hero dead).
        # Verify BOTH (a) colored Dota 2 TopBar header is physically present at top of frame, AND
        # (b) dark empty HP/MP bar container sits at expected y0 + 542u with white '0 / XXXX' digits!
        tb_scan_h2 = min(fh, max(24, int(round(0.08 * fh))))
        tx1_l2 = max(0, (x0 - viewport.x) + int(round(0.290 * ew)))
        tx2_l2 = min(fw, (x0 - viewport.x) + int(round(0.440 * ew)))
        tx1_r2 = max(0, (x0 - viewport.x) + int(round(0.560 * ew)))
        tx2_r2 = min(fw, (x0 - viewport.x) + int(round(0.710 * ew)))
        has_topbar_hdr = False
        if tb_scan_h2 >= 12 and tx2_l2 - tx1_l2 >= 24 and tx2_r2 - tx1_r2 >= 24:
            tc2 = np.concatenate([frame_bgr[:tb_scan_h2, tx1_l2:tx2_l2], frame_bgr[:tb_scan_h2, tx1_r2:tx2_r2]], axis=1)
            tmx = tc2.max(axis=2).astype(np.int16)
            tmn = tc2.min(axis=2).astype(np.int16)
            tchr = tmx - tmn
            col_f2 = ((tchr >= 26) & (tmx >= 42)).mean(axis=1)
            if float(col_f2.max()) >= 0.16:
                has_topbar_hdr = True
        if has_topbar_hdr:
            roi_gray2 = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            y_exp_rel = max(above_h, min(len(roi_gray2) - 2 * h_bar - gap_mp - 1, (y0 - viewport.y) + int(round(542.0 * u)) - y_start))
            # Search tightly around expected y0 + 542u so ability icons above (y <= 530u) can NEVER be mistaken for HP bar!
            s_lo = max(above_h, y_exp_rel - int(round(4.0 * u)))
            s_hi = min(len(roi_gray2) - 2 * h_bar - gap_mp - 1, y_exp_rel + int(round(8.0 * u)))
            w_span = max(1, xhi - xlo)
            cx_a = xlo + int(w_span * 0.30)
            cx_b = xlo + int(w_span * 0.70)
            best_d_y = -1
            best_d_p35 = 999.0
            for yy in range(s_lo, s_hi + 1):
                hp_s = roi_gray2[yy : yy + h_bar, xlo:xhi]
                mp_s = roi_gray2[yy + h_bar + gap_mp : yy + 2 * h_bar + gap_mp, xlo:xhi]
                if hp_s.size == 0 or mp_s.size == 0:
                    continue
                # Both dead HP & dead MP bars must be dark (p35 <= 28) AND contain centered white '0 / XXXX' digits (max >= 110)!
                p35_hp = float(np.percentile(hp_s, 35))
                p35_mp = float(np.percentile(mp_s, 35))
                hp_ctr_max = float(roi_gray2[yy : yy + h_bar, cx_a:cx_b].max())
                mp_ctr_max = float(roi_gray2[yy + h_bar + gap_mp : yy + 2 * h_bar + gap_mp, cx_a:cx_b].max())
                if p35_hp <= 28.0 and p35_mp <= 28.0 and (hp_ctr_max >= 110.0 or mp_ctr_max >= 110.0):
                    p35_v = 0.5 * (p35_hp + p35_mp)
                    if p35_v < best_d_p35:
                        best_d_p35 = p35_v
                        best_d_y = yy
            if best_d_y >= 0:
                best_y = best_d_y
                best_y1 = best_d_y
                half_w = int(round(112.0 * u))
                best_x1 = max(0, cx_local - half_w)
                best_x2 = min(fw, cx_local + half_w)
                best_sc = 1.10

    if best_y < 0 or best_sc < 1.05:
        return None

    y1 = best_y1
    x1_local = best_x1
    x2_local = best_x2
    w_u = (x2_local - x1_local) / u

    # Exact discrete Dota 2 7.36+ HP bar widths
    if w_u < 229.5:
        inferred = 4
    elif w_u < 250.0:
        inferred = 5
    else:
        inferred = 6

    y_hp_screen = viewport.y + y_start + y1
    x_left_screen = viewport.x + x1_local
    x_right_screen = viewport.x + x2_local

    # Calibrate 16:9 game_y0 directly from y_hp_top (y_hp_top = game_y0 + 542u)
    cal_y0 = y_hp_screen - int(round(542.0 * u))
    # Only trust calibrated game_y0 if within reasonable bounds of viewport
    if cal_y0 < viewport.y - int(round(12 * u)) or cal_y0 > viewport.y + fh - eh + int(round(12 * u)):
        cal_y0 = y0
    else:
        cal_y0 = max(viewport.y, cal_y0)

    # Calibrate 16:9 game_x0 from HP bar center (cx = game_x0 + 489.5u)
    cx_screen = 0.5 * (x_left_screen + x_right_screen)
    cal_x0 = int(round(cx_screen - 489.5 * u))
    if abs(cal_x0 - x0) > int(round(28 * u)):
        cal_x0 = x0

    # Detect active Barrier / Shield bar (Void Spirit E, Abaddon W, Pipe, Pavise, Crimson, Glimmer, Medusa...)
    # sitting directly above the green HP bar under Talent+Innate (where level pips NEVER exist!).
    # When active, Dota 2 shifts Talent Tree, Innate, Q/W/E/R, and Aghanim's UP by +6.5u (Inventory stays put!).
    shield_dy = 0
    sh_y1 = max(0, int(round((y_start + y1) - 5.5 * u)))
    sh_y2 = max(sh_y1 + 1, int(round((y_start + y1) - 1.8 * u)))
    sh_x1 = max(0, int(round(x1_local + 4.0 * u)))
    sh_x2 = min(fw, int(round(x1_local + 56.0 * u)))
    sh_x_all = min(fw, int(round(x2_local - 10.0 * u)))
    if sh_y2 > sh_y1 and sh_x2 - sh_x1 >= 12 and sh_x_all > sh_x2:
        sb = frame_bgr[sh_y1:sh_y2, sh_x1:sh_x2]
        sb_b, sb_g, sb_r = sb[:, :, 0].astype(np.float32), sb[:, :, 1].astype(np.float32), sb[:, :, 2].astype(np.float32)
        sb_lum = 0.299 * sb_r + 0.587 * sb_g + 0.114 * sb_b
        sh_talent = float((((sb_r > 115) & ((sb_r - sb_g) > 30)) | ((sb_b > 115) & ((sb_b - sb_r) > 25)) | (sb_lum > 115)).mean(axis=1).max())
        # Guard against bright Ice / Gold / Red custom Dota 2 HUD skins: real barrier bars are smooth solid strips
        # (low horizontal std <= 32) with a darker seam directly above them!
        sh_row_std = float(sb_lum.std(axis=1).min())
        above_y1 = max(0, sh_y1 - max(2, int(round(3.0 * u))))
        above_lum = float(frame_bgr[above_y1:sh_y1, sh_x1:sh_x2].mean()) if sh_y1 > above_y1 else 0.0
        cur_lum = float(sb_lum.mean())
        if sh_talent >= 0.68 and sh_row_std <= 32.0 and (cur_lum - above_lum) >= 14.0:
            sa = frame_bgr[sh_y1:sh_y2, sh_x1:sh_x_all]
            sa_b, sa_g, sa_r = sa[:, :, 0].astype(np.float32), sa[:, :, 1].astype(np.float32), sa[:, :, 2].astype(np.float32)
            sa_lum = 0.299 * sa_r + 0.587 * sa_g + 0.114 * sa_b
            sh_full = float((((sa_r > 115) & ((sa_r - sa_g) > 30)) | ((sa_b > 115) & ((sa_b - sa_r) > 25)) | (sa_lum > 115)).mean(axis=1).max())
            if sh_full >= 0.14:
                shield_dy = int(round(6.5 * u))

    # Directly anchor TopBar's exact top edge from the colored team-stripe bar at the top of the frame
    # (completely independent of y_hp_top - 542u so TopBar NEVER jumps when letterbox or HUD height varies,
    # and explicitly immune to scrolling white danmaku inside black top letterbox bars!).
    tb_y_top: Optional[int] = None
    tb_scan_h = min(fh, max(24, int(round(0.08 * fh))))
    tx1_l = max(0, (cal_x0 - viewport.x) + int(round(0.290 * ew)))
    tx2_l = min(fw, (cal_x0 - viewport.x) + int(round(0.440 * ew)))
    tx1_r = max(0, (cal_x0 - viewport.x) + int(round(0.560 * ew)))
    tx2_r = min(fw, (cal_x0 - viewport.x) + int(round(0.710 * ew)))
    if tb_scan_h >= 12 and tx2_l - tx1_l >= 24 and tx2_r - tx1_r >= 24:
        t_left = frame_bgr[:tb_scan_h, tx1_l:tx2_l]
        t_right = frame_bgr[:tb_scan_h, tx1_r:tx2_r]
        t_cat = np.concatenate([t_left, t_right], axis=1)
        tb_b = t_cat[:, :, 0].astype(np.int16)
        tb_g = t_cat[:, :, 1].astype(np.int16)
        tb_r = t_cat[:, :, 2].astype(np.int16)
        tb_max = np.maximum(np.maximum(tb_b, tb_g), tb_r)
        tb_min = np.minimum(np.minimum(tb_b, tb_g), tb_r)
        tb_chr = tb_max - tb_min
        # Ignore neutral bright white danmaku text so letterbox danmaku can NEVER pull tb_y_top upward!
        not_dm = ~((tb_min >= 165) & (tb_chr <= 42))
        clean_lum = np.where(not_dm, tb_max, 0)
        colored_px = (tb_chr >= 26) & (tb_max >= 42)
        for yy in range(0, tb_scan_h - 6):
            p65 = float(np.percentile(clean_lum[yy], 65))
            col_f = float(colored_px[yy : yy + 5].mean())
            sust_mean = float(clean_lum[yy + 2 : yy + 7].mean())
            if p65 >= 32.0 and col_f >= 0.16 and sust_mean >= 28.0:
                tb_y_top = viewport.y + yy
                break
        if tb_y_top is None:
            # Fallback for grayscale / dead full-team topbar without bright color stripes
            row_p75 = np.percentile(clean_lum, 75, axis=1)
            row_mean = clean_lum.mean(axis=1)
            for yy in range(0, tb_scan_h - 4):
                if row_p75[yy] >= 36.0 and row_mean[yy + 2] >= 24.0:
                    tb_y_top = viewport.y + yy
                    break

    return BottomHudAnchor(
        x_left=x_left_screen,
        x_right=x_right_screen,
        y_hp_top=y_hp_screen,
        u=u,
        inferred_slots=inferred,
        game_x0=cal_x0,
        game_y0=cal_y0,
        game_w=ew,
        game_h=eh,
        shield_dy=shield_dy,
        tb_y_top=tb_y_top,
    )


def get_topbar_portrait_rects(
    viewport: Rect,
    hud_anchor: Optional[BottomHudAnchor] = None,
) -> list[tuple[str, Rect]]:
    """Exact calibrated screen-space rects for Dota 2 Top Bar 10 hero portraits."""
    if hud_anchor is not None:
        x0, y0, ew, eh = hud_anchor.game_x0, hud_anchor.game_y0, hud_anchor.game_w, hud_anchor.game_h
    else:
        x0, y0, ew, eh = _effective_16_9(viewport)

    if hud_anchor is not None and hud_anchor.tb_y_top is not None:
        y_top = hud_anchor.tb_y_top + int(round(0.002 * eh))
    else:
        y_top = y0 + int(round(0.004 * eh))
    h_card = max(12, int(round(0.034 * eh)))
    w_card = max(18, int(round(0.0320 * ew)))

    # Pixel-calibrated mirror-symmetric Dota 2 7.36+ 16:9 TopBar (sum = 1.0000 around 0.5000!)
    rad_xs = [0.2845, 0.3170, 0.3495, 0.3820, 0.4145]
    dire_xs = [0.5535, 0.5860, 0.6185, 0.6510, 0.6835]

    slots: list[tuple[str, Rect]] = []
    for i, frac in enumerate(rad_xs, start=1):
        slots.append((f"天辉{i}", Rect(x0 + int(round(frac * ew)), y_top, w_card, h_card)))
    for i, frac in enumerate(dire_xs, start=1):
        slots.append((f"夜魇{i}", Rect(x0 + int(round(frac * ew)), y_top, w_card, h_card)))
    return slots


def get_bottom_portrait_rect(
    viewport: Rect,
    hud_anchor: Optional[BottomHudAnchor] = None,
) -> Rect:
    """Bottom-left 3D/2D hero bust portrait region (automatically shifts left on 5/6-skill HUDs!).

    Note: A Barrier/Shield bar above the HP bar only lifts Talent/Innate/Skills/Aghs — the hero
    portrait and nameplate remain at fixed vertical height relative to y_hp_top!
    """
    if hud_anchor is not None:
        u = hud_anchor.u
        return Rect(
            hud_anchor.x_left - int(round(98.0 * u)),
            hud_anchor.y_hp_top - int(round(38.0 * u)),
            max(20, int(round(82.0 * u))),
            max(20, int(round(63.0 * u))),
        )
    x0, y0, ew, eh = _effective_16_9(viewport)
    return Rect(
        x0 + int(round(0.272 * ew)),
        y0 + int(round(0.875 * eh)),
        max(20, int(round(0.080 * ew))),
        max(20, int(round(0.110 * eh))),
    )


def get_hero_nameplate_rect(
    viewport: Rect,
    hud_anchor: Optional[BottomHudAnchor] = None,
) -> Rect:
    """Chinese/English hero name text printed directly above the bottom hero portrait."""
    if hud_anchor is not None:
        u = hud_anchor.u
        return Rect(
            hud_anchor.x_left - int(round(94.0 * u)),
            hud_anchor.y_hp_top - int(round(54.0 * u)),
            max(28, int(round(84.0 * u))),
            max(12, int(round(17.0 * u))),
        )
    x0, y0, ew, eh = _effective_16_9(viewport)
    return Rect(
        x0 + int(round(0.285 * ew)),
        y0 + int(round(0.848 * eh)),
        max(28, int(round(0.080 * ew))),
        max(12, int(round(0.029 * eh))),
    )


def build_ability_slot_rects(
    viewport: Rect,
    num_slots: int,
    x_shift_px: int = 0,
    y_shift_px: int = 0,
    hud_anchor: Optional[BottomHudAnchor] = None,
) -> list[tuple[str, Rect]]:
    """Pixel-calibrated screen-space rects for 4, 5, or 6-skill Dota 2 ability bars."""
    if hud_anchor is not None:
        u = hud_anchor.u
        sdy = hud_anchor.shield_dy
        if num_slots <= 4:
            labels = ["Q", "W", "E", "R"]
            # Measured directly on HD 1440p close-up (sc=0.969): exact square icon without level pips!
            x_start = hud_anchor.x_left + 61.0 * u
            step = 34.0 * u
            sz = max(14, int(round(27.0 * u)))
            y_top = hud_anchor.y_hp_top - int(round(36.0 * u)) - sdy + y_shift_px
        elif num_slots == 5:
            labels = ["Q", "W", "E", "D", "R"]
            x_start = hud_anchor.x_left + 61.5 * u
            step = 30.5 * u
            sz = max(14, int(round(25.5 * u)))
            y_top = hud_anchor.y_hp_top - int(round(35.5 * u)) - sdy + y_shift_px
        else:
            labels = ["Q", "W", "E", "D", "F", "R"]
            # Measured directly on real 7.36+ 6-skill HUDs (Invoker 279u & Monkey King 267u):
            # Q=61.0u, W=91.8u, E=122.6u, D=153.4u, F=184.2u, R=215.0u (sz=26.0u), leaving clean room for Aghs!
            x_start = hud_anchor.x_left + 61.0 * u
            step = 30.8 * u
            sz = max(14, int(round(26.0 * u)))
            y_top = hud_anchor.y_hp_top - int(round(36.5 * u)) - sdy + y_shift_px

        return [
            (lbl, Rect(int(round(x_start + idx * step)) + x_shift_px, y_top, sz, sz))
            for idx, lbl in enumerate(labels)
        ]

    # Fallback when no HP bar is visible (e.g. synthetic test frames)
    x0, y0, ew, eh = _effective_16_9(viewport)

    if num_slots <= 4:
        labels = ["Q", "W", "E", "R"]
        xs = [0.4290, 0.4622, 0.4954, 0.5286]
        w_frac = 0.0265
        h_frac = 0.0470
        y_frac = 0.8785
    elif num_slots == 5:
        labels = ["Q", "W", "E", "D", "R"]
        xs = [0.4225, 0.4523, 0.4820, 0.5118, 0.5416]
        w_frac = 0.0250
        h_frac = 0.0445
        y_frac = 0.8795
    else:
        labels = ["Q", "W", "E", "D", "F", "R"]
        xs = [0.4150, 0.4415, 0.4680, 0.4945, 0.5210, 0.5475]
        w_frac = 0.0230
        h_frac = 0.0410
        y_frac = 0.8805

    bw = max(14, int(round(w_frac * ew)))
    bh = max(14, int(round(h_frac * eh)))
    y_top = y0 + int(round(y_frac * eh)) + y_shift_px

    return [
        (lbl, Rect(x0 + int(round(fx * ew)) + x_shift_px, y_top, bw, bh))
        for lbl, fx in zip(labels, xs)
    ]


def get_innate_slot_rect(
    viewport: Rect,
    first_ability_rect: Rect | None = None,
    hud_anchor: Optional[BottomHudAnchor] = None,
) -> Rect:
    """Circular Innate ability icon positioned immediately left of Q (Dota 2 7.36+)."""
    if hud_anchor is not None:
        u = hud_anchor.u
        w = max(14, int(round(23.5 * u)))
        h = max(14, int(round(28.0 * u)))
        ix = hud_anchor.x_left + int(round(34.0 * u))
        iy = hud_anchor.y_hp_top - int(round(34.5 * u)) - hud_anchor.shield_dy
        return Rect(ix, iy, w, h)
    x0, y0, ew, eh = _effective_16_9(viewport)
    if first_ability_rect is not None:
        w = max(14, int(round(0.0235 * ew)))
        h = max(14, int(round(0.046 * eh)))
        ix = first_ability_rect.x - w - max(3, int(round(0.003 * ew)))
        iy = first_ability_rect.y + (first_ability_rect.h - h) // 2
        return Rect(ix, iy, w, h)
    return Rect(
        x0 + int(round(0.401 * ew)),
        y0 + int(round(0.883 * eh)),
        max(14, int(round(0.0235 * ew))),
        max(14, int(round(0.048 * eh))),
    )


def get_talent_slot_rect(
    viewport: Rect,
    hud_anchor: Optional[BottomHudAnchor] = None,
) -> Rect:
    """Talent Tree icon positioned immediately left of the Innate circle (Dota 2 7.36+)."""
    if hud_anchor is not None:
        u = hud_anchor.u
        return Rect(
            hud_anchor.x_left - int(round(1.0 * u)),
            hud_anchor.y_hp_top - int(round(38.0 * u)) - hud_anchor.shield_dy,
            max(18, int(round(33.0 * u))),
            max(22, int(round(38.0 * u))),
        )
    x0, y0, ew, eh = _effective_16_9(viewport)
    return Rect(
        x0 + int(round(0.3680 * ew)),
        y0 + int(round(0.8750 * eh)),
        max(18, int(round(0.0320 * ew))),
        max(24, int(round(0.0700 * eh))),
    )


def get_aghanims_slot_rect(
    viewport: Rect,
    hud_anchor: Optional[BottomHudAnchor] = None,
    last_ability_rect: Optional[Rect] = None,
) -> Rect:
    """Aghanim's Scepter & Shard status icon positioned cleanly between R and Inventory Slot 1."""
    if hud_anchor is not None:
        u = hud_anchor.u
        w = max(16, int(round(21.0 * u)))
        h = max(22, int(round(36.0 * u)))
        y = hud_anchor.y_hp_top - int(round(37.0 * u)) - hud_anchor.shield_dy
        if last_ability_rect is not None:
            x = last_ability_rect.x2 + int(round(3.5 * u))
            # Never cross into Item 1 (which starts at x_right + 8u)
            max_x = hud_anchor.x_right + int(round(4.0 * u)) - w
            x = min(x, max_x)
        else:
            x = hud_anchor.x_right - int(round(29.0 * u))
        return Rect(x, y, w, h)
    x0, y0, ew, eh = _effective_16_9(viewport)
    return Rect(
        x0 + int(round(0.5590 * ew)),
        y0 + int(round(0.8760 * eh)),
        max(16, int(round(0.0210 * ew))),
        max(24, int(round(0.0640 * eh))),
    )


def get_inventory_slot_rects(
    viewport: Rect,
    hud_anchor: Optional[BottomHudAnchor] = None,
) -> list[tuple[str, Rect]]:
    """Pixel-calibrated rects for 6 Main Items, 3 Backpack, Neutral Item, and TP Scroll.

    When hud_anchor is available, anchors directly to HP bar right edge (x_right + 8u),
    eliminating the 7-14px leftward drift on 5-skill and 6-skill heroes!
    """
    if hud_anchor is not None:
        u = hud_anchor.u
        sdy = hud_anchor.shield_dy
        x_base = hud_anchor.x_right + 9.0 * u
        col_step = 35.5 * u
        item_w = max(16, int(round(30.0 * u)))
        item_h = max(12, int(round(21.5 * u)))
        # Entire Inventory/Backpack/Neutral/TP panel shifts up by shield_dy when a Barrier/Shield bar is active!
        y_r1 = hud_anchor.y_hp_top - int(round(38.0 * u)) - sdy
        y_r2 = hud_anchor.y_hp_top - int(round(12.5 * u)) - sdy
        # Dota 2 backpack icons are slightly narrower (~27.5u) and vertically center-cropped (~15u tall)
        bp_x_base = hud_anchor.x_right + 8.0 * u
        bp_w = max(15, int(round(27.5 * u)))
        y_bp = hud_anchor.y_hp_top + int(round(15.0 * u)) - sdy
        bp_h = max(10, int(round(14.5 * u)))

        slots: list[tuple[str, Rect]] = []
        for i in range(3):
            slots.append((f"物品{i + 1}", Rect(int(round(x_base + i * col_step)), y_r1, item_w, item_h)))
        for i in range(3):
            slots.append((f"物品{i + 4}", Rect(int(round(x_base + i * col_step)), y_r2, item_w, item_h)))
        for i in range(3):
            slots.append((f"背包{i + 1}", Rect(int(round(bp_x_base + i * col_step)), y_bp, bp_w, bp_h)))

        x_side = int(round(x_base + 107.0 * u))
        side_w = max(14, int(round(22.0 * u)))
        slots.append(("中立", Rect(x_side, hud_anchor.y_hp_top - int(round(20.5 * u)) - sdy, side_w, side_w)))
        slots.append(("回城", Rect(x_side, hud_anchor.y_hp_top + int(round(6.0 * u)) - sdy, side_w, side_w)))
        return slots

    # Fallback when no HP bar is visible
    x0, y0, ew, eh = _effective_16_9(viewport)

    cols = [0.5947, 0.6290, 0.6635]
    item_w = max(16, int(round(0.0312 * ew)))
    item_h = max(12, int(round(0.0399 * eh)))

    slots = []
    y_r1 = y0 + int(round(0.8750 * eh))
    y_r2 = y0 + int(round(0.9195 * eh))
    for i, fx in enumerate(cols, start=1):
        slots.append((f"物品{i}", Rect(x0 + int(round(fx * ew)), y_r1, item_w, item_h)))
    for i, fx in enumerate(cols, start=4):
        slots.append((f"物品{i}", Rect(x0 + int(round(fx * ew)), y_r2, item_w, item_h)))

    y_bp = y0 + int(round(0.9640 * eh))
    bp_h = max(10, int(round(0.0300 * eh)))
    for i, fx in enumerate(cols, start=1):
        slots.append((f"背包{i}", Rect(x0 + int(round(fx * ew)), y_bp, item_w, bp_h)))

    slots.append(
        (
            "中立",
            Rect(
                x0 + int(round(0.6975 * ew)),
                y0 + int(round(0.9075 * eh)),
                max(14, int(round(0.0225 * ew))),
                max(14, int(round(0.0400 * eh))),
            ),
        )
    )
    slots.append(
        (
            "回城",
            Rect(
                x0 + int(round(0.6975 * ew)),
                y0 + int(round(0.9555 * eh)),
                max(14, int(round(0.0225 * ew))),
                max(14, int(round(0.0400 * eh))),
            ),
        )
    )
    return slots
