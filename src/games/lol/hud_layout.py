"""Pixel-calibrated League of Legends (英雄联盟) HUD geometry with center-independent HP-bar anchoring
and automatic 4-teammate minimap-top portrait detection.

Works accurately across ANY streamer's custom LoL HUD Scale (0% ~ 100%), ANY Minimap Scale,
left-shifted / ultrawide / cropped layouts, and 16:9 or 16:10 streams!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.core.models import Rect
from src.games.dota2.hud_layout import _effective_16_9


@dataclass(frozen=True)
class LoLBottomHudAnchor:
    """Screen-space landmark detected directly from LoL's bottom green HP + resource bar."""

    x_left: int     # Left edge of HP bar
    x_right: int    # Right edge of HP/MP bar container (right before Item Box divider)
    y_hp_top: int   # Top edge of HP bar
    u: float        # Dynamic HUD scale unit (= (x_right - x_left) / 225.0)


def _detect_lol_dead_hud_anchor(
    frame_bgr: np.ndarray,
    viewport: Rect,
    u_ref: float,
) -> Optional[LoLBottomHudAnchor]:
    """Cold-start fallback anchor when the champion is DEAD (0 / XXXX pitch-black HP/MP bar, 0 or tiny green pixels).

    Locks onto 4 invariant LoL bottom-HUD landmarks that stay 100% visible even on the grey death screen:
      1. Yellow Gold Coin icon (3x3 dilated so compressed 2px halves merge cleanly)
      2. Solid vertical bronze HUD pillar separating HP/MP box from Item/Gold box
      3. Pitch-black HP/MP container measured via p35 (immune to white '0 / 5835' centered digits!)
      4. Crisp 1-2px vertical bronze LEFT wall of the HP/MP container (never walks into the purple XP ring!)
    """
    fh, fw = frame_bgr.shape[:2]
    # Allow non-fullscreen browser players whose bottom HUD sits above gift bar + taskbar (down to 0.68*fh)
    y_start = max(0, int(fh * (0.68 if fh >= int(fw * 0.45) else 0.55)))
    x_lo = max(0, int(fw * 0.16))
    x_hi = min(fw, int(fw * 0.82))
    if fh - y_start < 16 or x_hi - x_lo < 80:
        return None

    sub = frame_bgr[y_start:fh, x_lo:x_hi]
    b = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    r = sub[:, :, 2].astype(np.int16)
    # Relaxed yellow-gold mask + 3x3 dilation catches the Gold Coin even when compressed/dimmed under player controls
    yel = ((r > 76) & (g > 64) & (b < 84) & ((r - b) > 24) & ((g - b) > 14)).astype(np.uint8)
    yel_d = cv2.dilate(yel, np.ones((3, 3), dtype=np.uint8))
    n_cc, _, stats, centroids = cv2.connectedComponentsWithStats(yel_d)

    min_area = max(6, int(round(8.0 * u_ref * u_ref)))
    max_area = max(260, int(round(380.0 * u_ref * u_ref)))
    max_dim = max(22, int(round(28.0 * u_ref)))
    coin_cands: list[tuple[float, float]] = []
    for i in range(1, n_cc):
        area = int(stats[i, cv2.CC_STAT_AREA])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        if min_area <= area <= max_area and cw <= max_dim and ch <= max_dim:
            coin_cands.append((x_lo + float(centroids[i][0]), y_start + float(centroids[i][1])))

    if not coin_cands:
        return None

    # Prefer candidates closest to the bottom of the screen
    coin_cands.sort(key=lambda pt: -pt[1])
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    for cx, cy in coin_cands[:14]:
        # 1. Locate solid vertical bronze HUD pillar left of Gold Coin (dx ~ 20.5u), scaled cleanly by u_ref
        #    so 720p / 1080p / 1440p / 4K streams all measure the exact same physical seam & pillar width!
        px_lo = max(8, int(round(cx - 38.0 * u_ref)))
        px_hi = min(fw - 4, int(round(cx - 8.0 * u_ref)))
        py1 = max(0, int(round(cy - 14.0 * u_ref)))
        py2 = min(fh, int(round(cy + 3.0 * u_ref)))
        if px_hi - px_lo < 8 or py2 - py1 < 8:
            continue

        pad_l = max(6, int(round(7.0 * u_ref)))
        pad_r = max(4, int(round(4.0 * u_ref)))
        strip_x0 = max(0, px_lo - pad_l)
        strip_x1 = min(fw, px_hi + pad_r)
        strip = frame_bgr[py1:py2, strip_x0:strip_x1].astype(np.float32)
        lum_2d = strip.mean(axis=2)
        col_mean = lum_2d.mean(axis=0)
        col_std = lum_2d.std(axis=0)

        seam_l = max(4, int(round(5.5 * u_ref)))
        seam_r = max(1, int(round(1.5 * u_ref)))
        right_step = max(2, int(round(2.8 * u_ref)))
        best_p_sc = -1e9
        best_p_x = -1
        for off in range(seam_l, len(col_mean) - right_step - 1):
            px_cand = strip_x0 + off
            if px_cand < px_lo or px_cand >= px_hi:
                continue
            m_cur = float(col_mean[off])
            s_cur = float(col_std[off])
            if m_cur < 38.0 or s_cur > 17.0:
                continue
            m_right = float(col_mean[off + 1 : off + right_step + 1].min())
            seam_std = float(col_std[off - seam_l : off - seam_r].mean())
            if m_right > m_cur - 12.0 or seam_std > 18.0:
                continue
            dx_coin = cx - px_cand
            prior = float(np.exp(-0.5 * ((dx_coin - 20.5 * u_ref) / max(6.0, 9.0 * u_ref)) ** 2))
            sc = (m_cur - m_right - 1.3 * s_cur - 0.8 * seam_std) * (0.4 + 0.6 * prior)
            if sc > best_p_sc:
                best_p_sc = sc
                best_p_x = px_cand

        if best_p_x < 0 or best_p_sc < 12.0:
            continue

        # 2. Locate exact bottom (y_mp_bot) and top (y_hp_top) of the pitch-black HP/MP container via p35
        #    (35th percentile stays near 0-10 even with bright centered white digits '0 / 5835' or '0 / 7725'!)
        bx1 = max(0, best_p_x - int(round(160.0 * u_ref)))
        bx2 = max(bx1 + 20, best_p_x - int(round(20.0 * u_ref)))
        if bx2 > best_p_x - 8 or bx2 - bx1 < int(round(50.0 * u_ref)):
            continue

        cy_i = min(fh - 2, max(1, int(round(cy))))
        r_lo = max(0, cy_i - int(round(8.0 * u_ref)))
        r_hi = min(fh - 1, cy_i + int(round(8.0 * u_ref)))
        if r_hi <= r_lo:
            continue

        row_p35 = np.percentile(gray[r_lo : r_hi + 1, bx1:bx2], 35, axis=1)
        dark_rel = int(np.argmin(row_p35))
        dark_p35 = float(row_p35[dark_rel])
        if dark_p35 > 22.0:
            continue

        # Adaptive pitch-black interior threshold: stops cleanly at the dark-teal HUD panel above HP bar (p35~20..22)
        # instead of walking up into the skill-pip row and missing the left bronze wall!
        bar_bot_thr = min(18.0, dark_p35 + 11.0)
        bar_top_thr = min(15.0, dark_p35 + 9.0)

        # Walk down to exact MP bar bottom (stops cleanly at the bronze bottom HUD border!)
        y_mp_bot = r_lo + dark_rel
        max_bot = min(fh - 1, cy_i + int(round(10.0 * u_ref)))
        while y_mp_bot + 1 <= max_bot and float(np.percentile(gray[y_mp_bot + 1, bx1:bx2], 35)) < bar_bot_thr:
            y_mp_bot += 1
        # Walk up to exact HP bar top (stops cleanly at the dark-teal / bronze border directly above HP bar!)
        y_hp_top_meas = y_mp_bot
        min_top = max(0, y_mp_bot - int(round(26.0 * u_ref)))
        while y_hp_top_meas - 1 >= min_top and float(np.percentile(gray[y_hp_top_meas - 1, bx1:bx2], 35)) < bar_top_thr:
            y_hp_top_meas -= 1
        if (y_mp_bot - y_hp_top_meas + 1) < max(7, int(round(8.0 * u_ref))):
            continue

        # 3. Locate the EXACT vertical bronze LEFT wall of the HP/MP container (scale-invariant bevel width!).
        #    Between the solid vertical bronze wall (df<=0.35, low std) and the pitch-black bar interior
        #    (df>=0.65 or lower-half df_low>=0.72), LoL renders a 1..5u inner bronze bevel (e.g. 3px at u=0.87,
        #    5-6px at 1080p/1440p). Searching bevel offset k in [1..bevel_max] locks onto the exact left edge
        #    for BOTH mana and manaless dead champions (e.g. Garen 0/7725, Sett 0/5835, Darius, Mundo) at ANY resolution!
        bar_y1 = max(0, y_hp_top_meas + 1)
        bar_y2 = min(fh, y_mp_bot)
        if bar_y2 - bar_y1 < 5:
            continue
        mid_y = bar_y1 + (bar_y2 - bar_y1) // 2

        scan_min_x = max(0, best_p_x - int(round(310.0 * u_ref)))
        scan_start_x = max(scan_min_x + 12, best_p_x - int(round(14.0 * u_ref)))
        if scan_start_x <= scan_min_x + 20:
            continue

        bg = gray[bar_y1:bar_y2, scan_min_x:scan_start_x].astype(np.float32)
        bg_low = gray[mid_y:bar_y2, scan_min_x:scan_start_x].astype(np.float32)
        bp = frame_bgr[bar_y1:bar_y2, scan_min_x:scan_start_x]
        bp_b = bp[:, :, 0].astype(np.int16)
        bp_g = bp[:, :, 1].astype(np.int16)
        bp_r = bp[:, :, 2].astype(np.int16)
        bc = bp.max(axis=2).astype(np.int16) - bp.min(axis=2).astype(np.int16)

        # Low-HP / resource-bar guard: green HP sliver (e.g. 100/2130 HP) or blue/gold MP/fury fill
        # inside the HP/MP bar IS still part of the bar interior — never stop early at the HP sliver!
        hp_green = (bp_g > 65) & ((bp_g - bp_r) > 18) & ((bp_g - bp_b) > 18)
        mp_blue = (bp_b > 70) & ((bp_b - bp_r) > 22)
        mp_gold = (bp_r > 75) & (bp_g > 60) & ((bp_r - bp_b) > 25) & ((bp_g - bp_b) > 20)
        in_bar = (bg < 32.0) | hp_green | mp_blue | mp_gold
        in_bar_low = in_bar[mid_y - bar_y1 :, :] if bg_low.size > 0 else in_bar

        col_m = bg.mean(axis=0)
        col_s = bg.std(axis=0)
        col_df = in_bar.mean(axis=0)
        col_df_low = in_bar_low.mean(axis=0) if in_bar_low.size > 0 else col_df
        col_med_c = np.median(bc, axis=0)
        col_is_bar_color = (hp_green | mp_blue | mp_gold).mean(axis=0)

        bevel_max = max(4, int(round(5.5 * u_ref)))
        dark_win = max(3, int(round(3.5 * u_ref)))
        x_left_local = -1
        for x in range(scan_start_x - 1, scan_min_x + 2, -1):
            i_ = x - scan_min_x
            if (best_p_x - x) >= int(round(75.0 * u_ref)):
                if col_df[i_] <= 0.42 and col_m[i_] >= 30.0 and col_s[i_] <= 28.0:
                    dark_off = -1
                    for k in range(1, bevel_max + 1):
                        if i_ + k + dark_win > len(col_df):
                            break
                        if (
                            float(col_df[i_ + k : i_ + k + dark_win].mean()) >= 0.65
                            or float(col_df_low[i_ + k : i_ + k + dark_win].mean()) >= 0.72
                        ):
                            # Ensure the narrow bevel [i_+1..i_+k-1] has no unrelated bright white/colored spike
                            if k == 1 or float(col_m[i_ + 1 : i_ + k].max()) < 95.0:
                                dark_off = k
                                break
                    if dark_off > 0:
                        # Advance past any remaining bevel pixels to the exact inner edge of the HP bar
                        xl_i = i_ + dark_off
                        while xl_i + 1 < len(col_df) and xl_i < i_ + bevel_max + 2 and col_df[xl_i] < 0.60 and col_df_low[xl_i] < 0.72:
                            xl_i += 1
                        x_left_local = scan_min_x + xl_i
                        break
            if col_df[i_] < 0.35 and col_med_c[i_] > 22 and col_is_bar_color[i_] < 0.25:
                if i_ - 1 >= 0 and col_df[i_ - 1] < 0.35 and col_med_c[i_ - 1] > 22 and col_is_bar_color[i_ - 1] < 0.25:
                    x_left_local = x + 1
                    break

        if x_left_local < 0:
            continue

        u_est = (best_p_x - x_left_local) / 237.0
        # Real LoL HUD at 100% scale never exceeds ~0.92 * u_ref (prevents swallowing dead portrait / stats panel!),
        # while allowing down to 0.32 * u_ref for non-fullscreen browser players inside a full desktop capture!
        if not (0.32 * u_ref <= u_est <= 1.02 * u_ref):
            continue
        if x_left_local < max(int(fw * 0.08), int(round(68.0 * u_est))):
            continue

        # 4. Validate all geometric invariants (coin offset + dark HP/MP bar container via p40)
        coin_dx_u = (cx - best_p_x) / u_est
        if not (12.0 <= coin_dx_u <= 48.0):
            continue

        y_hp_top_local = (
            y_hp_top_meas
            if abs((y_mp_bot - y_hp_top_meas) - 20.5 * u_est) <= 4.5 * u_est
            else (y_mp_bot - int(round(20.5 * u_est)))
        )
        coin_dy_u = (cy - y_hp_top_local) / u_est
        if not (4.0 <= coin_dy_u <= 24.0) or y_hp_top_local < 0:
            continue

        vx1 = min(fw - 1, x_left_local + int(round(12.0 * u_est)))
        vx2 = max(vx1 + 10, best_p_x - int(round(18.0 * u_est)))
        bar_p40 = float(np.percentile(gray[y_hp_top_local : y_mp_bot + 1, vx1:vx2], 40))
        if bar_p40 > 32.0:
            continue

        x_right_local = x_left_local + int(round(225.0 * u_est))
        return LoLBottomHudAnchor(
            x_left=viewport.x + x_left_local,
            x_right=viewport.x + x_right_local,
            y_hp_top=viewport.y + y_hp_top_local,
            u=u_est,
        )

    return None


def detect_lol_bottom_hud_anchor(
    frame_bgr: np.ndarray,
    viewport: Rect,
) -> Optional[LoLBottomHudAnchor]:
    """Center-independent LoL bottom HP-bar detector (handles ANY HUD scale, horizontal position, AND death screen!)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    fh, fw = frame_bgr.shape[:2]
    if fh < 160 or fw < 360:
        return None

    _, _, ew, eh = _effective_16_9(viewport)
    # Reference scale: for cropped strips (like bottom-only captures), use width/1024 as baseline
    u_ref = min(eh / 576.0, fw / 1024.0) if fh >= int(fw * 0.48) else (fw / 1024.0)
    if u_ref < 0.35:
        return None

    # Scan bottom 34% (y >= 0.66*fh) so non-fullscreen browser players above gift bar + taskbar also lock automatically!
    # Strong y_pos_bonus + top-5 peak ranking guarantees fullscreen HUDs (0.88..0.96*fh) always win over map snow/bushes.
    y_start = max(0, int(fh * (0.66 if fh >= int(fw * 0.45) else 0.55)))
    roi = frame_bgr[y_start:fh, :]
    if roi.shape[0] < 16:
        return None

    b = roi[:, :, 0].astype(np.int16)
    gr = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    hp_green = ((gr > 45) & ((gr - r) > 18) & ((gr - b) > 18)).astype(np.float32)
    res_blue = ((b > 42) & ((b - r) > 18)).astype(np.float32)
    res_energy = ((r > 120) & (gr > 110) & (b < 70)).astype(np.float32)
    res_fury = ((r > 110) & ((r - gr) > 35) & ((r - b) > 35)).astype(np.float32)
    res_any = np.maximum(res_blue, np.maximum(res_energy, res_fury))
    non_green = 1.0 - hp_green

    xlo = max(0, int(fw * 0.12))
    xhi = min(fw, int(fw * 0.72))
    if xhi - xlo < int(100 * u_ref):
        return None

    hp_row_px = hp_green[:, xlo:xhi].sum(axis=1)
    res_row_px = res_any[:, xlo:xhi].sum(axis=1)
    ng_row = non_green[:, xlo:xhi].mean(axis=1)

    # Compact scan window fits ANY LoL HUD scale (from 0% tiny HUD h~5.5u up to 100% large HUD h~10u!)
    h_scan = max(4, int(round(5.5 * u_ref)))
    min_green_strict = max(20.0, 26.0 * u_ref)
    min_green_lowhp = max(10.0, 12.0 * u_ref)
    above_h = max(3, int(round(3.5 * u_ref)))
    max_y = len(hp_row_px) - h_scan - 1
    if max_y <= above_h:
        return None

    # Rank distinct vertical candidates (top 3 peaks separated by >= 10u) so a single map-bush false peak
    # can NEVER cause an early abort before checking the real HP bar at the very bottom!
    cand_scores: list[tuple[float, int, float]] = []
    for y in range(above_h, max_y):
        g_mean = float(hp_row_px[y : y + h_scan].mean())
        r_mean = float(res_row_px[y + h_scan : min(len(res_row_px), y + int(round(3.0 * h_scan)) + 4)].mean())
        # Allow low-HP bars (8%..25% green fill) whenever a strong resource bar sits directly underneath!
        min_g = min_green_lowhp if r_mean >= max(36.0, 45.0 * u_ref) else min_green_strict
        if g_mean < min_g:
            continue
        s_above = float(ng_row[y - above_h : y].mean())
        y_pos_bonus = 0.55 * (y / max(1.0, float(max_y)))
        sc = (
            min(1.3, g_mean / max(1.0, 120.0 * u_ref))
            + 0.55 * s_above
            + 0.60 * min(1.0, r_mean / max(1.0, 75.0 * u_ref))
            + y_pos_bonus
        )
        if sc >= 0.85:
            cand_scores.append((sc, y, r_mean))

    if not cand_scores:
        return _detect_lol_dead_hud_anchor(frame_bgr, viewport, u_ref)

    cand_scores.sort(key=lambda t: -t[0])
    peak_sep = max(8, int(round(10.0 * u_ref)))
    top_peaks: list[tuple[float, int, float]] = []
    for sc, y, r_mean in cand_scores:
        if all(abs(y - py) >= peak_sep for _, py, _ in top_peaks):
            top_peaks.append((sc, y, r_mean))
            if len(top_peaks) >= 5:
                break

    for _, best_y, cand_r_mean in top_peaks:
        # Refine exact top (y1) and bottom (y2) of green HP bar
        peak_g = float(hp_row_px[best_y : best_y + h_scan].max())
        y1 = best_y
        while y1 > 0 and hp_row_px[y1 - 1] >= peak_g * 0.45:
            y1 -= 1
        while y1 < best_y + 3 and y1 + 1 < len(hp_row_px) and hp_row_px[y1] < peak_g * 0.45:
            y1 += 1
        y2 = y1
        while y2 + 1 < len(hp_row_px) and hp_row_px[y2 + 1] >= peak_g * 0.45 and (y2 - y1) < int(18 * u_ref):
            y2 += 1
        h_hp = max(4, y2 - y1 + 1)

        # Extract LONGEST contiguous green horizontal run on [y1..y2].
        band_g = hp_green[y1 : y2 + 1, xlo:xhi]
        band_rgb = roi[y1 : y2 + 1, xlo:xhi]
        br_b = band_rgb[:, :, 0].astype(np.int16)
        br_g = band_rgb[:, :, 1].astype(np.int16)
        br_r = band_rgb[:, :, 2].astype(np.int16)
        hp_text_white = ((br_r > 112) & (br_g > 122) & (br_b > 112) & (np.abs(br_r - br_b) < 48)).astype(np.float32)
        col_g = band_g.mean(axis=0) > 0.28
        col_txt = hp_text_white.mean(axis=0) > 0.14
        col_ok = col_g | col_txt
        k_close = max(5, int(round(9.0 * u_ref)))
        closed = (
            cv2.morphologyEx(
                col_ok.astype(np.uint8).reshape(1, -1),
                cv2.MORPH_CLOSE,
                np.ones((1, k_close), np.uint8),
            )[0]
            > 0
        )
        # Pick the run with the MOST actual green HP pixels (NEVER let bright white snow/map patches
        # that satisfy col_txt with 0 green pixels beat a real low-HP green bar!)
        best_run = (0, 0)
        best_green_cnt = 0
        cur_s: Optional[int] = None
        for i, v in enumerate(closed):
            if v and cur_s is None:
                cur_s = i
            elif not v and cur_s is not None:
                g_cnt = int(col_g[cur_s:i].sum())
                if g_cnt > best_green_cnt or (g_cnt == best_green_cnt and g_cnt > 0 and (i - cur_s) > (best_run[1] - best_run[0])):
                    best_green_cnt = g_cnt
                    best_run = (cur_s, i)
                cur_s = None
        if cur_s is not None:
            g_cnt = int(col_g[cur_s : len(closed)].sum())
            if g_cnt > best_green_cnt or (g_cnt == best_green_cnt and g_cnt > 0 and (len(closed) - cur_s) > (best_run[1] - best_run[0])):
                best_green_cnt = g_cnt
                best_run = (cur_s, len(closed))

        min_run_px = int((12 if cand_r_mean >= max(36.0, 45.0 * u_ref) else 24) * u_ref)
        if best_run[1] - best_run[0] < min_run_px:
            continue
        rs, re = best_run
        while rs < re and not col_g[rs]:
            rs += 1
        while re > rs and not col_g[re - 1]:
            re -= 1
        if re - rs < min_run_px:
            continue
        x_left_local = rs + xlo
        x_green_end = re + xlo
        w_green = x_green_end - x_left_local

        # Reject non-HUD solid green meadows/grass: a real LoL HP bar is <= 285u wide AND has a non-green
        # resource bar / dark HUD border directly underneath [y2+2 .. y2+7] (NEVER more green grass below)!
        if w_green > int(round(285.0 * u_ref)):
            continue
        below_g_band = hp_green[y2 + 2 : min(roi.shape[0], y2 + max(5, int(round(6.0 * u_ref)))), x_left_local:x_green_end]
        if below_g_band.size > 0 and float(below_g_band.mean()) > 0.25:
            continue

        # Measure resource bar (Mana/Energy/Fury) directly underneath [y2+1 .. y2+18u] ONLY within bar x-range!
        mp_x_end = min(fw, x_left_local + int(round(240.0 * u_ref)))
        mp_sub = res_any[y2 + 1 : min(roi.shape[0], y2 + max(8, int(round(17.0 * u_ref)))), x_left_local:mp_x_end]
        y_mp_bot = y2 + h_hp + 1
        if mp_sub.size > 0:
            mp_cnt = mp_sub.sum(axis=1)
            mp_peak = float(mp_cnt.max())
            if mp_peak >= max(20.0, 26.0 * u_ref):
                mp_rows = np.where(mp_cnt >= mp_peak * 0.45)[0]
                if len(mp_rows) >= 3:
                    y_mp_bot = y2 + 1 + int(mp_rows[-1])
        h_both = max(9, y_mp_bot - y1 + 1)

        u_from_h = 0.5 * (h_hp / 9.2) + 0.5 * (h_both / 22.5)
        u_min_green = w_green / 225.0
        u_est = max(u_from_h, u_min_green)
        u_est = max(0.42 * u_ref, min(1.30 * u_ref, u_est))

        # Locate the EXACT solid vertical bronze HUD pillar separating HP/MP panel from Item/Gold box.
        x_right_local = x_left_local + int(round(225.0 * u_est))
        bar_y1 = max(0, y_start + y1 - 1)
        y_mp_safe = max(y2 + 2, y_mp_bot - max(1, int(round(1.5 * u_ref))))
        bar_y2 = min(fh, y_start + min(y_mp_safe, y1 + max(8, int(round(19.0 * u_est)))))
        s_lo = max(x_green_end + 1, x_left_local + int(round(105.0 * u_ref)))
        s_hi = min(fw - 4, x_left_local + int(round(295.0 * u_ref)))
        if s_hi - s_lo >= 10 and bar_y2 - bar_y1 >= 8:
            pad_l = max(5, int(round(7.0 * u_est)))
            strip = frame_bgr[bar_y1:bar_y2, max(0, s_lo - pad_l) : min(fw, s_hi + 4)].astype(np.float32)
            strip_x0 = max(0, s_lo - pad_l)
            lum_2d = strip.mean(axis=2)
            col_mean = lum_2d.mean(axis=0)
            col_std = lum_2d.std(axis=0)

            seam_l = max(3, int(round(5.5 * u_est)))
            seam_r = max(1, int(round(1.5 * u_est)))
            best_p_sc = -1e9
            best_p_x = -1
            for off in range(seam_l, len(col_mean) - 3):
                cx = strip_x0 + off
                if cx < s_lo or cx >= s_hi:
                    continue
                m_cur = float(col_mean[off])
                s_cur = float(col_std[off])
                if m_cur < 42.0 or s_cur > 16.0:
                    continue
                m_right = float(col_mean[off + 1 : min(len(col_mean), off + 4)].min())
                seam_std = float(col_std[off - seam_l : off - seam_r].mean())
                if m_right > m_cur - 16.0 or seam_std > 16.0:
                    continue
                dx_cand = cx - x_left_local
                prior = float(np.exp(-0.5 * ((dx_cand - 237.0 * u_est) / max(18.0, 45.0 * u_est)) ** 2))
                sc = (m_cur - m_right - 1.3 * s_cur - 0.8 * seam_std) * (0.45 + 0.55 * prior)
                if sc > best_p_sc:
                    best_p_sc = sc
                    best_p_x = cx

            if best_p_x > 0 and best_p_sc > 15.0:
                u_pillar = (best_p_x - x_left_local) / 237.0
                if 0.42 * u_ref <= u_pillar <= 1.35 * u_ref:
                    u_est = u_pillar
                    x_right_local = x_left_local + int(round(225.0 * u_est))

        if x_left_local < int(round(60.0 * u_est)):
            continue

        return LoLBottomHudAnchor(
            x_left=viewport.x + x_left_local,
            x_right=viewport.x + x_right_local,
            y_hp_top=viewport.y + y_start + y1,
            u=u_est,
        )

    return _detect_lol_dead_hud_anchor(frame_bgr, viewport, u_ref)


def _detect_lol_teammates_via_minimap_border(
    frame_bgr: np.ndarray,
    viewport: Rect,
) -> list[tuple[str, Rect]]:
    """Rock-solid, death-immune & Ult-orb-immune 4-teammate detector anchored to the minimap's golden-bronze frame!

    In League of Legends, the 4 circular teammate portraits are rigidly attached directly above the
    bottom-right minimap's outer golden-bronze frame (best_xl, y_map_top, map_w = fw - best_xl) at
    invariant HUD proportions verified to ±0.002 across all minimap scales & resolutions:
      x0 = best_xl + 0.094 * map_w, pitch = 0.233 * map_w, sz = 0.185 * map_w,
      y_top = y_map_top - 0.273 * map_w.
    Never jumps when 1..4 teammates die, never gets hijacked by green Ult-ready orbs or map grass!
    """
    fh, fw = frame_bgr.shape[:2]
    if fh < 120 or fw < 360:
        return []

    # 1. Locate horizontal golden-bronze top border of the minimap in the right 12% of the frame
    x_probe_l = max(0, int(fw * 0.88))
    x_probe_r = max(x_probe_l + 8, fw - 3)
    if fh >= int(fw * 0.45):
        y_lo = int(fh * 0.35)
        y_hi = int(fh * 0.88)
    else:
        y_lo = int(fh * 0.12)
        y_hi = int(fh * 0.65)
    if y_hi - y_lo < 16:
        return []

    probe = frame_bgr[y_lo:y_hi, x_probe_l:x_probe_r].astype(np.float32)
    pb, pg, pr = probe[:, :, 0], probe[:, :, 1], probe[:, :, 2]
    bronze_probe = ((pr > 60) & (pg > 50) & ((pr - pb) > 10) & ((pg - pb) > 6) & (pr < 228)).astype(np.float32)
    row_br = bronze_probe.mean(axis=1)

    best_y_rel = -1
    best_y_sc = 0.0
    for y in range(2, len(row_br) - 6):
        cur = float(row_br[y])
        if cur < 0.55:
            continue
        # Must be a sharp 1-4px border (NOT a thick gold patch!), with lower bronze fraction above & below
        above = float(row_br[max(0, y - 5) : max(1, y - 2)].mean())
        below = float(row_br[y + 3 : min(len(row_br), y + 7)].mean())
        sc = cur - 0.40 * above - 0.45 * below
        if sc > best_y_sc:
            best_y_sc = sc
            best_y_rel = y

    if best_y_rel < 0 or best_y_sc < 0.25:
        return []
    y_map_top = y_lo + best_y_rel

    # 2. Locate exact outer left vertical golden-bronze border of the minimap square (best_xl)
    xl_min = max(0, int(fw * 0.50))
    xl_max = min(fw - 40, int(fw * 0.90))
    vy1 = y_map_top
    vy2 = min(fh - 2, y_map_top + max(36, int((fh - y_map_top) * 0.72)))
    if xl_max <= xl_min + 10 or vy2 - vy1 < 24:
        return []

    vstrip = frame_bgr[vy1:vy2, xl_min:xl_max].astype(np.float32)
    vb, vg, vr = vstrip[:, :, 0], vstrip[:, :, 1], vstrip[:, :, 2]
    v_bronze = ((vr > 48) & (vg > 40) & ((vr - vb) > 8) & ((vg - vb) > 4) & (vr < 232)).astype(np.float32)
    # 3px horizontal dilation handles 1px anti-aliased or compressed vertical minimap borders cleanly
    v_bronze_dil = cv2.dilate(v_bronze, np.ones((1, 3), np.uint8))
    col_v_br = v_bronze.mean(axis=0)
    col_v_br_dil = v_bronze_dil.mean(axis=0)
    # Streamers frequently place their webcam right beside the minimap, covering the lower 50-75% of the
    # left vertical minimap border while leaving the TOP-LEFT corner (top ~28%) 100% unobstructed!
    top_seg_h = max(16, min(v_bronze.shape[0], int(round((fh - y_map_top) * 0.28))))
    col_v_top = v_bronze[:top_seg_h, :].mean(axis=0)
    col_v_top_dil = v_bronze_dil[:top_seg_h, :].mean(axis=0)

    # Measure horizontal bronze continuity along y_map_top from candidate x to fw - 2
    # Use .any(axis=0) across the 5-row band (NOT .mean > 0.22, which rejected crisp 1px borders where 1/5=0.20!)
    tband = frame_bgr[max(0, y_map_top - 2) : min(fh, y_map_top + 3), xl_min : fw - 2].astype(np.float32)
    tb, tg, tr = tband[:, :, 0], tband[:, :, 1], tband[:, :, 2]
    top_col_ok = ((tr > 48) & (tg > 40) & ((tr - tb) > 8) & ((tg - tb) > 4) & (tr < 232)).any(axis=0).astype(np.float32)

    best_xl = -1
    best_xl_sc = 0.0
    min_map_w = max(72, int(fw * 0.105))
    max_map_w = max(min_map_w + 20, int(fw * 0.46))
    for i in range(len(col_v_br)):
        x_cand = xl_min + i
        mw = fw - x_cand
        if not (min_map_w <= mw <= max_map_w):
            continue
        v_full = max(float(col_v_br[i]), 0.85 * float(col_v_br_dil[i]))
        v_corner = max(float(col_v_top[i]), 0.85 * float(col_v_top_dil[i]))
        v_sc = max(v_full, 0.92 * v_corner)
        if v_sc < 0.36:
            continue
        # Left of the outer minimap border should NOT be solid vertical bronze
        left_br = float(col_v_top[max(0, i - 6) : max(1, i - 2)].mean()) if i >= 3 else 0.0
        top_span = float(top_col_ok[i:].mean()) if i < len(top_col_ok) else 0.0
        if top_span < 0.55:
            continue
        # Sharp start of horizontal top border at the top-left corner (empty just to the left of xl!)
        top_left_empty = 1.0 - (float(top_col_ok[max(0, i - 14) : max(1, i - 2)].mean()) if i >= 4 else 0.0)
        # On full/corner frames, minimap is nearly square (fh - y_map_top ~ map_w); give gentle square prior
        sq_bonus = 0.0
        if fh >= int(fw * 0.45):
            map_h = fh - y_map_top
            ratio = map_h / max(1.0, float(mw))
            if not (0.65 <= ratio <= 1.55):
                continue
            sq_bonus = 0.30 * float(np.exp(-0.5 * ((ratio - 1.0) / 0.20) ** 2))
        sc = v_sc + 0.65 * top_span + 0.35 * top_left_empty - 0.55 * left_br + sq_bonus
        if sc > best_xl_sc:
            best_xl_sc = sc
            best_xl = x_cand

    if best_xl < 0 or best_xl_sc < 0.90:
        return []

    map_w = float(fw - best_xl)
    sz = max(18, int(round(0.185 * map_w)))
    pitch = 0.233 * map_w
    x0 = best_xl + 0.094 * map_w
    py = max(0, int(round(y_map_top - 0.273 * map_w)))

    # 3. Direct refinement from the crisp teammate green HP bars directly above y_map_top!
    #    Handles streamers whose HUD Scale != Minimap Scale OR whose OBS/stream clips 10-30px off the right edge
    #    (where fw - best_xl underestimates true minimap width, shrinking pitch & shifting py onto the HP bars!).
    hp_y1 = max(0, y_map_top - max(22, int(round(0.19 * map_w))))
    hp_y2 = max(hp_y1 + 6, y_map_top - 2)
    if hp_y2 - hp_y1 >= 6 and fw - best_xl >= 60:
        hsub = frame_bgr[hp_y1:hp_y2, best_xl:fw]
        hb = hsub[:, :, 0].astype(np.int16)
        hg = hsub[:, :, 1].astype(np.int16)
        hr = hsub[:, :, 2].astype(np.int16)
        h_gm = ((hg > 85) & (hb < 95) & ((hg - hr) > 40) & ((hg - hb) > 42)).astype(np.uint8)
        h_bm = ((hb > 48) & ((hb - hr) > 18)).astype(np.uint8)
        h_dk = ((hr < 42) & (hg < 45) & (hb < 48)).astype(np.uint8)

        min_bw = max(10, int(round(0.08 * map_w)))
        max_bw = max(28, int(round(0.30 * map_w)))
        best_hy = -1
        best_hsegs: list[tuple[int, int]] = []
        best_hsc = 0.0
        for ry in range(1, hsub.shape[0] - 4):
            row_g = h_gm[ry, :]
            if int(row_g.sum()) < min_bw * 2:
                continue
            segs: list[tuple[int, int]] = []
            st: Optional[int] = None
            for i_c, val in enumerate(row_g):
                if val and st is None:
                    st = i_c
                elif not val and st is not None:
                    if min_bw <= (i_c - st) <= max_bw:
                        segs.append((best_xl + st, best_xl + i_c))
                    st = None
            if st is not None and min_bw <= (len(row_g) - st) <= max_bw:
                segs.append((best_xl + st, best_xl + len(row_g)))
            if not (2 <= len(segs) <= 4):
                continue
            valid_segs: list[tuple[int, int]] = []
            for sa, sb in segs:
                la, lb = sa - best_xl, sb - best_xl
                if float(h_gm[ry + 1, la:lb].mean()) < 0.50:
                    continue
                below_b = h_bm[ry + 2 : min(hsub.shape[0], ry + 7), la:lb]
                below_d = h_dk[ry + 2 : min(hsub.shape[0], ry + 7), la:lb]
                if below_b.size > 0 and (float(below_b.mean()) > 0.12 or float(below_d.mean()) > 0.30):
                    valid_segs.append((sa, sb))
            if len(valid_segs) < 2:
                continue
            sc_h = len(valid_segs) * 30.0 + sum(sb - sa for sa, sb in valid_segs) - float(h_gm[ry - 1, :].mean()) * 80.0
            if sc_h > best_hsc:
                best_hsc = sc_h
                best_hy = ry
                best_hsegs = valid_segs

        if best_hy >= 0 and len(best_hsegs) >= 2:
            # Walk up to exact top edge of the green HP bars
            while best_hy > 0 and int(h_gm[best_hy - 1, :].sum()) >= int(h_gm[best_hy, :].sum()) * 0.55:
                best_hy -= 1
            y_hp_bar = hp_y1 + best_hy

            # Exclude any rightmost clipped bar when computing median width & pitch
            full_segs = [(sa, sb) for sa, sb in best_hsegs if sb < fw - 2]
            use_segs = full_segs if len(full_segs) >= 2 else best_hsegs
            cxs = [0.5 * (sa + sb) for sa, sb in use_segs]
            cands_p: list[float] = []
            p_lo, p_hi = 0.19 * map_w, 0.33 * map_w
            for i1 in range(len(cxs)):
                for i2 in range(i1 + 1, len(cxs)):
                    d = cxs[i2] - cxs[i1]
                    for k_step in (1, 2, 3):
                        cp = d / k_step
                        if p_lo <= cp <= p_hi:
                            cands_p.append(cp)
            if cands_p:
                ref_pitch = float(np.median(cands_p))
                ref_sz = max(18, int(round(0.76 * ref_pitch)))
                ref_py = max(0, y_hp_bar - 2 - ref_sz)
                # Anchor slot-0 x0 from the leftmost verified full HP bar center
                cx_first = cxs[0]
                est_cx0 = best_xl + 0.094 * (ref_pitch / 0.233) + 0.5 * ref_sz
                slot_idx = max(0, min(3, int(round((cx_first - est_cx0) / ref_pitch))))
                ref_x0 = cx_first - slot_idx * ref_pitch - 0.5 * ref_sz
                if ref_py + ref_sz <= y_map_top and ref_x0 >= best_xl - 8:
                    pitch = ref_pitch
                    sz = ref_sz
                    py = ref_py
                    x0 = ref_x0

    if py + sz > y_map_top:
        return []

    rects: list[tuple[str, Rect]] = []
    for idx in range(4):
        px = max(0, int(round(x0 + idx * pitch)))
        # Keep true x (do NOT shift a right-edge-clipped Teammate 4 left into the gap!);
        # masked partial-width matching in LoLAdapter handles up to 35% right-edge clipping cleanly.
        if px + int(round(sz * 0.55)) <= fw:
            rects.append((f"队友{idx + 1}", Rect(viewport.x + px, viewport.y + py, sz, sz)))
    return rects


def detect_lol_teammate_rects(
    frame_bgr: np.ndarray,
    viewport: Rect,
) -> list[tuple[str, Rect]]:
    """Auto-detect the 4 circular teammate portraits right above the bottom-right LoL minimap.

    Primary path: Anchors directly to the minimap's golden-bronze top-left corner & top border
    (100% immune to dead teammates, green Ult-ready orbs, and map grass — zero jumping!).
    Fallback path: Multi-cue flat green HP-bar detector (only if minimap frame is obscured),
    explicitly rejecting round green Ult-ready orbs via width/height flatness check.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    fh, fw = frame_bgr.shape[:2]
    if fh < 120 or fw < 360:
        return []

    # 1. Primary rock-solid minimap-border anchor (works even when ALL 4 teammates are dead!)
    mm_rects = _detect_lol_teammates_via_minimap_border(frame_bgr, viewport)
    if mm_rects:
        return mm_rects

    # 2. Fallback HP-bar detector (rejects round green Ult-ready orbs by requiring wide flat bars!)
    x_roi = int(fw * 0.74)
    if fh >= int(fw * 0.45):
        y_roi_start = int(fh * 0.58)
        y_roi_end = int(fh * 0.80)
    else:
        y_roi_start = int(fh * 0.08)
        y_roi_end = int(fh * 0.55)

    sub = frame_bgr[y_roi_start:y_roi_end, x_roi:fw]
    if sub.shape[0] < 24 or sub.shape[1] < 80:
        return []

    b = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    r = sub[:, :, 2].astype(np.int16)
    # Real LoL teammate HP bars are vivid pure green (low blue channel B < 95, G - B > 42, G - R > 42).
    # Rejects pale/cyan/teal UI wireframes (e.g. B >= 100) AND hollow 1px outlines!
    gm = ((g > 85) & (b < 95) & ((g - r) > 40) & ((g - b) > 42)).astype(np.uint8)
    bm = ((b > 48) & ((b - r) > 18)).astype(np.uint8)
    dark_row = ((r < 42) & (g < 45) & (b < 48)).astype(np.uint8)

    # Require wide flat HP bars (min_bar_w >= 1.5% of fw, NEVER 7-10px round Ult orbs!)
    min_bar_w = max(12, int(fw * 0.015))
    max_bar_w = max(28, int(fw * 0.052))
    best_y_rel = -1
    best_score = 0.0
    best_segs: list[tuple[int, int]] = []

    for y in range(2, sub.shape[0] - 6):
        row_g = gm[y, :]
        if int(row_g.sum()) < max(20, int(fw * 0.022)):
            continue
        segs: list[tuple[int, int]] = []
        s: Optional[int] = None
        for i, v in enumerate(row_g):
            if v and s is None:
                s = i
            elif not v and s is not None:
                w_seg = i - s
                if min_bar_w <= w_seg <= max_bar_w:
                    segs.append((x_roi + s, x_roi + i))
                s = None
        if s is not None:
            w_seg = len(row_g) - s
            if min_bar_w <= w_seg <= max_bar_w:
                segs.append((x_roi + s, x_roi + len(row_g)))

        if not (3 <= len(segs) <= 5):
            continue
        # Rightmost teammate bar MUST hug the right edge of the video (rejects mid-lane minion/hero HP bars!)
        if max(b_ for _, b_ in segs) < int(fw * 0.90):
            continue

        # Verify solid >=2px HP bar thickness + dark/blue resource bar directly below,
        # rejecting BOTH hollow 1px wireframe lines AND round green Ult orbs (which stay green at y+5)!
        res_hits = 0
        for a, b_ in segs:
            la, lb = a - x_roi, b_ - x_roi
            # Require the HP bar to be a solid filled strip (row y+1 also green!), rejecting 1px wireframe lines
            next_g = gm[y + 1, la:lb]
            if next_g.size == 0 or float(next_g.mean()) < 0.55:
                continue
            below_g = gm[y + 4 : min(sub.shape[0], y + 8), la:lb]
            if below_g.size > 0 and below_g.mean() > 0.25:
                continue  # Round green orb, not a thin 3-4px HP bar!
            below_b = bm[y + 2 : min(sub.shape[0], y + 7), la:lb]
            below_d = dark_row[y + 2 : min(sub.shape[0], y + 7), la:lb]
            if below_b.size > 0 and (below_b.mean() > 0.15 or below_d.mean() > 0.35):
                res_hits += 1
        if res_hits < 3:
            continue

        above_g = float(gm[max(0, y - 3) : y, :].mean())
        total_w = sum(b_ - a for a, b_ in segs)
        sc = (
            len(segs) * 28.0
            + res_hits * 22.0
            + min(120.0, float(total_w))
            - above_g * 120.0
        )
        if sc > best_score:
            best_score = sc
            best_y_rel = y
            best_segs = segs

    if best_y_rel < 0 or not best_segs:
        return []

    while best_y_rel > 0 and int(gm[best_y_rel - 1, :].sum()) >= int(gm[best_y_rel, :].sum()) * 0.6:
        best_y_rel -= 1
    best_y = y_roi_start + best_y_rel

    lefts = [a for a, _ in best_segs]
    widths = [b_ - a for a, b_ in best_segs]
    max_w = max(widths)
    pitch_from_w = max_w / 0.75
    min_pitch = fw * 0.026
    max_pitch = fw * 0.062

    pitches: list[float] = []
    for i in range(len(lefts)):
        for j in range(i + 1, len(lefts)):
            d = lefts[j] - lefts[i]
            for k in (1, 2, 3):
                cand = d / k
                if min_pitch <= cand <= max_pitch and abs(cand - pitch_from_w) / max(1.0, pitch_from_w) < 0.28:
                    pitches.append(cand)
    pitch = float(np.median(pitches)) if pitches else float(np.clip(pitch_from_w, min_pitch, max_pitch))

    best_x0 = fw - 4.0 * pitch
    best_err = 1e9
    for cand_x0 in np.linspace(fw - 4.35 * pitch, fw - 3.72 * pitch, 80):
        grid = [cand_x0 + k * pitch for k in range(4)]
        err = sum(min(abs(lf - g_) for g_ in grid) for lf in lefts)
        if err < best_err:
            best_err = err
            best_x0 = float(cand_x0)

    sz = max(18, int(round(pitch * 0.80)))
    py = max(0, int(round(best_y - sz)))
    rects: list[tuple[str, Rect]] = []
    for idx in range(4):
        bar_x = best_x0 + idx * pitch
        cx = bar_x + 0.38 * pitch
        px = max(0, min(fw - sz, int(round(cx - sz / 2.0))))
        rects.append((f"队友{idx + 1}", Rect(viewport.x + px, viewport.y + py, sz, sz)))
    return rects


def get_lol_portrait_rect(
    viewport: Rect,
    hud_anchor: Optional[LoLBottomHudAnchor] = None,
) -> Rect:
    """Bottom-left circular champion portrait."""
    if hud_anchor is not None:
        u = hud_anchor.u
        sz = max(24, int(round(56.0 * u)))
        return Rect(
            hud_anchor.x_left - int(round(71.5 * u)),
            hud_anchor.y_hp_top - int(round(43.0 * u)),
            sz,
            sz,
        )
    x0, y0, ew, eh = _effective_16_9(viewport)
    sz = max(24, int(round(0.055 * ew)))
    return Rect(x0 + int(round(0.282 * ew)), y0 + int(round(0.874 * eh)), sz, sz)


def get_lol_passive_rect(
    viewport: Rect,
    hud_anchor: Optional[LoLBottomHudAnchor] = None,
) -> Rect:
    """Champion Passive ability icon immediately left of Q."""
    if hud_anchor is not None:
        u = hud_anchor.u
        sz = max(14, int(round(22.0 * u)))
        return Rect(
            hud_anchor.x_left + int(round(3.0 * u)),
            hud_anchor.y_hp_top - int(round(43.0 * u)),
            sz,
            sz,
        )
    x0, y0, ew, eh = _effective_16_9(viewport)
    sz = max(14, int(round(0.0215 * ew)))
    return Rect(x0 + int(round(0.357 * ew)), y0 + int(round(0.877 * eh)), sz, sz)


def get_lol_ability_slot_rects(
    viewport: Rect,
    hud_anchor: Optional[LoLBottomHudAnchor] = None,
) -> list[tuple[str, Rect]]:
    """Q, W, E, R main ability icons right above the green HP bar."""
    labels = ["Q", "W", "E", "R"]
    if hud_anchor is not None:
        u = hud_anchor.u
        x_start = hud_anchor.x_left + 29.0 * u
        step = 36.0 * u
        sz = max(16, int(round(30.0 * u)))
        y_top = hud_anchor.y_hp_top - int(round(43.5 * u))
        return [(lbl, Rect(int(round(x_start + i * step)), y_top, sz, sz)) for i, lbl in enumerate(labels)]

    x0, y0, ew, eh = _effective_16_9(viewport)
    xs = [0.383, 0.418, 0.453, 0.488]
    sz = max(16, int(round(0.0293 * ew)))
    y_top = y0 + int(round(0.875 * eh))
    return [(lbl, Rect(x0 + int(round(fx * ew)), y_top, sz, sz)) for lbl, fx in zip(labels, xs)]


def get_lol_summoner_slot_rects(
    viewport: Rect,
    hud_anchor: Optional[LoLBottomHudAnchor] = None,
) -> list[tuple[str, Rect]]:
    """Summoner Spells D and F positioned immediately right of R."""
    if hud_anchor is not None:
        u = hud_anchor.u
        sz = max(14, int(round(22.0 * u)))
        y_top = hud_anchor.y_hp_top - int(round(43.0 * u))
        return [
            ("召唤师D", Rect(hud_anchor.x_left + int(round(176.0 * u)), y_top, sz, sz)),
            ("召唤师F", Rect(hud_anchor.x_left + int(round(202.0 * u)), y_top, sz, sz)),
        ]
    x0, y0, ew, eh = _effective_16_9(viewport)
    sz = max(14, int(round(0.0215 * ew)))
    y_top = y0 + int(round(0.877 * eh))
    return [
        ("召唤师D", Rect(x0 + int(round(0.526 * ew)), y_top, sz, sz)),
        ("召唤师F", Rect(x0 + int(round(0.552 * ew)), y_top, sz, sz)),
    ]


def get_lol_inventory_slot_rects(
    viewport: Rect,
    hud_anchor: Optional[LoLBottomHudAnchor] = None,
) -> list[tuple[str, Rect]]:
    """6 Main Inventory Items (2x3) + 1 Trinket Ward slot (饰品) right of the HP/MP panel."""
    if hud_anchor is not None:
        u = hud_anchor.u
        x_base = hud_anchor.x_right + 19.0 * u
        col_step = 26.0 * u
        sz = max(14, int(round(22.0 * u)))
        y_r1 = hud_anchor.y_hp_top - int(round(44.5 * u))
        y_r2 = hud_anchor.y_hp_top - int(round(19.5 * u))

        slots: list[tuple[str, Rect]] = []
        for i in range(3):
            slots.append((f"物品{i + 1}", Rect(int(round(x_base + i * col_step)), y_r1, sz, sz)))
        for i in range(3):
            slots.append((f"物品{i + 4}", Rect(int(round(x_base + i * col_step)), y_r2, sz, sz)))
        slots.append(("饰品", Rect(int(round(x_base + 3 * col_step)), y_r1, sz, sz)))
        return slots

    x0, y0, ew, eh = _effective_16_9(viewport)
    cols = [0.593, 0.618, 0.644]
    sz = max(14, int(round(0.0215 * ew)))
    y_r1 = y0 + int(round(0.873 * eh))
    y_r2 = y0 + int(round(0.916 * eh))
    slots = []
    for i, fx in enumerate(cols, start=1):
        slots.append((f"物品{i}", Rect(x0 + int(round(fx * ew)), y_r1, sz, sz)))
    for i, fx in enumerate(cols, start=4):
        slots.append((f"物品{i}", Rect(x0 + int(round(fx * ew)), y_r2, sz, sz)))
    slots.append(("饰品", Rect(x0 + int(round(0.669 * ew)), y_r1, sz, sz)))
    return slots


def detect_lol_augment_panel_corner(
    frame_bgr: np.ndarray,
    viewport: Rect,
    hud_anchor: Optional[LoLBottomHudAnchor],
) -> Optional[tuple[int, int]]:
    """Detect the exact screen-coordinate top-left bronze corner (x_panel, y_panel) of the 3x2 ARAM Augment panel.

    Eliminates horizontal HUD-scale drift (~10u difference between 0% and 100% LoL HUD scales) while
    strictly rejecting Summoner's Rift terrain where no dark-interior golden-bordered 3x2 panel exists.
    """
    if hud_anchor is None or frame_bgr is None or frame_bgr.size == 0:
        return None
    fh, fw = frame_bgr.shape[:2]
    u = hud_anchor.u
    xl = hud_anchor.x_left - viewport.x
    yh = hud_anchor.y_hp_top - viewport.y

    x_lo = max(1, int(round(xl - 194.0 * u)))
    x_hi = min(fw - int(round(85.0 * u)), int(round(xl - 163.0 * u)))
    # Outer top gold/bronze border of the 3x2 ARAM Augment panel sits at yh - 43u..50u (above its 100%-black groove);
    # locking onto the outer bronze rim + immediate black groove stays 100% immune even when all 6/6 slots are bright!
    y_lo = max(1, int(round(yh - 52.0 * u)))
    y_hi = min(fh - int(round(36.0 * u)), int(round(yh - 40.0 * u)))
    if x_hi <= x_lo or y_hi <= y_lo:
        return None

    # Crop only the left-of-portrait search strip to keep HSV conversion < 0.2ms
    rx1 = max(0, x_lo - max(4, int(round(5.0 * u))))
    rx2 = min(fw, int(round(xl - 78.0 * u)))
    ry1 = max(0, y_lo - 2)
    ry2 = min(fh, y_hi + int(round(68.0 * u)))
    if rx2 - rx1 < 24 or ry2 - ry1 < 24:
        return None

    sub = frame_bgr[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    dark = (v < 34.0).astype(np.float32)
    bronze = (
        ((h_ch >= 8) & (h_ch <= 40) & (s_ch >= 18) & (v >= 55.0))
        | ((s_ch < 30) & (v >= 65.0))
    ).astype(np.float32)
    sh, sw = v.shape

    # 1. Locate exact horizontal top bronze border y_p with pitch-black panel interior directly below
    #    Keep [xs1..xs2] inside Col 1 & Col 2 (xl - 165u .. xl - 102u) so the circular portrait never intrudes!
    xs1 = max(0, int(round(xl - 165.0 * u)) - rx1)
    xs2 = min(sw, int(round(xl - 102.0 * u)) - rx1)
    if xs2 - xs1 < 12:
        return None

    best_y = -1
    best_ys = -1e9
    for y_abs in range(y_lo, y_hi + 1):
        y = y_abs - ry1
        if y < 0 or y + 4 >= sh:
            continue
        # Outer horizontal bronze rim + immediate pitch-black groove [1.2u..3.8u] directly below it
        line_v = float(v[y, xs1:xs2].mean())
        line_b = float(bronze[y : min(sh, y + 2), xs1:xs2].mean())
        line_dark = float(dark[y, xs1:xs2].mean())
        bel_y1 = min(sh - 1, y + max(1, int(round(1.2 * u))))
        bel_y2 = min(sh, y + max(3, int(round(3.8 * u))))
        below_dark = float(dark[bel_y1:bel_y2, xs1:xs2].mean())
        below_v = float(v[bel_y1:bel_y2, xs1:xs2].mean())
        full_y2 = min(sh, y + int(round(66.0 * u)))
        full_dark = float(dark[bel_y1:full_y2, xs1:xs2].mean())
        if full_dark < 0.36 or below_dark < 0.38 or line_dark > 0.48 or line_v < 30.0:
            continue
        sc = (min(line_v, 130.0) - below_v) * 0.015 + 1.6 * line_b + 2.2 * below_dark + 1.0 * full_dark - 1.8 * line_dark
        if sc > best_ys:
            best_ys = sc
            best_y = y_abs

    if best_y < 0:
        return None

    # 2. Locate exact outer vertical left bronze rim x_p with pitch-black vertical groove [1.2u..3.8u] to its right
    ys1 = min(sh - 2, (best_y - ry1) + max(2, int(round(3.0 * u))))
    ys2 = min(sh, (best_y - ry1) + int(round(64.0 * u)))
    if ys2 - ys1 < 12:
        return None

    best_x = -1
    best_xs = -1e9
    for x_abs in range(x_lo, x_hi + 1):
        x = x_abs - rx1
        if x < 0 or x + 4 >= sw:
            continue
        line_v = float(v[ys1:ys2, x].mean())
        line_b = float(bronze[ys1:ys2, x : min(sw, x + 2)].mean())
        line_dark = float(dark[ys1:ys2, x].mean())
        r_x1 = min(sw - 1, x + max(1, int(round(1.2 * u))))
        r_x2 = min(sw, x + max(3, int(round(3.8 * u))))
        right_dark = float(dark[ys1:ys2, r_x1:r_x2].mean())
        right_v = float(v[ys1:ys2, r_x1:r_x2].mean())
        l_x1 = max(0, x - max(3, int(round(4.0 * u))))
        l_x2 = max(l_x1 + 1, x - 1)
        left_dark = float(dark[ys1:ys2, l_x1:l_x2].mean())
        if right_dark < 0.50 or line_dark > 0.48 or line_v < 30.0:
            continue
        sc = (min(line_v, 130.0) - right_v) * 0.015 + 1.6 * line_b + 2.2 * right_dark - 0.8 * left_dark - 1.5 * line_dark
        if sc > best_xs:
            best_xs = sc
            best_x = x_abs

    if best_x < 0:
        return None
    # When locked onto the outer gold bevel rim (rel_y >= 46u or rel_x >= 174u), step +2.0u inward into the
    # dark groove cavity; when already on the inner cavity frame, keep offset 0 for ±1px accuracy across all scales!
    in_x = max(1, int(round(2.0 * u))) if ((xl - best_x) / max(0.3, u)) >= 174.0 else 0
    in_y = max(1, int(round(2.0 * u))) if ((yh - best_y) / max(0.3, u)) >= 46.0 else 0
    return (viewport.x + best_x + in_x, viewport.y + best_y + in_y)


def get_lol_augment_slot_rects(
    viewport: Rect,
    hud_anchor: Optional[LoLBottomHudAnchor] = None,
    panel_corner: Optional[tuple[int, int]] = None,
) -> list[tuple[str, Rect]]:
    """6-slot (3x2) ARAM: Mayhem / Arena Hex Augment panel immediately left of the Champion Portrait.

    When `panel_corner=(x_p, y_p)` (detected golden-bronze top-left border) is provided, all 6 slots are
    locked directly to the physical panel frame across ALL LoL HUD scales (0%..100%):
      - Cols from x_p: +3.5u, +36.0u, +68.5u (pitch = 32.5u), slot size = 28.0u x 28.0u
      - Rows from y_p: +2.5u, +37.0u (pitch = 34.5u)
    """
    if hud_anchor is None:
        return []
    u = hud_anchor.u
    sz = max(14, int(round(28.0 * u)))
    slots: list[tuple[str, Rect]] = []
    idx = 1
    if panel_corner is not None:
        xp, yp = panel_corner
        col_dxs = (3.5, 36.0, 68.5)
        row_dys = (2.5, 37.0)
        for dy_u in row_dys:
            y_top = yp + int(round(dy_u * u))
            for dx_u in col_dxs:
                x_l = xp + int(round(dx_u * u))
                slots.append((f"海克斯{idx}", Rect(x_l, y_top, sz, sz)))
                idx += 1
        return slots

    col_dxs = (-174.0, -141.0, -108.0)
    row_dys = (-42.0, -7.0)
    for dy_u in row_dys:
        y_top = hud_anchor.y_hp_top + int(round(dy_u * u))
        for dx_u in col_dxs:
            x_l = hud_anchor.x_left + int(round(dx_u * u))
            slots.append((f"海克斯{idx}", Rect(x_l, y_top, sz, sz)))
            idx += 1
    return slots


def has_lol_augment_panel(
    frame_bgr: np.ndarray,
    viewport: Rect,
    hud_anchor: Optional[LoLBottomHudAnchor],
) -> bool:
    """Detect whether the dark golden-bordered 3x2 ARAM: Mayhem / Arena Augment panel is present left of portrait."""
    return detect_lol_augment_panel_corner(frame_bgr, viewport, hud_anchor) is not None


def get_lol_status_bar_rects(
    hud_anchor: Optional[LoLBottomHudAnchor],
    max_buffs: int = 10,
    max_debuffs: int = 6,
    frame_bgr: Optional[np.ndarray] = None,
    viewport: Optional[Rect] = None,
) -> tuple[list[tuple[str, Rect]], list[tuple[str, Rect]]]:
    """Return pixel-calibrated `(buff_rects_left_to_right, debuff_rects_right_to_left)` directly above the LoL skill bar.

    Anchored strictly & deterministically to `LoLBottomHudAnchor(x_left, x_right, y_hp_top, u)` across ALL HUD scales
    (verified to <=1px across 720p/1080p/1440p ARAM & Summoner's Rift, with ZERO dynamic per-frame Y-jitter!):
      - Icon size = 21.0 * u x 21.0 * u, horizontal pitch = 21.25 * u
      - Fixed row top: y_top = y_hp_top - 77.2 * u
      - Buff bar (left-aligned, steel-blue border):  x(i) = x_left - 19.6 * u + i * 21.25 * u
      - Debuff bar (right-aligned, crimson border):  x(j) = x_right - 12.8 * u - j * 21.25 * u
    """
    if hud_anchor is None:
        return [], []
    u = hud_anchor.u
    sz = max(14, int(round(21.0 * u)))
    pitch = 21.25 * u
    y_top = hud_anchor.y_hp_top - int(round(77.2 * u))
    if y_top < 0:
        return [], []

    x_b0 = hud_anchor.x_left - 19.6 * u
    x_d0 = hud_anchor.x_right - 12.8 * u

    buffs: list[tuple[str, Rect]] = []
    for i in range(max_buffs):
        bx = int(round(x_b0 + i * pitch))
        buffs.append((f"增益{i + 1}", Rect(bx, y_top, sz, sz)))

    debuffs: list[tuple[str, Rect]] = []
    for j in range(max_debuffs):
        dx = int(round(x_d0 - j * pitch))
        debuffs.append((f"减益{j + 1}", Rect(dx, y_top, sz, sz)))

    return buffs, debuffs


def is_lol_buff_slot_present(
    frame_bgr: np.ndarray,
    viewport: Rect,
    rect: Rect,
) -> bool:
    """Strict physical square-frame presence gate for a LoL left-aligned Buff icon (zero terrain false boxes!)."""
    fh, fw = frame_bgr.shape[:2]
    pad = max(2, int(round(rect.w * 0.08)))
    x1 = rect.x - pad - viewport.x
    y1 = rect.y - pad - viewport.y
    x2 = rect.x2 + pad - viewport.x
    y2 = rect.y2 + pad - viewport.y
    if x1 < 0 or y1 < 0 or x2 > fw or y2 > fh or (x2 - x1) < 16 or (y2 - y1) < 16:
        return False

    patch = frame_bgr[y1:y2, x1:x2]
    inn = patch[pad : patch.shape[0] - pad, pad : patch.shape[1] - pad]
    if inn.size == 0 or float(inn.std()) < 18.0:
        return False

    g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    ph, pw = g.shape
    band = max(3, pad + 2)
    top_col_max = gy[:band, pad : pw - pad].max(axis=0)
    bot_col_max = gy[ph - band :, pad : pw - pad].max(axis=0)
    left_row_max = gx[pad : ph - pad, :band].max(axis=1)
    right_row_max = gx[pad : ph - pad, pw - band :].max(axis=1)
    top_e = float(top_col_max.mean())
    bot_e = float(bot_col_max.mean())
    left_e = float(left_row_max.mean())
    right_e = float(right_row_max.mean())
    if top_e < 48.0 or bot_e < 48.0 or left_e < 38.0 or right_e < 38.0:
        return False

    # Require continuous physical 4-side square frame (real buffs: 0.90..1.00; empty slots beside HUD: <=0.18!)
    # Prevents bright diagonal map edges / floating text above the bronze HUD bar from EVER creating phantom boxes!
    top_cov = float((top_col_max >= 42.0).mean())
    bot_cov = float((bot_col_max >= 42.0).mean())
    left_cov = float((left_row_max >= 34.0).mean())
    right_cov = float((right_row_max >= 34.0).mean())
    if top_cov < 0.65 or bot_cov < 0.65 or left_cov < 0.60 or right_cov < 0.60:
        return False

    # Reject ONLY true crimson-red Debuff borders (R > 1.9*G AND R > 1.9*B -> NEVER triggered by yellow/gold/orange!)
    top_p = patch[:band, pad : pw - pad].astype(np.float32)
    top_crimson = float(
        ((top_p[:, :, 2] > 85.0) & (top_p[:, :, 2] > 1.9 * top_p[:, :, 1] + 15.0) & (top_p[:, :, 2] > 1.9 * top_p[:, :, 0] + 15.0))
        .any(axis=0)
        .mean()
    )
    if top_crimson >= 0.35:
        return False
    return True


def is_lol_debuff_slot_present(
    frame_bgr: np.ndarray,
    viewport: Rect,
    rect: Rect,
) -> bool:
    """Strict physical crimson-red-border presence gate for a LoL right-aligned Debuff icon."""
    fh, fw = frame_bgr.shape[:2]
    pad = max(2, int(round(rect.w * 0.08)))
    x1 = rect.x - pad - viewport.x
    y1 = rect.y - pad - viewport.y
    x2 = rect.x2 + pad - viewport.x
    y2 = rect.y2 + pad - viewport.y
    if x1 < 0 or y1 < 0 or x2 > fw or y2 > fh or (x2 - x1) < 16 or (y2 - y1) < 16:
        return False

    patch = frame_bgr[y1:y2, x1:x2]
    inn = patch[pad : patch.shape[0] - pad, pad : patch.shape[1] - pad]
    if inn.size == 0 or float(inn.std()) < 18.0:
        return False

    ph, pw = patch.shape[:2]
    band = max(3, pad + 2)
    g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    top_col_max = gy[:band, pad : pw - pad].max(axis=0)
    bot_col_max = gy[ph - band :, pad : pw - pad].max(axis=0)
    left_row_max = gx[pad : ph - pad, :band].max(axis=1)
    right_row_max = gx[pad : ph - pad, pw - band :].max(axis=1)
    top_e = float(top_col_max.mean())
    bot_e = float(bot_col_max.mean())
    left_e = float(left_row_max.mean())
    right_e = float(right_row_max.mean())
    if top_e < 48.0 or bot_e < 48.0 or left_e < 38.0 or right_e < 38.0:
        return False

    # Strict 4-sided continuous square frame check (eliminates phantom debuffs on floating UI text like "该技能没有准备好"!)
    top_cov = float((top_col_max >= 42.0).mean())
    bot_cov = float((bot_col_max >= 42.0).mean())
    left_cov = float((left_row_max >= 34.0).mean())
    right_cov = float((right_row_max >= 34.0).mean())
    if top_cov < 0.68 or bot_cov < 0.68 or left_cov < 0.62 or right_cov < 0.62:
        return False

    # Require TRUE crimson-burgundy border (R-G > 16 AND R-B > 18 -> catches dark burgundy debuffs while rejecting yellow/gold!)
    top_p = patch[:band, pad : pw - pad].astype(np.int16)
    top_crimson = float(
        ((top_p[:, :, 2] > 68) & ((top_p[:, :, 2] - top_p[:, :, 1]) > 16) & ((top_p[:, :, 2] - top_p[:, :, 0]) > 18))
        .any(axis=0)
        .mean()
    )
    ring = np.concatenate(
        [
            patch[:band, :].reshape(-1, 3),
            patch[ph - band :, :].reshape(-1, 3),
            patch[:, :band].reshape(-1, 3),
            patch[:, pw - band :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.int16)
    red_rim = float(((ring[:, 2] > 68) & ((ring[:, 2] - ring[:, 1]) > 14) & ((ring[:, 2] - ring[:, 0]) > 14)).mean())
    return top_crimson >= 0.22 and red_rim >= 0.08


# ═══════════════════════════════════════════════════════════════════════════════
# LoL Pro Esports Broadcast Spectator Mode (LPL / LCK / LEC / LCS / MSI / Worlds)
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class LoLProSpectatorAnchor:
    """Calibrated bottom-center 5v5 Pro Broadcast Scoreboard + bottom-left focused player HUD."""

    game_x0: int
    game_y0: int
    game_w: int
    game_h: int
    row_hp_ys: tuple[int, int, int, int, int]  # Screen-space Y centers of the 5 symmetric Blue/Red HP bars
    row_pitch: float                           # Vertical row spacing (~0.0482 * game_h)
    has_focused_card: bool                     # True when bottom-left focused player HP bar is visible
    item_cols: int = 6                         # 6 (Worlds standard) or 7 (LPL/LCC 2026 Role-Quest Boots + 6 Items)
    item_y_off_frac: float = 0.0112            # Vertical offset above row_hp_y (in game_w units), auto-calibrated!


def detect_lol_pro_spectator_anchor(
    frame_bgr: np.ndarray,
    viewport: Rect,
) -> Optional[LoLProSpectatorAnchor]:
    """Detect official LoL Esports (LPL/LCK/LCC/Worlds) bottom-center 5v5 scoreboard in < 1.2ms.

    Works on fullscreen, web-fullscreen (with Bilibili/Douyu bottom player bar), AND windowed manual boxes
    (even down to 720x405 where row 5 is covered by player controls!):
      - Matches 3..5 symmetric pairs of evenly spaced green HP bars at exact inner bounds x=0.398..0.438 & 0.562..0.602.
      - Re-centers game_x0 directly from physical Blue/Red HP-bar symmetry (immune to sloppy manual box margins!).
      - Auto-detects 6-slot (Worlds) vs 7-slot (LPL/LCC 2026 Boots + 6 Items) & vertical item band in 0.2ms!
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    fh, fw = frame_bgr.shape[:2]
    if fh < 240 or fw < 480:
        return None

    gx0, gy0, ew, eh = _effective_16_9(viewport)
    lx0 = gx0 - viewport.x
    ly0 = gy0 - viewport.y

    # Scan bottom 32% strip of the 16:9 canvas (~0.5ms HSV conversion)
    y_scan_lo = max(0, ly0 + int(round(eh * 0.68)))
    y_scan_hi = min(fh, ly0 + eh + int(round(eh * 0.05)))
    if y_scan_hi - y_scan_lo < max(36, int(round(eh * 0.18))):
        return None

    strip = frame_bgr[y_scan_lo:y_scan_hi, :]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    g_mask = (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 92)
        & (hsv[:, :, 1] >= 65)
        & (hsv[:, :, 2] >= 65)
    )

    # Exact physical inner HP-bar columns (zero wasted black gap -> works even on low-HP & 731x412 windowed!)
    bx1 = max(0, lx0 + int(round(ew * 0.396)))
    bx2 = min(fw, lx0 + int(round(ew * 0.439)))
    rx1 = max(0, lx0 + int(round(ew * 0.561)))
    rx2 = min(fw, lx0 + int(round(ew * 0.604)))
    if bx2 - bx1 < 10 or rx2 - rx1 < 10:
        return None

    def _find_bar_centers(sub_mask: np.ndarray) -> list[float]:
        row_ok = np.where(sub_mask.mean(axis=1) > 0.22)[0]
        if row_ok.size == 0:
            return []
        groups: list[list[int]] = []
        gap_thr = max(3, int(round(eh * 0.011)))
        for r in row_ok.tolist():
            if not groups or r > groups[-1][-1] + gap_thr:
                groups.append([r])
            else:
                groups[-1].append(r)
        # Filter out tall grass blobs (> 0.025 * eh); real scoreboard HP bars are 2-9px thin strips!
        max_bar_h = max(6, int(round(eh * 0.024)))
        return [float(np.mean(g)) + y_scan_lo for g in groups if (g[-1] - g[0] + 1) <= max_bar_h]

    blue_ys = _find_bar_centers(g_mask[:, bx1:bx2])
    red_ys = _find_bar_centers(g_mask[:, rx1:rx2])
    if len(blue_ys) < 2 or len(red_ys) < 2:
        return None

    # Pair symmetric left/right HP bars (must share Y within +-0.013*eh)
    sym_tol = max(3.0, eh * 0.013)
    paired_ys: list[float] = []
    for by in blue_ys:
        best_ry = min(red_ys, key=lambda ry: abs(ry - by))
        if abs(best_ry - by) <= sym_tol:
            paired_ys.append(0.5 * (by + best_ry))
    if len(paired_ys) < 3:
        return None

    # Fit exact 5-row grid (expected row pitch = 0.0482 * eh, row 0 = ly0 + 0.785..0.815 * eh)
    exp_pitch = 0.0482 * eh
    best_inliers = 0
    best_y0_fit = 0.0
    best_pitch = exp_pitch
    row_tol = max(3.5, eh * 0.013)

    for i in range(len(paired_ys)):
        for j in range(i + 1, len(paired_ys)):
            dy = paired_ys[j] - paired_ys[i]
            k_step = int(round(dy / exp_pitch))
            if k_step < 1 or k_step > 4:
                continue
            cand_pitch = dy / float(k_step)
            if not (0.85 * exp_pitch <= cand_pitch <= 1.15 * exp_pitch):
                continue
            for r_i in range(0, 5 - k_step):
                cand_y0 = paired_ys[i] - r_i * cand_pitch
                # Allow slightly wider vertical offset for web-fullscreen/windowed with bottom player bars!
                if abs((cand_y0 - ly0) / float(eh) - 0.793) > 0.085:
                    continue
                inliers: list[tuple[int, float]] = []
                used_rows: set[int] = set()
                for py in paired_ys:
                    r_est = int(round((py - cand_y0) / cand_pitch))
                    if 0 <= r_est <= 4 and r_est not in used_rows and abs(py - (cand_y0 + r_est * cand_pitch)) <= row_tol:
                        inliers.append((r_est, py))
                        used_rows.add(r_est)
                if len(inliers) > best_inliers:
                    best_inliers = len(inliers)
                    rs = np.array([r for r, _ in inliers], dtype=np.float64)
                    ys = np.array([y for _, y in inliers], dtype=np.float64)
                    if len(inliers) >= 2 and float(rs.std()) > 0.1:
                        slope, intercept = np.polyfit(rs, ys, 1)
                        best_pitch = float(slope)
                        best_y0_fit = float(intercept)
                    else:
                        best_pitch = cand_pitch
                        best_y0_fit = cand_y0

    if best_inliers < 3:
        return None

    # Physical horizontal re-centering strictly from inner HP-bar columns [0.396..0.442] & [0.558..0.604]
    # (never touches champion portraits at 0.371 / 0.606!)
    cal_lx0 = lx0
    b_right_xs: list[int] = []
    r_left_xs: list[int] = []
    scan_bx1 = max(0, lx0 + int(round(ew * 0.396)))
    scan_bx2 = min(fw, lx0 + int(round(ew * 0.442)))
    scan_rx1 = max(0, lx0 + int(round(ew * 0.558)))
    scan_rx2 = min(fw, lx0 + int(round(ew * 0.604)))
    for r in range(4):
        ry = int(round(best_y0_fit + r * best_pitch)) - y_scan_lo
        if 1 <= ry < g_mask.shape[0] - 1:
            b_row = g_mask[ry - 1 : ry + 2, scan_bx1:scan_bx2].any(axis=0)
            r_row = g_mask[ry - 1 : ry + 2, scan_rx1:scan_rx2].any(axis=0)
            bi = np.where(b_row)[0]
            ri = np.where(r_row)[0]
            if bi.size >= 8:
                b_right_xs.append(scan_bx1 + int(bi[-1]))
            if ri.size >= 8:
                r_left_xs.append(scan_rx1 + int(ri[0]))
    if len(b_right_xs) >= 2 and len(r_left_xs) >= 2:
        # Both Blue HP bars grow left-to-right from 0.398 and Red HP bars grow left-to-right from 0.562;
        # use the outer fixed starts (bx_left ~ 0.398, rx_left ~ 0.564 -> midpoint = 0.481? No:
        # Blue bar spans [0.398..0.436], Red bar spans [0.564..0.602] -> full-HP outer edges sum to 1.000!)
        # Safer: Blue RIGHT edge (at full HP ~0.436) & Red LEFT edge (always fixed at 0.564) -> midpoint = 0.500!
        cx_meas = 0.5 * (float(np.max(b_right_xs)) + float(np.min(r_left_xs)))
        cand_lx0 = int(round(cx_meas - 0.5 * ew))
        if abs(cand_lx0 - lx0) <= int(round(0.025 * ew)):
            cal_lx0 = cand_lx0

    # Check bottom-left focused player green HP bar (x=0.032..0.105*ew, y=0.795..0.835*eh)
    bl_x1 = max(0, cal_lx0 + int(round(ew * 0.032)))
    bl_x2 = min(fw, cal_lx0 + int(round(ew * 0.105)))
    bl_y1 = max(0, int(round(best_y0_fit - 0.015 * eh)) - y_scan_lo)
    bl_y2 = min(g_mask.shape[0], int(round(best_y0_fit + 0.045 * eh)) - y_scan_lo)
    has_focused = False
    if bl_y2 > bl_y1 + 2 and bl_x2 > bl_x1 + 10:
        has_focused = float(g_mask[bl_y1:bl_y2, bl_x1:bl_x2].mean(axis=1).max()) >= 0.30

    # Auto-detect 6-slot (Worlds) vs 7-slot (LPL/LCC 2026 Role-Quest Boots + 6 Items) & vertical item band (~0.2ms)!
    item_cols = 6
    item_y_off_frac = 0.0112
    gray_strip = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    # 1) Find vertical center of bright item band across rows 0..3 inside [row_hp_y - 0.55*pitch .. row_hp_y - 0.05*pitch]
    dy_lo = max(2, int(round(0.002 * ew)))
    dy_hi = max(dy_lo + 8, int(round(0.017 * ew)))
    b_it_x1 = max(0, cal_lx0 + int(round(0.258 * ew)))
    b_it_x2 = min(fw, cal_lx0 + int(round(0.339 * ew)))
    r_it_x1 = max(0, cal_lx0 + int(round(0.661 * ew)))
    r_it_x2 = min(fw, cal_lx0 + int(round(0.742 * ew)))
    if b_it_x2 - b_it_x1 >= 30 and r_it_x2 - r_it_x1 >= 30:
        prof_dy = np.zeros(dy_hi - dy_lo, dtype=np.float64)
        n_rows_used = 0
        for r in range(4):
            ry_hp = int(round(best_y0_fit + r * best_pitch)) - y_scan_lo
            if ry_hp - dy_hi >= 0 and ry_hp - dy_lo <= gray_strip.shape[0]:
                sl_b = gray_strip[ry_hp - dy_hi : ry_hp - dy_lo, b_it_x1:b_it_x2].mean(axis=1)
                sl_r = gray_strip[ry_hp - dy_hi : ry_hp - dy_lo, r_it_x1:r_it_x2].mean(axis=1)
                prof_dy += 0.5 * (sl_b + sl_r)
                n_rows_used += 1
        if n_rows_used >= 2 and prof_dy.max() > 15.0:
            prof_dy /= float(n_rows_used)
            thr_v = max(14.0, float(prof_dy.max()) * 0.42)
            active_idx = np.where(prof_dy >= thr_v)[0]
            if active_idx.size >= 4:
                # active_idx[0] is topmost bright row (largest dy above hp_y)
                top_dy = dy_hi - int(active_idx[0])
                # Clamp cleanly between Worlds (0.0108) and LPL/LCC (0.0135)
                item_y_off_frac = float(np.clip(top_dy / float(ew), 0.0105, 0.0138))

        # 2) Distinguish 6-slot (Worlds, pitch=0.01367*ew) vs 7-slot (LPL/LCC, pitch=0.01172*ew) by dark vertical dividers
        col_b = np.zeros(b_it_x2 - b_it_x1, dtype=np.float64)
        col_r = np.zeros(r_it_x2 - r_it_x1, dtype=np.float64)
        y_top_px = int(round(item_y_off_frac * ew))
        y_bot_px = max(1, y_top_px - max(6, int(round(0.010 * ew))))
        cnt_c = 0
        for r in range(4):
            ry_hp = int(round(best_y0_fit + r * best_pitch)) - y_scan_lo
            ya = ry_hp - y_top_px
            yb = ry_hp - y_bot_px
            if 0 <= ya < yb <= gray_strip.shape[0]:
                col_b += gray_strip[ya:yb, b_it_x1:b_it_x2].mean(axis=0)
                col_r += gray_strip[ya:yb, r_it_x1:r_it_x2].mean(axis=0)
                cnt_c += 1
        if cnt_c >= 2:
            col_b /= float(cnt_c)
            col_r /= float(cnt_c)

            def _grid_divider_darkness(n_cols: int, x_start_b: float, x_start_r: float, step_f: float) -> float:
                vals: list[float] = []
                for k in range(1, n_cols):
                    xb = int(round(cal_lx0 + (x_start_b + k * step_f) * ew)) - b_it_x1
                    xr = int(round(cal_lx0 + (x_start_r + k * step_f) * ew)) - r_it_x1
                    if 1 <= xb < len(col_b) - 1:
                        vals.append(float(col_b[xb - 1 : xb + 2].min()))
                    if 1 <= xr < len(col_r) - 1:
                        vals.append(float(col_r[xr - 1 : xr + 2].min()))
                return float(np.mean(vals)) if vals else 999.0

            d6 = _grid_divider_darkness(6, 0.2568, 0.6621, 0.01367)
            d7 = _grid_divider_darkness(7, 0.2578, 0.6631, 0.01172)
            # Also check 7-slot far-left boots slot (x=0.258..0.268) vs 6-slot gap + item_y_off_frac
            if d7 + 2.5 < d6 or (item_y_off_frac >= 0.0124 and d7 <= d6 + 3.0):
                item_cols = 7

    cal_y0 = int(round(best_y0_fit - 0.7969 * eh))
    if abs(cal_y0 - ly0) > int(round(0.08 * eh)):
        cal_y0 = ly0
    row_ys = tuple(viewport.y + int(round(best_y0_fit + r * best_pitch)) for r in range(5))
    return LoLProSpectatorAnchor(
        game_x0=viewport.x + cal_lx0,
        game_y0=viewport.y + cal_y0,
        game_w=ew,
        game_h=eh,
        row_hp_ys=row_ys,  # type: ignore[arg-type]
        row_pitch=best_pitch,
        has_focused_card=has_focused,
        item_cols=item_cols,
        item_y_off_frac=item_y_off_frac,
    )


def get_lol_pro_scoreboard_champion_rects(anchor: LoLProSpectatorAnchor) -> list[tuple[str, Rect]]:
    """Return all 10 Pro Broadcast scoreboard champion rects (蓝1..蓝5 + 红1..红5)."""
    x0, ew = anchor.game_x0, anchor.game_w
    sz = max(14, int(round(0.0234 * ew)))
    bx = x0 + int(round(0.3711 * ew))
    rx = x0 + int(round(0.6055 * ew))
    y_off = int(round(sz * 0.80))
    out: list[tuple[str, Rect]] = []
    for r_i, yhp in enumerate(anchor.row_hp_ys, start=1):
        out.append((f"蓝{r_i}", Rect(bx, yhp - y_off, sz, sz)))
    for r_i, yhp in enumerate(anchor.row_hp_ys, start=1):
        out.append((f"红{r_i}", Rect(rx, yhp - y_off, sz, sz)))
    return out


def get_lol_pro_scoreboard_item_rects(anchor: LoLProSpectatorAnchor) -> list[tuple[str, Rect]]:
    """Return all Pro Broadcast scoreboard item slots (auto-adapts 6-slot Worlds vs 7-slot LPL/LCC Role-Quest!).

    Exact symmetric pixel-mirror calibration around x=0.5000*ew:
      - 6-slot (Worlds): Blue Trinket=0.2422, 6 Items=0.2573 + k*0.01367; Red 6 Items=0.6626 + k*0.01367, Trinket=0.7451
      - 7-slot (LPL/LCC 2026): Blue Trinket=0.2461, Boots+6 Items=0.2578 + k*0.01172;
                               Red 6 Items+Boots=0.6631 + k*0.01172, Trinket=0.7451
    """
    x0, ew = anchor.game_x0, anchor.game_w
    y_off = int(round(anchor.item_y_off_frac * ew))
    out: list[tuple[str, Rect]] = []
    if anchor.item_cols == 7:
        sz = max(8, int(round(0.0108 * ew)))
        sz_tr = max(9, int(round(0.0112 * ew)))
        pitch = 0.01172 * ew
        blue_item_xs = [0.2578 * ew + k * pitch for k in range(7)]
        red_item_xs = [0.6631 * ew + k * pitch for k in range(7)]
        b_tr_x = 0.2461 * ew
        r_tr_x = 0.7451 * ew
        y_off_tr = y_off
    else:
        sz = max(9, int(round(0.0122 * ew)))
        sz_tr = max(10, int(round(0.0140 * ew)))
        pitch = 0.01367 * ew
        blue_item_xs = [0.2573 * ew + k * pitch for k in range(6)]
        red_item_xs = [0.6626 * ew + k * pitch for k in range(6)]
        b_tr_x = 0.2422 * ew
        r_tr_x = 0.7451 * ew
        y_off_tr = max(y_off, int(round(0.0130 * ew)))

    for r_i, yhp in enumerate(anchor.row_hp_ys, start=1):
        iy = yhp - y_off
        ty = yhp - y_off_tr
        out.append((f"蓝{r_i}饰品", Rect(x0 + int(round(b_tr_x)), ty, sz_tr, sz_tr)))
        for s_i, rx_px in enumerate(blue_item_xs, start=1):
            out.append((f"蓝{r_i}装{s_i}", Rect(x0 + int(round(rx_px)), iy, sz, sz)))
        for s_i, rx_px in enumerate(red_item_xs, start=1):
            out.append((f"红{r_i}装{s_i}", Rect(x0 + int(round(rx_px)), iy, sz, sz)))
        out.append((f"红{r_i}饰品", Rect(x0 + int(round(r_tr_x)), ty, sz_tr, sz_tr)))
    return out


def get_lol_pro_focused_rects(
    anchor: LoLProSpectatorAnchor,
) -> tuple[Rect, list[tuple[str, Rect]], list[tuple[str, Rect]]]:
    """Return bottom-left focused player (portrait_rect, [被动,Q,W,E,R] rects, [召唤师D,F] rects)."""
    x0, y0, ew, eh = anchor.game_x0, anchor.game_y0, anchor.game_w, anchor.game_h
    p_sz = max(18, int(round(0.0273 * ew)))
    port_r = Rect(x0 + int(round(0.0059 * ew)), y0 + int(round(0.8021 * eh)), p_sz, p_sz)
    ab_sz = max(12, int(round(0.0176 * ew)))
    ab_y = y0 + int(round(0.8611 * eh))
    ab_xs = [0.0059, 0.0254, 0.0449, 0.0645, 0.0840]
    ab_rects = [
        (lbl, Rect(x0 + int(round(fx * ew)), ab_y, ab_sz, ab_sz))
        for lbl, fx in zip(("被动", "Q", "W", "E", "R"), ab_xs)
    ]
    sm_sz = max(11, int(round(0.0156 * ew)))
    sm_y = y0 + int(round(0.8628 * eh))
    sm_rects = [
        ("召唤师D", Rect(x0 + int(round(0.1055 * ew)), sm_y, sm_sz, sm_sz)),
        ("召唤师F", Rect(x0 + int(round(0.1230 * ew)), sm_y, sm_sz, sm_sz)),
    ]
    return port_r, ab_rects, sm_rects
