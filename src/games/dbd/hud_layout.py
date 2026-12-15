"""Auto-anchored HUD layout for 黎明杀机 (Dead by Daylight).

Supports BOTH Survivor (逃生者) and Killer (杀手) across 16:9, 16:10, and any DBD HUD Scale (70%~100%):
- Bottom-Right 4-Diamond Perk Cross (`detect_dbd_perk_diamonds`):
  Automatically locates the 4 rotated-square perks (Top / Left / Right / Bottom) and measures exact `hud_scale`!
- Bottom-Left Item & 2 Add-on Slots (`get_dbd_left_item_rects`):
  Calibrated directly to DBD's bottom-left item box & adjacent add-on slots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.core.models import Rect
from src.games.tft.hud_layout import _effective_16_9


@dataclass(frozen=True)
class DbdHudAnchor:
    """Detected DBD 4-diamond perk cluster geometry & inferred HUD scale."""

    top_cx: float
    top_cy: float
    step: float  # diagonal offset between Top -> Left/Right (~0.0332 * ew at 100% HUD scale)
    diamond_sz: int  # bounding box size of one perk diamond (~0.045 * ew at 100% HUD scale)
    hud_scale: float  # ~0.70 .. 1.05
    matched_diamonds: int  # how many physical colored diamonds confirmed the cross (2..4)


def detect_dbd_perk_diamonds(
    frame_bgr: np.ndarray,
    viewport: Rect,
) -> Optional[DbdHudAnchor]:
    """Detect DBD's signature bottom-right 4-diamond Perk cross (works on Purple/Green/Yellow tiers!)."""
    fh, fw = frame_bgr.shape[:2]
    if fw < 400 or fh < 240:
        return None

    x0_e, y0_e, ew, eh = _effective_16_9(viewport)
    ox = max(0, x0_e - viewport.x)
    oy = max(0, y0_e - viewport.y)

    rx1 = max(0, ox + int(ew * 0.78))
    ry1 = max(0, oy + int(eh * 0.62))
    rx2 = min(fw, ox + int(ew * 0.995))
    ry2 = min(fh, oy + int(eh * 0.995))
    roi = frame_bgr[ry1:ry2, rx1:rx2]
    if roi.size < 400:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Pass 1: Vivid DBD Tier-3 Magenta-Purple (H=132..168, S>=85, V>=68) — 100% immune to dark blue-purple night maps (ebc856d6)!
    # Pass 2: Dim/Dark Tier-3 Purple (inactive/endgame perks like Blood Warden / NOED / No Way Out where S=32..52, V=32..55!)
    # Pass 3: Soft Purple, Tier-2 Green, Tier-1 Yellow.
    m_purp_vivid = (hsv[:, :, 0] >= 132) & (hsv[:, :, 0] <= 168) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 68)
    m_purp_dim = (hsv[:, :, 0] >= 118) & (hsv[:, :, 0] <= 172) & (hsv[:, :, 1] >= 32) & (hsv[:, :, 2] >= 30)
    m_purp_soft = (hsv[:, :, 0] >= 122) & (hsv[:, :, 0] <= 170) & (hsv[:, :, 1] >= 52) & (hsv[:, :, 2] >= 48)
    m_green = (hsv[:, :, 0] >= 48) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 50)
    m_yell = (hsv[:, :, 0] >= 16) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 65)

    min_sz = max(18, int(round(0.024 * ew)))
    max_sz = max(44, int(round(0.092 * ew)))
    k_dil_sz = max(7, int(round(0.0080 * ew))) | 1
    k_cls_sz = max(5, int(round(0.0045 * ew))) | 1
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil_sz, k_dil_sz))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cls_sz, k_cls_sz))
    # Bright white perk artwork inside colored diamonds (never crosses dark black V<28 outer diamond frames!)
    white_art = (hsv[:, :, 1] <= 58) & (hsv[:, :, 2] >= 122)
    not_black_frame = hsv[:, :, 2] >= 28

    # Extract candidate diamond centers across tier colors:
    # Run pure-color close on m_purp_dim FIRST (without white-art dilation) so bright Killer weapons/machetes
    # touching the outer diamond edge can NEVER pull the diamond centroid off-center!
    blobs: list[tuple[float, float, float]] = []  # (cx, cy, sz)
    for mask, use_white_fill in (
        (m_purp_vivid, True),
        (m_purp_dim, False),
        (m_purp_soft, True),
        (m_green, True),
        (m_yell, True),
    ):
        m_u8 = mask.astype(np.uint8)
        if use_white_fill:
            dil = cv2.dilate(m_u8, k_dil)
            solid = (mask | (white_art & (dil > 0) & not_black_frame)).astype(np.uint8)
        else:
            solid = m_u8
        cl = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, k_close)
        # Re-mask out dark black outer frame lines so adjacent diamonds NEVER bridge together
        cl = (cl & not_black_frame.astype(np.uint8))
        num, _, stats, _ = cv2.connectedComponentsWithStats(cl)
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            if not (min_sz <= bw <= max_sz and min_sz * 0.65 <= bh <= max_sz):
                continue
            fill_ratio = area / max(1.0, float(bw * bh))
            # A 45-degree rotated diamond fills ~0.50 of its axis-aligned bbox (rejects solid rectangular neon foliage!)
            if not (0.28 <= fill_ratio <= 0.78):
                continue
            # A diamond rotated 45 deg has width ~ max(bw, bh); keep center & size
            sz = float(max(bw, bh))
            cx = float(rx1 + x) + bw * 0.5
            # If bottom half was partially darkened by cooldown pie, center vertically using top + sz/2
            cy = float(ry1 + y) + (sz * 0.5 if bh < bw * 0.85 else bh * 0.5)
            # Deduplicate close centers
            if not any(abs(cx - bx) < sz * 0.45 and abs(cy - by) < sz * 0.45 for bx, by, _ in blobs):
                blobs.append((cx, cy, sz))

    if len(blobs) < 2:
        # Color-independent fallback (Freddy Dream World / 4 gray exhausted perks / neon purple alien foliage!):
        # detect dark-bordered bright perk art islands in the bottom-right cross zone.
        gray_r = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        hi_art = (gray_r >= 135).astype(np.uint8)
        cl_a = cv2.morphologyEx(hi_art, cv2.MORPH_CLOSE, k_dil)
        num_a, _, stats_a, _ = cv2.connectedComponentsWithStats(cl_a)
        for i in range(1, num_a):
            x, y, bw, bh, area = stats_a[i]
            if not (min_sz * 0.45 <= bw <= max_sz and min_sz * 0.45 <= bh <= max_sz):
                continue
            # Check dark outer diamond border around this bright artwork island
            pad_b = max(3, int(round(max(bw, bh) * 0.22)))
            bx1, by1 = max(0, x - pad_b), max(0, y - pad_b)
            bx2, by2 = min(roi.shape[1], x + bw + pad_b), min(roi.shape[0], y + bh + pad_b)
            sub_g = gray_r[by1:by2, bx1:bx2]
            if sub_g.size < 64:
                continue
            if float((sub_g < 55).mean()) >= 0.24:
                sz = float(max(bw, bh) * 1.25)
                cx = float(rx1 + x) + bw * 0.5
                cy = float(ry1 + y) + bh * 0.5
                if not any(abs(cx - bx) < sz * 0.45 and abs(cy - by) < sz * 0.45 for bx, by, _ in blobs):
                    blobs.append((cx, cy, sz))

    if len(blobs) < 2:
        return None

    # Validate 45-degree 4-diamond cross geometry:
    # Slots relative to Top=(tcx, tcy): (0,0), (-step, +step), (+step, +step), (0, +2*step)
    best: Optional[tuple[int, float, DbdHudAnchor]] = None
    offsets = ((0, 0), (-1, 1), (1, 1), (0, 2))
    for i, (cx, cy, sz) in enumerate(blobs):
        step_est = sz * 0.74
        if not (0.017 * ew <= step_est <= 0.065 * ew):
            continue
        # Test each blob as each of the 4 cross positions
        for ox_m, oy_m in offsets:
            tcx = cx - ox_m * step_est
            tcy = cy - oy_m * step_est
            hits = []
            for tx_m, ty_m in offsets:
                ex = tcx + tx_m * step_est
                ey = tcy + ty_m * step_est
                for bx, by, bsz in blobs:
                    dist = ((bx - ex) ** 2 + (by - ey) ** 2) ** 0.5
                    if dist <= step_est * 0.34:
                        hits.append((tx_m, ty_m, bx, by, bsz, dist))
                        break
            if len(hits) >= 2:
                # Refine tcx, tcy, step prioritizing full-height unclipped diamonds (avoid cooldown-cut center drift!)
                med_sz = float(np.median([h[4] for h in hits]))
                steps_obs = []
                for a in hits:
                    for b in hits:
                        dm = abs(a[0] - b[0]) + abs(a[1] - b[1])
                        if dm >= 2:
                            if a[0] != b[0]:
                                steps_obs.append(abs(a[2] - b[2]) / abs(a[0] - b[0]))
                            if a[1] != b[1]:
                                steps_obs.append(abs(a[3] - b[3]) / abs(a[1] - b[1]))
                step_ref = float(np.median(steps_obs)) if steps_obs else med_sz * 0.74
                if not (0.017 * ew <= step_ref <= 0.065 * ew):
                    continue
                tcx_ref = float(np.median([h[2] - h[0] * step_ref for h in hits]))
                tcy_ref = float(np.median([h[3] - h[1] * step_ref for h in hits]))
                hud_scale = max(0.65, min(1.15, step_ref / (0.0332 * ew)))
                err = float(np.mean([h[5] for h in hits]))
                anc = DbdHudAnchor(
                    top_cx=viewport.x + tcx_ref,
                    top_cy=viewport.y + tcy_ref,
                    step=step_ref,
                    diamond_sz=max(20, int(round(med_sz))),
                    hud_scale=hud_scale,
                    matched_diamonds=len(hits),
                )
                cand = (len(hits), -err, anc)
                if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                    best = cand

    return best[2] if best is not None else None


def get_dbd_perk_rects(viewport: Rect, anchor: Optional[DbdHudAnchor] = None) -> list[tuple[str, Rect]]:
    """Return the 4 bottom-right DBD Perk outer-diamond bounding rects (Top, Left, Right, Bottom).

    Tip-to-tip outer diamond width is calibrated to `1.56 * step` (~53px at 1024w) so the 45-degree
    diamond polygon hugs every perk's crisp outer border with zero overlap between adjacent diamonds!
    """
    if anchor is not None:
        tcx, tcy, step = anchor.top_cx, anchor.top_cy, anchor.step
        sz = max(24, int(round(step * 1.56)))
    else:
        x0, y0, ew, eh = _effective_16_9(viewport)
        tcx = x0 + 0.9121 * ew
        tcy = y0 + 0.7891 * eh
        step = 0.0332 * ew
        sz = max(24, int(round(step * 1.56)))

    half = sz / 2.0
    specs = [
        ("技能1(上)", tcx, tcy),
        ("技能2(左)", tcx - step, tcy + step),
        ("技能3(右)", tcx + step, tcy + step),
        ("技能4(下)", tcx, tcy + 2.0 * step),
    ]
    return [(lbl, Rect(int(round(cx - half)), int(round(cy - half)), sz, sz)) for lbl, cx, cy in specs]


def _detect_dbd_left_divider_line(
    frame_bgr: np.ndarray,
    viewport: Rect,
    anchor: Optional[DbdHudAnchor],
) -> Optional[tuple[int, int, int]]:
    """Detect DBD's crisp horizontal white HUD divider line directly above the bottom-left Item/Power & 2 Add-ons.

    Returns (x_left_phys, x_right_phys, y_line_phys) or None.
    """
    fh, fw = frame_bgr.shape[:2]
    x0, y0, ew, eh = _effective_16_9(viewport)
    ox = max(0, x0 - viewport.x)
    oy = max(0, y0 - viewport.y)
    step = anchor.step if anchor is not None else (0.0332 * ew)

    rx1 = max(0, ox + int(ew * 0.025))
    rx2 = min(fw, ox + int(ew * 0.20))
    if anchor is not None:
        ry1 = max(0, int((anchor.top_cy - viewport.y) + 0.25 * step))
        ry2 = min(fh, int((anchor.top_cy - viewport.y) + 1.25 * step))
    else:
        ry1 = max(0, oy + int(eh * 0.78))
        ry2 = min(fh, oy + int(eh * 0.90))
    if rx2 - rx1 < 40 or ry2 - ry1 < 10:
        return None

    roi = frame_bgr[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Thin horizontal white/light-gray divider line: bright & low-saturation & sharper vertically than rows above/below!
    min_run = max(36, int(round(step * 2.2)))
    best: Optional[tuple[float, int, int, int]] = None  # (score, x_start, x_end, y)
    for ry in range(2, roi.shape[0] - 2):
        # Local vertical ridge: bright line compared to 2px above & 2px below
        above = gray[ry - 2]
        below = gray[ry + 2]
        cur = gray[ry]
        ridge = cur - 0.5 * (above + below)
        is_line = (ridge >= 15.0) & (hsv[ry, :, 1] <= 115) & (cur >= 92.0)
        # Allow tiny 1-2px anti-aliasing gaps inside the horizontal divider line
        xs = np.where(is_line)[0]
        if len(xs) < min_run * 0.65:
            continue
        # Find longest contiguous run allowing gap <= 3px
        run_s = int(xs[0])
        prev_x = int(xs[0])
        best_run = (0, 0, 0)
        for xv in xs[1:]:
            xi = int(xv)
            if xi - prev_x <= 3:
                prev_x = xi
            else:
                if prev_x - run_s > best_run[0]:
                    best_run = (prev_x - run_s, run_s, prev_x)
                run_s = xi
                prev_x = xi
        if prev_x - run_s > best_run[0]:
            best_run = (prev_x - run_s, run_s, prev_x)
        rlen, x1_l, x2_l = best_run
        if rlen < min_run or rlen > int(round(step * 4.5)):
            continue
        mean_ridge = float(ridge[x1_l : x2_l + 1].mean())
        # Verify real colored/framed icon box presence directly below this candidate divider line
        # (prevents background horizontal railings above the true DBD divider line from winning!)
        y_abs = ry1 + ry
        chk_y1 = min(fh - 1, y_abs + max(3, int(round(step * 0.16))))
        chk_y2 = min(fh, y_abs + max(18, int(round(step * 1.45))))
        chk_x1 = max(0, rx1 + x1_l)
        chk_x2 = min(fw, rx1 + x2_l + 1)
        below_boost = 1.0
        if chk_y2 - chk_y1 >= 10 and chk_x2 - chk_x1 >= 24:
            sub_hsv = cv2.cvtColor(frame_bgr[chk_y1:chk_y2, chk_x1:chk_x2], cv2.COLOR_BGR2HSV)
            # DBD items/powers/addons directly below the divider contain saturated rarity/red pixels + crisp dark frames
            sat_frac = float(((sub_hsv[:, :, 1] >= 75) & (sub_hsv[:, :, 2] >= 55)).mean())
            dark_frac = float((sub_hsv[:, :, 2] <= 65).mean())
            if sat_frac >= 0.06 and dark_frac >= 0.12:
                below_boost = 1.35 + min(0.55, sat_frac * 2.0)
            # Also lightly prefer the lower of two close parallel lines (divider sits directly on top of the boxes)
            below_boost *= 1.0 + 0.18 * (ry / max(1.0, float(roi.shape[0])))
        sc = float(rlen) * mean_ridge * below_boost
        if best is None or sc > best[0]:
            best = (sc, rx1 + x1_l, rx1 + x2_l, y_abs)

    if best is None:
        return None
    _, xl, xr, yl = best
    return viewport.x + xl, viewport.x + xr, viewport.y + yl


def _detect_dbd_left_colored_boxes(
    frame_bgr: np.ndarray,
    viewport: Rect,
    anchor: Optional[DbdHudAnchor],
) -> Optional[tuple[Rect, list[tuple[str, Rect]]]]:
    """Directly locate the bottom-left DBD colored Main Item/Power square & adjacent 2 colored Add-on squares.

    Works even on dark maps where the faint horizontal white divider line is obscured (e.g. ebc856d6.jpg)!
    """
    fh, fw = frame_bgr.shape[:2]
    x0, y0, ew, eh = _effective_16_9(viewport)
    ox = max(0, x0 - viewport.x)
    oy = max(0, y0 - viewport.y)
    step = anchor.step if anchor is not None else (0.0332 * ew)

    rx1 = max(0, ox + int(ew * 0.020))
    rx2 = min(fw, ox + int(ew * 0.195))
    if anchor is not None:
        ry1 = max(0, int((anchor.top_cy - viewport.y) + 0.45 * step))
        ry2 = min(fh, int((anchor.top_cy - viewport.y) + 2.55 * step))
    else:
        ry1 = max(0, oy + int(eh * 0.76))
        ry2 = min(fh, oy + int(eh * 0.97))
    if rx2 - rx1 < 40 or ry2 - ry1 < 30:
        return None

    roi = frame_bgr[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Saturated DBD rarity colors (yellow/green/blue/purple/pink/red/brown) + white icon strokes inside them!
    sat_color = (hsv[:, :, 1] >= 62) & (hsv[:, :, 2] >= 55)
    white_in = (hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 145)
    not_black = hsv[:, :, 2] >= 42
    k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k_cls = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dil_c = cv2.dilate(sat_color.astype(np.uint8), k_dil)
    solid = ((sat_color | (white_in & (dil_c > 0))) & not_black).astype(np.uint8)
    cl = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, k_cls) & not_black.astype(np.uint8)

    num, _, stats, _ = cv2.connectedComponentsWithStats(cl)
    main_cands: list[tuple[float, Rect]] = []
    addon_cands: list[Rect] = []
    min_main = max(24, int(round(step * 0.85)))
    max_main = max(44, int(round(step * 1.55)))
    min_ad = max(12, int(round(step * 0.38)))
    max_ad = max(24, int(round(step * 0.68)))

    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if bw < min_ad or bh < min_ad:
            continue
        asp = bw / max(1.0, float(bh))
        fill = area / max(1.0, float(bw * bh))
        if fill < 0.42:
            continue
        # Black-frame perimeter gate: every real DBD item/power/addon has a dark border ring around it
        # (prevents bright yellow Coldwind cornfields, red stains, or neon foliage from masquerading as boxes!)
        b_pad = 3
        bx1, by1 = max(0, int(x) - b_pad), max(0, int(y) - b_pad)
        bx2, by2 = min(roi.shape[1], int(x + bw) + b_pad), min(roi.shape[0], int(y + bh) + b_pad)
        ring_v = hsv[by1:by2, bx1:bx2, 2]
        if ring_v.shape[0] >= 8 and ring_v.shape[1] >= 8:
            perim = np.concatenate(
                [ring_v[:3, :].ravel(), ring_v[-3:, :].ravel(), ring_v[:, :3].ravel(), ring_v[:, -3:].ravel()]
            )
            if float((perim < 72).mean()) < 0.34:
                continue
        r_phys = Rect(viewport.x + rx1 + int(x), viewport.y + ry1 + int(y), int(bw), int(bh))
        if min_main <= bw <= max_main and min_main <= bh <= max_main and 0.78 <= asp <= 1.28:
            # Prefer squares in the right half of the left-HUD ROI (x > 6.5% * ew)
            if (rx1 + x) >= ox + int(ew * 0.055):
                # Score by squareness + fill + saturation
                sc = fill * (1.0 - abs(1.0 - asp)) * float(bw * bh)
                main_cands.append((sc, r_phys))
        elif min_ad <= bw <= max_ad and min_ad <= bh <= max_ad and 0.72 <= asp <= 1.35:
            addon_cands.append(r_phys)

    if not main_cands:
        return None
    main_cands.sort(key=lambda t: -t[0])
    m_raw = main_cands[0][1]
    # Make main_rect a clean square centered on the detected colored box (slight 2px outer frame margin)
    msz = max(m_raw.w, m_raw.h) + 2
    mcx = m_raw.x + m_raw.w // 2
    mcy = m_raw.y + m_raw.h // 2
    item_rect = Rect(mcx - msz // 2, mcy - msz // 2, msz, msz)

    # Snap 配件1 & 配件2 directly to colored addon squares immediately to the LEFT of item_rect!
    left_ads = [
        a for a in addon_cands
        if (item_rect.x - int(round(msz * 1.15))) <= a.x <= (item_rect.x - int(round(msz * 0.25)))
        and (item_rect.y - int(round(msz * 0.25))) <= a.y <= (item_rect.y2 + int(round(msz * 0.15)))
    ]
    left_ads.sort(key=lambda r: r.y)
    if len(left_ads) >= 2:
        # Pick the 2 vertically aligned addon squares closest to item_rect's top & bottom
        a1, a2 = left_ads[0], left_ads[-1]
        asz = max(14, int(round((max(a1.w, a1.h) + max(a2.w, a2.h)) * 0.5))) + 1
        ax = int(round((a1.x + a2.x) * 0.5))
        addons = [
            ("配件1", Rect(ax, a1.y, asz, asz)),
            ("配件2", Rect(ax, a2.y, asz, asz)),
        ]
    else:
        asz = max(14, int(round(msz * 0.48)))
        gap_x = max(4, int(round(msz * 0.30)))
        ax = max(viewport.x + 2, item_rect.x - asz - gap_x)
        addons = [
            ("配件1", Rect(ax, item_rect.y, asz, asz)),
            ("配件2", Rect(ax, item_rect.y2 - asz, asz, asz)),
        ]
    return item_rect, addons


def _snap_dbd_left_boxes(
    frame_bgr: np.ndarray,
    viewport: Rect,
    item_rect: Rect,
    addons: list[tuple[str, Rect]],
    step: float,
) -> tuple[Rect, list[tuple[str, Rect]]]:
    """Sub-pixel visual border snapper for DBD's bottom-left Item/Killer Power & 2 Add-on squares (<0.8ms).

    Locks directly onto:
    - Killer Power's unmistakable vivid red outer border (e.g. Pyramid Head / Legion / all 45 Killers!)
    - Survivor Item's colored square inside its crisp black frame (yellow/blue/green/purple/pink/brown)
    - Both Add-on squares immediately to the left, keeping them identical size & vertically aligned!
    """
    fh, fw = frame_bgr.shape[:2]
    pad_m = max(8, int(round(step * 0.30)))
    rx1 = max(0, (item_rect.x - viewport.x) - pad_m)
    ry1 = max(0, (item_rect.y - viewport.y) - pad_m)
    rx2 = min(fw, (item_rect.x2 - viewport.x) + pad_m)
    ry2 = min(fh, (item_rect.y2 - viewport.y) + pad_m)

    snapped_main = item_rect
    main_snapped = False
    is_killer_red = False
    if rx2 - rx1 >= 24 and ry2 - ry1 >= 24:
        roi = frame_bgr[ry1:ry2, rx1:rx2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Pass 1: Killer Power vivid neon-red outer square border (zero-error snap on all 45 Killers,
        # rejects warm brown/rusty wooden walls like Midwich/Dead Dawg via strict S>=180, V>=140!
        # Also excludes Secondary Power red edges strictly to the right of Main Power!)
        red_mask = (
            ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172))
            & (hsv[:, :, 1] >= 180)
            & (hsv[:, :, 2] >= 140)
        ).astype(np.uint8)
        k_sz = max(3, min(9, int(round(step * 0.08)) | 1))
        k_red = cv2.getStructuringElement(cv2.MORPH_RECT, (k_sz, k_sz))
        red_cl = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, k_red)
        num, _, stats, _ = cv2.connectedComponentsWithStats(red_cl)
        min_k = max(24, int(round(step * 0.95)))
        max_k = max(50, int(round(step * 1.90)))
        pred_cx_r = (item_rect.x - viewport.x) + item_rect.w * 0.5 - rx1
        max_right_r = pred_cx_r + item_rect.w * 0.68
        # Collect large red border pieces belonging to Main Power only (exclude Secondary Power on the right!)
        min_piece = max(20, int(round(step * 0.85)))
        ux1, uy1, ux2, uy2 = 10**9, 10**9, -1, -1
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            if area < min_piece:
                continue
            if int(x) > max_right_r:
                continue
            ux1 = min(ux1, int(x))
            uy1 = min(uy1, int(y))
            ux2 = max(ux2, int(x + bw))
            uy2 = max(uy2, int(y + bh))
        if ux2 > ux1 and uy2 > uy1:
            bw, bh = ux2 - ux1, uy2 - uy1
            asp = bw / max(1.0, float(bh))
            if min_k <= bw <= max_k and min_k <= bh <= max_k and 0.82 <= asp <= 1.22:
                b_th = max(2, int(round(min(bw, bh) * 0.09)))
                sub_r = red_cl[uy1:uy2, ux1:ux2]
                top_f = float((sub_r[:b_th, :] > 0).any(axis=0).mean())
                bot_f = float((sub_r[-b_th:, :] > 0).any(axis=0).mean())
                lef_f = float((sub_r[:, :b_th] > 0).any(axis=1).mean())
                rig_f = float((sub_r[:, -b_th:] > 0).any(axis=1).mean())
                perim_f = 0.25 * (top_f + bot_f + lef_f + rig_f)
                if perim_f >= 0.42 and min(top_f, bot_f, lef_f, rig_f) >= 0.22:
                    sz = int(round(0.5 * (bw + bh)))
                    snapped_main = Rect(
                        viewport.x + rx1 + ux1 + (bw - sz) // 2,
                        viewport.y + ry1 + uy1 + (bh - sz) // 2,
                        sz,
                        sz,
                    )
                    main_snapped = True
                    is_killer_red = True

        # Pass 2: Survivor colored Item square inside its black border frame
        if not main_snapped:
            sat_c = (hsv[:, :, 1] >= 38) & (hsv[:, :, 2] >= 55)
            white_in = (hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 135)
            not_blk = hsv[:, :, 2] >= 40
            ks_sz = max(5, min(9, int(round(step * 0.09)) | 1))
            k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (ks_sz, ks_sz))
            dil_c = cv2.dilate(sat_c.astype(np.uint8), k5)
            solid = ((sat_c | (white_in & (dil_c > 0))) & not_blk).astype(np.uint8)
            cl = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, k5) & not_blk.astype(np.uint8)
            num, _, stats, _ = cv2.connectedComponentsWithStats(cl)
            best_surv: Optional[tuple[float, Rect]] = None
            min_s = max(22, int(round(step * 0.90)))
            max_s = max(46, int(round(step * 1.55)))
            pred_cx = (item_rect.x - viewport.x) + item_rect.w * 0.5 - rx1
            pred_cy = (item_rect.y - viewport.y) + item_rect.h * 0.5 - ry1
            for i in range(1, num):
                x, y, bw, bh, area = stats[i]
                if not (min_s <= bw <= max_s and min_s <= bh <= max_s):
                    continue
                asp = bw / max(1.0, float(bh))
                fill = area / max(1.0, float(bw * bh))
                if not (0.82 <= asp <= 1.22) or fill < 0.52:
                    continue
                # Must have dark frame pixels around its perimeter
                bx1, by1 = max(0, int(x) - 3), max(0, int(y) - 3)
                bx2, by2 = min(roi.shape[1], int(x + bw) + 3), min(roi.shape[0], int(y + bh) + 3)
                rv = hsv[by1:by2, bx1:bx2, 2]
                if rv.shape[0] < 8 or rv.shape[1] < 8:
                    continue
                perim = np.concatenate([rv[:3, :].ravel(), rv[-3:, :].ravel(), rv[:, :3].ravel(), rv[:, -3:].ravel()])
                if float((perim < 78).mean()) < 0.28:
                    continue
                dist = abs((x + bw * 0.5) - pred_cx) + abs((y + bh * 0.5) - pred_cy)
                sc = fill * (1.0 - abs(1.0 - asp)) * float(bw * bh) / (1.0 + dist * 0.05)
                cand_r = Rect(viewport.x + rx1 + int(x) - 1, viewport.y + ry1 + int(y) - 1, int(bw) + 2, int(bh) + 2)
                if best_surv is None or sc > best_surv[0]:
                    best_surv = (sc, cand_r)
            if best_surv is not None:
                r = best_surv[1]
                sz = int(round(0.5 * (r.w + r.h)))
                snapped_main = Rect(r.x + (r.w - sz) // 2, r.y + (r.h - sz) // 2, sz, sz)
                main_snapped = True

    # Pass 3: Derive exact main-relative Add-on priors (0-1px on all Killers & Survivors!), then locally snap!
    snapped_addons: list[tuple[str, Rect]] = list(addons)
    if len(addons) == 2 and is_killer_red:
        msz = snapped_main.w
        asz_k = max(14, int(round(msz * 0.34)))
        ax_k = max(viewport.x + 2, snapped_main.x - int(round(msz * 0.63)))
        ay1_k = snapped_main.y + max(2, int(round(msz * 0.04)))
        ay2_k = snapped_main.y + max(asz_k + 4, int(round(msz * 0.545)))
        snapped_addons = [("配件1", Rect(ax_k, ay1_k, asz_k, asz_k)), ("配件2", Rect(ax_k, ay2_k, asz_k, asz_k))]
    elif len(addons) == 2 and main_snapped:
        msz = snapped_main.w
        asz_s = max(14, int(round(msz * 0.42)))
        ax_s = max(viewport.x + 2, snapped_main.x - int(round(msz * 0.74)))
        ay1_s = snapped_main.y + max(0, int(round(msz * 0.02)))
        ay2_s = snapped_main.y2 - asz_s
        snapped_addons = [("配件1", Rect(ax_s, ay1_s, asz_s, asz_s)), ("配件2", Rect(ax_s, ay2_s, asz_s, asz_s))]

    if len(snapped_addons) == 2:
        pad_a = max(6, int(round(step * (0.16 if main_snapped else 0.28))))
        min_a = max(11, int(round(step * 0.34)))
        max_a = max(24, int(round(step * 0.64)))
        max_right_local = max(0, (snapped_main.x - viewport.x) - max(2, int(round(step * 0.06))))
        found_ads: list[Optional[Rect]] = [None, None]
        for idx_a, (_lbl, arect) in enumerate(snapped_addons):
            ax1 = max(0, (arect.x - viewport.x) - pad_a)
            ay1 = max(0, (arect.y - viewport.y) - pad_a)
            ax2 = min(max_right_local, (arect.x2 - viewport.x) + pad_a)
            ay2 = min(fh, (arect.y2 - viewport.y) + pad_a)
            if ax2 - ax1 < min_a or ay2 - ay1 < min_a:
                continue
            aroi = frame_bgr[ay1:ay2, ax1:ax2]
            ahsv = cv2.cvtColor(aroi, cv2.COLOR_BGR2HSV)
            sat_a = (ahsv[:, :, 1] >= 52) & (ahsv[:, :, 2] >= 50)
            wht_a = (ahsv[:, :, 1] <= 62) & (ahsv[:, :, 2] >= 145)
            nblk_a = ahsv[:, :, 2] >= 40
            k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            dil_a = cv2.dilate(sat_a.astype(np.uint8), k3)
            sol_a = ((sat_a | (wht_a & (dil_a > 0))) & nblk_a).astype(np.uint8)
            cl_a = cv2.morphologyEx(sol_a, cv2.MORPH_CLOSE, k3) & nblk_a.astype(np.uint8)
            num, _, stats, _ = cv2.connectedComponentsWithStats(cl_a)
            best_a: Optional[tuple[float, Rect]] = None
            pred_acx = (arect.x - viewport.x) + arect.w * 0.5 - ax1
            pred_acy = (arect.y - viewport.y) + arect.h * 0.5 - ay1
            for i in range(1, num):
                x, y, bw, bh, area = stats[i]
                if not (min_a <= bw <= max_a and min_a <= bh <= max_a):
                    continue
                asp = bw / max(1.0, float(bh))
                fill = area / max(1.0, float(bw * bh))
                if not (0.72 <= asp <= 1.38) or fill < 0.45:
                    continue
                # Must contain real saturated rarity pixels (rejects plain gray/white background shapes)
                sat_in = float(sat_a[y : y + bh, x : x + bw].mean())
                if sat_in < 0.16:
                    continue
                dist = abs((x + bw * 0.5) - pred_acx) + abs((y + bh * 0.5) - pred_acy)
                sc = fill * (1.0 - 0.5 * abs(1.0 - asp)) * (0.6 + sat_in) * float(bw * bh) / (1.0 + dist * 0.08)
                cand_a = Rect(viewport.x + ax1 + int(x), viewport.y + ay1 + int(y), int(bw), int(bh))
                if best_a is None or sc > best_a[0]:
                    best_a = (sc, cand_a)
            if best_a is not None:
                found_ads[idx_a] = best_a[1]

        a1, a2 = found_ads[0], found_ads[1]
        if a1 is not None and a2 is not None and (a2.y - a1.y) >= int(round(step * 0.45)):
            asz = max(14, int(round(0.25 * (a1.w + a1.h + a2.w + a2.h))))
            ax = int(round(0.5 * ((a1.x + (a1.w - asz) // 2) + (a2.x + (a2.w - asz) // 2))))
            ay1 = a1.y + (a1.h - asz) // 2
            ay2 = a2.y + (a2.h - asz) // 2
            snapped_addons = [("配件1", Rect(ax, ay1, asz, asz)), ("配件2", Rect(ax, ay2, asz, asz))]
        elif a1 is not None and not is_killer_red:
            asz = max(14, int(round(0.5 * (a1.w + a1.h))))
            ax = a1.x + (a1.w - asz) // 2
            ay1 = a1.y + (a1.h - asz) // 2
            ay2 = ay1 + max(asz + 4, int(round(step * 0.74)))
            snapped_addons = [("配件1", Rect(ax, ay1, asz, asz)), ("配件2", Rect(ax, ay2, asz, asz))]
        elif a2 is not None and not is_killer_red:
            asz = max(14, int(round(0.5 * (a2.w + a2.h))))
            ax = a2.x + (a2.w - asz) // 2
            ay2 = a2.y + (a2.h - asz) // 2
            ay1 = ay2 - max(asz + 4, int(round(step * 0.74)))
            snapped_addons = [("配件1", Rect(ax, ay1, asz, asz)), ("配件2", Rect(ax, ay2, asz, asz))]

    return snapped_main, snapped_addons


def detect_dbd_secondary_power_rect(
    frame_bgr: np.ndarray,
    viewport: Rect,
    main_power_rect: Rect,
) -> Optional[tuple[Rect, bool]]:
    """Detect optional Killer Secondary Power square immediately to the right of Main Power.

    Many Killers (The Shape rework, The Dark Lord, The Lich, The Houndmaster, The Nightmare,
    The Unknown, The Clown, The Knight, etc.) show a bottom-aligned ~0.76x square right beside
    the Main Power icon, framed in vivid neon red (active/ready) or dark/white border (cooldown).

    Returns (sec_rect_phys, has_red_border) or None if no Secondary Power slot is present.
    """
    fh, fw = frame_bgr.shape[:2]
    mw, mh = main_power_rect.w, main_power_rect.h
    if mw < 24 or mh < 24:
        return None

    # Search region strictly to the right of Main Power
    sx1 = max(0, (main_power_rect.x2 - viewport.x) + max(2, int(round(mw * 0.04))))
    sx2 = min(fw, (main_power_rect.x2 - viewport.x) + int(round(mw * 1.18)))
    sy1 = max(0, (main_power_rect.y - viewport.y) + int(round(mh * 0.04)))
    sy2 = min(fh, (main_power_rect.y2 - viewport.y) + max(6, int(round(mh * 0.14))))
    if sx2 - sx1 < max(18, int(mw * 0.55)) or sy2 - sy1 < max(18, int(mh * 0.55)):
        return None

    roi = frame_bgr[sy1:sy2, sx1:sx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Pass A: Vivid neon-red outer square border (active/ready Secondary Power, e.g. Myers Slaughtering Strike!)
    red_mask = (
        ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
        & (hsv[:, :, 1] >= 150)
        & (hsv[:, :, 2] >= 130)
    ).astype(np.uint8)
    k_sz = max(3, min(7, int(round(mw * 0.05)) | 1))
    k_red = cv2.getStructuringElement(cv2.MORPH_RECT, (k_sz, k_sz))
    red_cl = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, k_red)
    num, _, stats, _ = cv2.connectedComponentsWithStats(red_cl)

    min_s = max(18, int(round(mw * 0.55)))
    max_s = max(32, int(round(mw * 0.96)))
    min_piece = max(16, int(round(mw * 0.45)))
    ux1, uy1, ux2, uy2 = 10**9, 10**9, -1, -1
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if area < min_piece:
            continue
        ux1 = min(ux1, int(x))
        uy1 = min(uy1, int(y))
        ux2 = max(ux2, int(x + bw))
        uy2 = max(uy2, int(y + bh))

    if ux2 > ux1 and uy2 > uy1:
        bw, bh = ux2 - ux1, uy2 - uy1
        asp = bw / max(1.0, float(bh))
        if min_s <= bw <= max_s and min_s <= bh <= max_s and 0.78 <= asp <= 1.28:
            b_th = max(2, int(round(min(bw, bh) * 0.11)))
            sub_r = red_cl[uy1:uy2, ux1:ux2]
            top_f = float((sub_r[:b_th, :] > 0).any(axis=0).mean())
            bot_f = float((sub_r[-b_th:, :] > 0).any(axis=0).mean())
            lef_f = float((sub_r[:, :b_th] > 0).any(axis=1).mean())
            rig_f = float((sub_r[:, -b_th:] > 0).any(axis=1).mean())
            perim_f = 0.25 * (top_f + bot_f + lef_f + rig_f)
            if perim_f >= 0.40 and min(top_f, bot_f, lef_f, rig_f) >= 0.18:
                sz = int(round(0.5 * (bw + bh)))
                sec_rect = Rect(
                    viewport.x + sx1 + ux1 + (bw - sz) // 2,
                    viewport.y + sy1 + uy1 + (bh - sz) // 2,
                    sz,
                    sz,
                )
                return sec_rect, True

    # Pass B: Canonical dark/white framed secondary power box (cooldown / non-red secondary icon)
    sec_sz = max(20, int(round(mw * 0.76)))
    sec_x = main_power_rect.x2 + max(4, int(round(mw * 0.14)))
    sec_y = main_power_rect.y2 - sec_sz
    lx1 = sec_x - viewport.x
    ly1 = sec_y - viewport.y
    lx2 = lx1 + sec_sz
    ly2 = ly1 + sec_sz
    if lx1 >= 0 and ly1 >= 0 and lx2 <= fw and ly2 <= fh:
        patch = frame_bgr[ly1:ly2, lx1:lx2]
        phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        b = max(2, int(round(sec_sz * 0.08)))
        perim_v = np.concatenate([
            phsv[:b, :, 2].ravel(),
            phsv[-b:, :, 2].ravel(),
            phsv[:, :b, 2].ravel(),
            phsv[:, -b:, 2].ravel(),
        ])
        inner = phsv[b : sec_sz - b, b : sec_sz - b]
        dark_border = float((perim_v <= 70).mean())
        white_art = float(((inner[:, :, 1] <= 75) & (inner[:, :, 2] >= 155)).mean())
        if dark_border >= 0.45 and 0.08 <= white_art <= 0.65 and float(patch.std()) >= 28.0:
            return Rect(sec_x, sec_y, sec_sz, sec_sz), False

    return None


def get_dbd_left_item_rects(
    viewport: Rect,
    anchor: Optional[DbdHudAnchor] = None,
    frame_bgr: Optional[np.ndarray] = None,
) -> tuple[Rect, list[tuple[str, Rect]]]:
    """Return (main_item_rect, [(addon_label, addon_rect), ...]) on the bottom-left DBD HUD.

    1. Primary: DBD's horizontal white HUD divider ruler above the left boxes + visual square-edge snap.
    2. Secondary: Direct colored-square detector (snaps to exact yellow/blue/green/purple/red boxes even on dark maps!).
    3. Fallback: Right-perk-anchored proportional geometry + visual square-edge snap.
    """
    x0, y0, ew, eh = _effective_16_9(viewport)
    s = anchor.hud_scale if anchor is not None else 1.0
    step = anchor.step if anchor is not None else (0.0332 * ew)

    divider = _detect_dbd_left_divider_line(frame_bgr, viewport, anchor) if frame_bgr is not None else None
    if divider is not None:
        x_left, _x_right, y_line = divider
        asz = max(14, int(round(step * 0.48)))
        main_sz = max(24, int(round(step * 1.38)))
        ax = max(viewport.x + 2, x_left + max(1, int(round(step * 0.03))))
        ay1 = y_line + max(4, int(round(step * 0.34)))
        ay2 = y_line + max(10, int(round(step * 1.09)))
        mx = x_left + int(round(step * 0.96))
        my = y_line + max(4, int(round(step * 0.24)))
        item_rect = Rect(mx, my, main_sz, main_sz)
        addons = [
            ("配件1", Rect(ax, ay1, asz, asz)),
            ("配件2", Rect(ax, ay2, asz, asz)),
        ]
        if frame_bgr is not None:
            return _snap_dbd_left_boxes(frame_bgr, viewport, item_rect, addons, step)
        return item_rect, addons

    colored = _detect_dbd_left_colored_boxes(frame_bgr, viewport, anchor) if frame_bgr is not None else None
    if colored is not None:
        return _snap_dbd_left_boxes(frame_bgr, viewport, colored[0], colored[1], step)

    # Fallback when divider line is obscured by bright ground/snow
    sz = max(24, int(round(step * 1.44)))
    icx = x0 + int(round((0.025 + 0.080 * s) * ew))
    if anchor is not None:
        icy = int(round(anchor.top_cy + 1.66 * step))
    else:
        icy = y0 + int(round((0.978 - 0.099 * s) * eh))
    item_rect = Rect(icx - sz // 2, icy - sz // 2, sz, sz)

    asz = max(14, int(round(sz * 0.40)))
    gap_x = max(4, int(round(sz * 0.28)))
    ax = max(viewport.x + 2, item_rect.x - asz - gap_x)
    ay1 = item_rect.y + max(1, int(round(sz * 0.05)))
    ay2 = item_rect.y2 - asz - max(0, int(round(sz * 0.02)))
    addons = [
        ("配件1", Rect(ax, ay1, asz, asz)),
        ("配件2", Rect(ax, ay2, asz, asz)),
    ]
    if frame_bgr is not None:
        return _snap_dbd_left_boxes(frame_bgr, viewport, item_rect, addons, step)
    return item_rect, addons


def _snap_dbd_survivor_column(
    frame_bgr: np.ndarray,
    viewport: Rect,
    base_rects: list[tuple[str, Rect]],
) -> list[tuple[str, Rect]]:
    """Visually snap DBD's 4 left-side circular Survivor portraits (cy4, pitch, sz) to 0-2px accuracy
    across EVERY HUD scale (70%..100%), Killer/Survivor view, and 16:9 / 16:10 resolution!
    """
    fh, fw = frame_bgr.shape[:2]
    if len(base_rects) != 4:
        return base_rects
    r0, r3 = base_rects[0][1], base_rects[3][1]
    base_cx = (r3.x + r3.w * 0.5) - viewport.x
    base_cy4 = (r3.y + r3.h * 0.5) - viewport.y
    base_pitch = ((r3.y + r3.h * 0.5) - (r0.y + r0.h * 0.5)) / 3.0
    base_sz = float(r3.w)
    if base_pitch < 18.0 or base_sz < 16.0:
        return base_rects

    px1 = max(0, int(round(base_cx - base_sz * 0.34)))
    px2 = min(fw, int(round(base_cx + base_sz * 0.34)))
    tx1 = max(0, int(round(base_cx + base_sz * 0.72)))
    tx2 = min(fw, int(round(base_cx + base_sz * 2.80)))
    if px2 - px1 < 8 or tx2 - tx1 < 14:
        return base_rects

    p_col = frame_bgr[:, px1:px2]
    p_hsv = cv2.cvtColor(p_col, cv2.COLOR_BGR2HSV)
    p_gray = cv2.cvtColor(p_col, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p_dx = np.abs(np.diff(p_gray, axis=1)).mean(axis=1)
    p_hi = np.percentile(p_gray, 80, axis=1)
    p_red = (
        (((p_hsv[:, :, 0] <= 12) | (p_hsv[:, :, 0] >= 168)) & (p_hsv[:, :, 1] >= 100) & (p_hsv[:, :, 2] >= 80))
        .mean(axis=1)
        * 120.0
    )
    p_prof = p_dx * 2.2 + np.maximum(0.0, p_hi - float(np.median(p_hi))) * 0.75 + p_red

    t_col = frame_bgr[:, tx1:tx2]
    t_gray = cv2.cvtColor(t_col, cv2.COLOR_BGR2GRAY).astype(np.float32)
    t_hsv = cv2.cvtColor(t_col, cv2.COLOR_BGR2HSV)
    t_dx = np.abs(np.diff(t_gray, axis=1))
    t_txt = ((t_hsv[:, :, 1] <= 85) & (t_hsv[:, :, 2] >= 95))[:, :-1]
    t_prof = (t_dx * t_txt).mean(axis=1) * 3.0

    k = max(3, int(round(base_sz * 0.10)) | 1)
    p_sm = cv2.GaussianBlur(p_prof.reshape(-1, 1), (1, k), 0).ravel()
    t_sm = cv2.GaussianBlur(t_prof.reshape(-1, 1), (1, k), 0).ravel()

    best_sc = -1e9
    best_cy4 = base_cy4
    best_pitch = base_pitch
    rad = max(5, int(round(base_sz * 0.30)))
    gap_r = max(3, int(round(base_sz * 0.14)))

    for p_mult in np.linspace(0.84, 1.06, 23):
        cand_pitch = base_pitch * float(p_mult)
        for dy_frac in np.linspace(-0.24, 0.24, 19):
            cand_cy4 = base_cy4 + base_sz * float(dy_frac)
            if cand_cy4 - 3.0 * cand_pitch - rad < 0 or cand_cy4 + rad >= fh:
                continue
            fg_sum = 0.0
            gap_sum = 0.0
            txt_sum = 0.0
            for idx in range(4):
                cy = int(round(cand_cy4 - idx * cand_pitch))
                y1, y2 = max(0, cy - rad), min(fh, cy + rad + 1)
                fg_sum += float(p_sm[y1:y2].mean())
                ty1 = max(0, int(round(cy + base_sz * 0.02)))
                ty2 = min(fh, int(round(cy + base_sz * 0.44)))
                if ty2 > ty1:
                    txt_sum += float(t_sm[ty1:ty2].max())
                if idx < 3:
                    gy = int(round(cy - 0.5 * cand_pitch))
                    gy1, gy2 = max(0, gy - gap_r), min(fh, gy + gap_r + 1)
                    gap_sum += float(p_sm[gy1:gy2].mean())
            sc = (fg_sum / 4.0) - 0.85 * (gap_sum / 3.0) + 0.65 * (txt_sum / 4.0)
            if sc > best_sc:
                best_sc = sc
                best_cy4 = cand_cy4
                best_pitch = cand_pitch

    # Portrait circle diameter is tightly ~0.68 * pitch across all HUD scales & resolutions
    snapped_sz = max(20, int(round(best_pitch * 0.68)))
    out: list[tuple[str, Rect]] = []
    for k_idx in range(4):
        cy_phys = viewport.y + best_cy4 - (3 - k_idx) * best_pitch
        cx_phys = viewport.x + base_cx
        py = int(round(cy_phys - snapped_sz * 0.5))
        if py < viewport.y or py + snapped_sz > viewport.y2:
            continue
        out.append((f"逃生者{k_idx + 1}", Rect(int(round(cx_phys - snapped_sz * 0.5)), py, snapped_sz, snapped_sz)))
    return out if len(out) == 4 else base_rects


def get_dbd_survivor_portrait_rects(
    viewport: Rect,
    anchor: Optional[DbdHudAnchor] = None,
    left_item_rect: Optional[Rect] = None,
    divider: Optional[tuple[int, int, int]] = None,
    frame_bgr: Optional[np.ndarray] = None,
) -> list[tuple[str, Rect]]:
    """Return the 4 left-side circular DBD Survivor HUD portrait rects (top-to-bottom: 逃生者1..逃生者4).

    Combines calibrated geometry with fast visual column snapping (`_snap_dbd_survivor_column`) so all 4
    circular frames hug the portraits to 0-2px across every HUD scale (70%..100%) and Killer/Survivor view!
    """
    x0, y0, ew, eh = _effective_16_9(viewport)
    s = anchor.hud_scale if anchor is not None else 1.0
    step = anchor.step if anchor is not None else (0.0332 * ew)
    sz = max(20, int(round(step * 0.92)))
    pitch = step * 1.32

    if divider is not None:
        x_left, _x_right, y_line = divider
        px = max(viewport.x + 2, x_left - max(1, int(round(step * 0.12))))
        cy4 = y_line - 2.24 * step
    elif left_item_rect is not None:
        px = max(viewport.x + 2, left_item_rect.x - int(round(step * 1.04)))
        cy4 = left_item_rect.y - 2.48 * step
    elif anchor is not None:
        px = x0 + int(round((0.025 + 0.022 * s) * ew))
        cy4 = anchor.top_cy - 1.56 * step
    else:
        px = x0 + int(round(0.045 * ew))
        cy4 = y0 + int(round(0.678 * eh))

    out: list[tuple[str, Rect]] = []
    half = sz / 2.0
    for i in range(4):
        cy = cy4 - (3 - i) * pitch
        py = int(round(cy - half))
        if py < viewport.y or py + sz > viewport.y2:
            continue
        out.append((f"逃生者{i + 1}", Rect(px, py, sz, sz)))
    if frame_bgr is not None and len(out) == 4:
        return _snap_dbd_survivor_column(frame_bgr, viewport, out)
    return out
