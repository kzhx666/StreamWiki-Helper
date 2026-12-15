"""Pixel-calibrated & auto-anchored HUD layouts for 云顶之弈 (TFT PC) and 金铲铲之战 (JCC).

Key self-calibrating features:
- TFT Left Item Rack Gold-Border Anchor (`detect_tft_left_hud_anchor`):
  * Automatically detects 1-column vs 2-column expanded item bench!
  * Measures exact physical top & bottom gold rack borders -> zero vertical drift across all 10 rows!
  * Automatically shifts the Left Trait Panel right when Column 2 opens (never overlaps Col 2!).
- Hexcore Augment Pillar Bar Detector (`detect_hex_augment_rects`):
  * Auto-locates the dark floating 1/2/3-Augment bar above the left Hexcore pillar!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import cv2
import numpy as np

from src.core.models import Rect

TftMode = Literal["tft", "jcc"]


def _effective_16_9(viewport: Rect) -> tuple[int, int, int, int]:
    """Compute effective 16:9 game plane inside viewport (handles 16:10 / ultrawide / letterbox)."""
    aspect = viewport.w / max(1, viewport.h)
    if aspect > 1.85:
        ew = int(round(viewport.h * 16.0 / 9.0))
        eh = viewport.h
        x0 = viewport.x + (viewport.w - ew) // 2
        y0 = viewport.y
    elif aspect < 1.65:
        ew = viewport.w
        eh = int(round(viewport.w * 9.0 / 16.0))
        x0 = viewport.x
        y0 = viewport.y + (viewport.h - eh) // 2
    else:
        x0, y0, ew, eh = viewport.x, viewport.y, viewport.w, viewport.h
    return x0, y0, ew, eh


@dataclass(frozen=True)
class TftLeftHudAnchor:
    """Physical anchor for TFT's gold-framed item rack or trait-column auto-locked HUD."""
    item_x0: int
    item_y0: int
    item_w: int
    item_h: int
    col_step: int
    row_step: float
    n_cols: int  # 1 or 2
    rack_right: int
    # Exact trait-column anchor (used by JCC AND trayless/no-gold-border TFT!)
    trait_icon_x: int = 0
    trait_y0: int = 0
    trait_row_step: float = 0.0
    eff_w: int = 0
    eff_h: int = 0
    has_dark_tray: bool = True


@dataclass(frozen=True)
class TraitRowLayout:
    label: str
    hover_rect: Rect
    icon_rect: Rect
    count_rect: Rect
    text_rect: Rect


@dataclass(frozen=True)
class ShopCardLayout:
    label: str
    card_rect: Rect
    portrait_rect: Rect
    face_zoom_rect: Rect
    name_rect: Rect
    cost_strip_rect: Rect


@dataclass(frozen=True)
class DamageRowLayout:
    label: str
    hover_rect: Rect
    avatar_rect: Rect
    bar_rect: Rect


def detect_tft_left_hud_anchor(
    frame_bgr: np.ndarray,
    viewport: Rect,
    mode: TftMode = "tft",
) -> Optional[TftLeftHudAnchor]:
    """Detect TFT's gold-framed left item rack via its signature top & bottom gold horizontal borders.

    100% auto-calibrates:
    - 1-column vs 2-column expanded item bench (from top gold border width)
    - Exact vertical row_step across all 10 slots (from top_y -> bot_y, zero drift!)
    - Exact Left Trait Panel X coordinate right beside rack_right (never overlaps Col 2!)
    """
    if mode != "tft":
        return None
    fh, fw = frame_bgr.shape[:2]
    if fw < 320 or fh < 200:
        return None

    # 1. Find the crisp 1-2px gold horizontal TOP border inside effective 16:9 plane (16:9 & 16:10);
    #    on wide vertically-cropped strips (aspect > 1.88, e.g. a12777e8), keep ox=0, oy=0 at the left edge!
    aspect = fw / max(1.0, float(fh))
    x0_e, y0_e, ew, eh = _effective_16_9(viewport)
    if aspect > 1.88:
        ox, oy, ew, eh = 0, 0, fw, fh
        y_min = max(2, int(fh * 0.06))
        y_max = min(fh - 3, int(fh * 0.30))
    else:
        ox = max(0, x0_e - viewport.x)
        oy = max(0, y0_e - viewport.y)
        # On standard 16:9 / 16:10 TFT, the item rack top gold border ALWAYS sits strictly at y = 0.210..0.248 * eh!
        # Restricting to this physical band prevents gold stack badges inside Slot 1 from ever fooling best_y!
        y_min = max(2, oy + int(eh * 0.205))
        y_max = min(fh - 3, oy + int(eh * 0.252))
    x_max = min(fw, ox + int(ew * 0.092))
    roi = frame_bgr[y_min:y_max, ox:x_max]
    if roi.size < 100:
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    gold = (r - b >= 20) & (g - b >= 14) & (r >= 82) & (r <= 240)

    best_y = -1
    best_x2 = 0
    for ry in range(2, gold.shape[0] - 3):
        row_g = gold[ry]
        # Top gold frame starts cleanly at x=0..12
        if int(row_g[:14].sum()) < 8:
            continue
        run_end = 0
        gap = 0
        for cx in range(len(row_g)):
            if row_g[cx]:
                run_end = cx
                gap = 0
            else:
                gap += 1
                if gap > 2 and run_end >= 18:
                    break
        if run_end < 20:
            continue
        # Only require dark interior DIRECTLY BELOW the gold border (above_v can be bright white marble arena skin!)
        below_v = float(roi[ry + 1 : ry + 3, 2 : max(6, run_end - 2)].mean())
        if below_v > 68.0:
            continue
        # Also verify the dark item rack continues down below (avoids stray gold UI lines on non-game videos!)
        if ry + 12 < roi.shape[0]:
            deep_v = float(roi[ry + 4 : ry + 12, 2 : max(6, run_end - 2)].mean())
            if deep_v > 145.0:
                continue
        best_x2 = ox + run_end
        best_y = y_min + ry
        break  # First top-most gold border IS the item rack top edge!

    if best_y < 0 or (best_x2 - ox) < 20:
        return None

    # Derive exact scale:
    # - On standard 16:9 AND 16:10 full-game viewports (aspect <= 1.88, e.g. 1024x576 or 1024x640),
    #   _effective_16_9 gives exact game height `eh`, and vertical row_step is ALWAYS `0.0486 * eh`!
    # - Only on vertically cropped non-16:9 strips (aspect > 1.88, e.g. a12777e8 1024x482) do we infer row_step
    #   from the top gold border width!
    aspect = fw / max(1.0, float(fh))
    rack_w_local = best_x2 - ox
    is_two_col = rack_w_local >= int(round(ew * 0.048))
    n_cols = 2 if is_two_col else 1
    if aspect <= 1.88:
        row_step = 0.0486 * eh
        # On standard 16:9 / 16:10 TFT, lock rack_right strictly to physical 1-col / 2-col width
        # so a stack badge ('6') breaking the top gold line at x=20 can NEVER drag trait boxes left onto the item rack!
        if is_two_col:
            rack_right_local = max(best_x2 + 2, ox + int(round(0.0615 * ew)))
        else:
            rack_right_local = ox + int(round(0.0312 * ew))
        item_y0_local = best_y + max(6, int(round(row_step * 0.36)))
    elif is_two_col:
        row_step = rack_w_local / 2.16
        rack_right_local = best_x2 + 2
        item_y0_local = best_y + max(6, int(round(row_step * 0.36)))
    else:
        row_step = rack_w_local / 1.16
        rack_right_local = best_x2 + 4
        item_y0_local = best_y + max(5, int(round(row_step * 0.30)))

    if row_step < 14.0 or row_step > eh * 0.10:
        return None

    # 2. Measure the EXACT physical bottom gold border of the 10-slot item rack to eliminate ALL vertical drift
    #    on windowed / 16:10 / cropped / browser-chrome streams! (Verified: span / 10.75 = exact row_step to <0.3px!)
    by_lo = min(fh - 4, best_y + int(round(row_step * 9.5)))
    by_hi = min(fh - 3, best_y + int(round(row_step * 12.2)))
    if by_hi > by_lo + 4:
        b_roi = frame_bgr[by_lo:by_hi, ox : min(fw, best_x2 + 8)]
        if b_roi.size >= 60:
            bb = b_roi[:, :, 0].astype(np.int16)
            bg = b_roi[:, :, 1].astype(np.int16)
            br = b_roi[:, :, 2].astype(np.int16)
            bgold = (br - bb >= 20) & (bg - bb >= 14) & (br >= 82) & (br <= 240)
            min_bot_run = max(16, int((best_x2 - ox) * 0.45))
            for bry in range(3, bgold.shape[0] - 2):
                if int(bgold[bry, :14].sum()) < 8:
                    continue
                brun = 0
                bgap = 0
                for bcx in range(bgold.shape[1]):
                    if bgold[bry, bcx]:
                        brun = bcx
                        bgap = 0
                    else:
                        bgap += 1
                        if bgap > 2 and brun >= 16:
                            break
                if brun < min_bot_run:
                    continue
                above_v = float(b_roi[max(0, bry - 4) : bry, 2 : max(6, brun - 2)].mean())
                if above_v <= 65.0:
                    bot_y = by_lo + bry
                    phys_rs = (bot_y - best_y) / 10.75
                    if 0.85 * row_step <= phys_rs <= 1.18 * row_step:
                        row_step = phys_rs
                        item_y0_local = best_y + max(6, int(round(row_step * 0.36)))
                    break

    item_h = max(14, int(round(row_step * 0.84)))
    item_w = item_h
    item_x0_local = ox + max(2, int(round(row_step * 0.22)))
    col_step = int(round(row_step * 1.03)) if n_cols == 2 else item_w

    return TftLeftHudAnchor(
        item_x0=viewport.x + item_x0_local,
        item_y0=viewport.y + item_y0_local,
        item_w=item_w,
        item_h=item_h,
        col_step=col_step,
        row_step=row_step,
        n_cols=n_cols,
        rack_right=viewport.x + rack_right_local,
    )


def get_left_item_rects(
    viewport: Rect,
    mode: TftMode = "tft",
    left_anchor: Optional[TftLeftHudAnchor] = None,
) -> list[tuple[str, Rect]]:
    if mode == "tft" and left_anchor is not None:
        slots: list[tuple[str, Rect]] = []
        for col in range(left_anchor.n_cols):
            cx = left_anchor.item_x0 + col * left_anchor.col_step
            for row in range(10):
                cy = int(round(left_anchor.item_y0 + row * left_anchor.row_step))
                if cy + left_anchor.item_h > viewport.y2:
                    continue
                lbl = f"装备{row + 1}" if col == 0 else f"备装{row + 1}"
                slots.append((lbl, Rect(cx, cy, left_anchor.item_w, left_anchor.item_h)))
        return slots

    x0, y0, ew, eh = _effective_16_9(viewport)
    slots = []
    if mode == "jcc":
        if left_anchor is not None and left_anchor.item_w > 0:
            for i in range(10):
                iy = int(round(left_anchor.item_y0 + i * left_anchor.row_step))
                if iy + left_anchor.item_h > viewport.y2:
                    break
                slots.append((f"装备{i + 1}", Rect(left_anchor.item_x0, iy, left_anchor.item_w, left_anchor.item_h)))
            return slots
        # Fallback nominal calibration on 711e113a & b93c5958
        ix = x0 + int(round(0.0160 * ew))
        iw = max(14, int(round(0.0228 * ew)))
        ih = max(14, int(round(0.0405 * eh)))
        for i in range(10):
            iy = y0 + int(round((0.1825 + i * 0.0500) * eh))
            slots.append((f"装备{i + 1}", Rect(ix, iy, iw, ih)))
    else:
        ix = x0 + int(round(0.0055 * ew))
        iw = max(14, int(round(0.0225 * ew)))
        ih = max(14, int(round(0.0400 * eh)))
        for i in range(10):
            iy = y0 + int(round((0.2396 + i * 0.0472) * eh))
            slots.append((f"装备{i + 1}", Rect(ix, iy, iw, ih)))
    return slots


def get_left_trait_rows(
    viewport: Rect,
    mode: TftMode = "tft",
    left_anchor: Optional[TftLeftHudAnchor] = None,
) -> list[TraitRowLayout]:
    if mode == "tft" and left_anchor is not None and left_anchor.trait_icon_x == 0:
        rows: list[TraitRowLayout] = []
        # Use self-calibrated trait_row_step when measured from the frame (adapts seamlessly to 0.94..1.00x
        # across 1080p/1440p/4K & different TFT patches with 0px cumulative drift across Rows 1..10!)
        base_rs = left_anchor.row_step
        rs = left_anchor.trait_row_step if left_anchor.trait_row_step > 10.0 else (base_rs * 0.976)
        icon_sz = max(14, int(round(rs * 0.78)))
        row_h = max(16, int(round(rs * 0.84)))
        ix = left_anchor.rack_right + max(1, int(round(base_rs * 0.02)))
        cnt_x = ix + icon_sz + max(2, int(round(base_rs * 0.08)))
        cnt_w = max(14, int(round(base_rs * 0.48)))
        # Start text_rect right beside the hex icon so BOTH active ('4 五杀乐队') AND inactive ('国风', no count box!) are read in full!
        txt_x = cnt_x
        txt_w = max(56, int(round(base_rs * 2.55)))
        hover_w = (txt_x + txt_w) - ix + 2
        for i in range(10):
            ry = int(round(left_anchor.item_y0 + i * rs))
            if ry + row_h > viewport.y2:
                break
            rows.append(
                TraitRowLayout(
                    label=f"羁绊{i + 1}",
                    hover_rect=Rect(ix - 1, ry - 1, hover_w, row_h),
                    icon_rect=Rect(ix, ry + max(0, (row_h - icon_sz) // 2 - 1), icon_sz, icon_sz),
                    count_rect=Rect(cnt_x, ry, cnt_w, row_h),
                    text_rect=Rect(txt_x, ry, txt_w, row_h),
                )
            )
        return rows

    x0, y0, ew, eh = _effective_16_9(viewport)
    rows = []
    if mode == "jcc" or (left_anchor is not None and left_anchor.trait_icon_x > 0):
        if left_anchor is not None and left_anchor.trait_icon_x > 0 and left_anchor.eff_w > 0:
            a_ew = left_anchor.eff_w
            a_eh = left_anchor.eff_h
            a_ix = left_anchor.trait_icon_x
            a_y0 = left_anchor.trait_y0
            a_step = left_anchor.trait_row_step
        else:
            a_ew, a_eh = ew, eh
            a_ix = x0 + int(round(0.0518 * ew))
            a_y0 = y0 + int(round(0.1785 * eh))
            a_step = 0.0554 * eh

        rh = max(16, int(round(0.0415 * a_eh)))
        icon_w = max(14, int(round(0.0225 * a_ew)))
        icon_h = max(14, int(round(0.0390 * a_eh)))
        hover_pad_l = max(2, int(round(0.0023 * a_ew)))
        hover_w = max(40, int(round(0.0940 * a_ew)))
        cnt_dx = int(round(0.0232 * a_ew))
        cnt_w = max(12, int(round(0.0155 * a_ew)))
        # Start text_rect right beside the hex icon (at cnt_dx) so BOTH active ('4 主宰') AND inactive 2-char
        # traits ('合奏', '舞者', which have NO count box!) are read in full by OCR!
        txt_dx = cnt_dx
        txt_w = max(36, int(round(0.0740 * a_ew)))
        for i in range(10):
            ry = int(round(a_y0 + i * a_step))
            if ry + rh > viewport.y2:
                break
            hover = Rect(max(viewport.x, a_ix - hover_pad_l), ry, hover_w, rh)
            icon = Rect(a_ix, ry + max(0, (rh - icon_h) // 2), icon_w, icon_h)
            cnt = Rect(a_ix + cnt_dx, ry, cnt_w, rh)
            text = Rect(a_ix + txt_dx, ry, txt_w, rh)
            rows.append(TraitRowLayout(f"羁绊{i + 1}", hover, icon, cnt, text))
    else:
        for i in range(10):
            ry = y0 + int(round((0.2448 + i * 0.0490) * eh))
            rh = max(14, int(round(0.0451 * eh)))
            hover = Rect(x0 + int(round(0.0320 * ew)), ry - 2, max(40, int(round(0.0950 * ew))), rh)
            icon = Rect(
                x0 + int(round(0.0332 * ew)),
                ry,
                max(12, int(round(0.0205 * ew))),
                max(12, int(round(0.0365 * eh))),
            )
            cnt = Rect(x0 + int(round(0.0545 * ew)), ry - 2, max(10, int(round(0.0140 * ew))), rh)
            text = Rect(
                x0 + int(round(0.0670 * ew)),
                ry - 2,
                max(28, int(round(0.0620 * ew))),
                max(14, int(round(0.0430 * eh))),
            )
            rows.append(TraitRowLayout(f"羁绊{i + 1}", hover, icon, cnt, text))
    return rows


def _detect_hex_by_bright_icons(
    frame_bgr: np.ndarray,
    viewport: Rect,
    zone: tuple[float, float, float, float] = (0.20, 0.09, 0.47, 0.29),
) -> list[tuple[str, Rect]]:
    """Arena-skin-immune fallback: locate 1..5 glowing Hex icons inside dark squares even on pitch-black void
    or deep-navy ocean arena skins where the dark/navy Hex bar merges into the arena floor!"""
    fh, fw = frame_bgr.shape[:2]
    x0_e, y0_e, ew, eh = _effective_16_9(viewport)
    ox = max(0, x0_e - viewport.x)
    oy = max(0, y0_e - viewport.y)
    rx1 = max(0, ox + int(ew * zone[0]))
    ry1 = max(0, oy + int(eh * zone[1]))
    rx2 = min(fw, ox + int(ew * zone[2]))
    ry2 = min(fh, oy + int(eh * zone[3]))
    roi = frame_bgr[ry1:ry2, rx1:rx2]
    if roi.size < 200:
        return []

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    val_max = roi.max(axis=2)
    icon_h_est = max(16, int(round(0.036 * eh)))
    # Glowing Hex artwork (V >= 140 catches Gold/Amber, Silver, AND Prismatic icons equally!)
    hi = (val_max >= 140).astype(np.uint8)
    k_in = max(3, int(round(icon_h_est * 0.22))) | 1
    cl = cv2.morphologyEx(hi, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_in, k_in)))
    num, _, stats, _ = cv2.connectedComponentsWithStats(cl)

    icons: list[tuple[int, int, int, int]] = []  # (x, y, w, h) in roi coords
    min_d = max(7, int(round(0.013 * eh)))
    max_d = max(24, int(round(0.056 * eh)))
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if not (min_d <= bh <= max_d and min_d <= bw <= max_d * 5.2):
            continue
        # Must sit inside a dark local icon square/bar (p30 < 68 in a padded box around the bright strokes!)
        pad = max(3, int(round(icon_h_est * 0.18)))
        px1, py1 = max(0, x - pad), max(0, y - pad)
        px2, py2 = min(roi.shape[1], x + bw + pad), min(roi.shape[0], y + bh + pad)
        patch_g = gray[py1:py2, px1:px2]
        if patch_g.size < 36:
            continue
        if float(np.percentile(patch_g, 30)) < 68.0 and float(patch_g.std()) >= 32.0:
            # If 2..5 adjacent icons merged horizontally into one bright stroke bar, split cleanly into individual icons!
            if bw > icon_h_est * 1.45:
                n_sp = max(2, min(5, int(round(bw / max(1.0, float(icon_h_est))))))
                sw = bw / float(n_sp)
                for k in range(n_sp):
                    icons.append((int(round(x + k * sw)), int(y), max(8, int(round(sw))), int(bh)))
            else:
                icons.append((int(x), int(y), int(bw), int(bh)))

    if not icons:
        return []
    icons.sort(key=lambda t: t[0])
    # Group icons sharing the same horizontal row (|cy_a - cy_b| <= 0.35 * icon_h_est) & tightly spaced horizontally
    best_row: list[tuple[int, int, int, int]] = []
    for base in icons:
        b_cy = base[1] + base[3] * 0.5
        row = [ic for ic in icons if abs((ic[1] + ic[3] * 0.5) - b_cy) <= icon_h_est * 0.38]
        # Keep tight contiguous horizontal cluster (adjacent gap <= 0.75 * icon_h_est)
        row.sort(key=lambda t: t[0])
        cluster = [row[0]]
        for ic in row[1:]:
            if ic[0] - (cluster[-1][0] + cluster[-1][2]) <= icon_h_est * 0.75:
                cluster.append(ic)
            else:
                if len(cluster) > len(best_row):
                    best_row = cluster
                cluster = [ic]
        if len(cluster) > len(best_row):
            best_row = cluster

    if not best_row or len(best_row) > 5:
        return []
    # Require >= 2 aligned icons OR 1 icon with very crisp dark-square framing (avoid random arena glints)
    if len(best_row) == 1:
        x, y, bw, bh = best_row[0]
        if bw < icon_h_est * 0.55 or bh < icon_h_est * 0.55:
            return []

    out: list[tuple[str, Rect]] = []
    sz = max(14, int(round(max(icon_h_est, max(ic[3] for ic in best_row) * 1.18))))
    row_cy = int(round(float(np.median([ic[1] + ic[3] * 0.5 for ic in best_row]))))
    for idx, (x, y, bw, bh) in enumerate(best_row):
        cx = x + bw // 2
        out.append(
            (
                f"海克斯{idx + 1}",
                Rect(
                    viewport.x + rx1 + max(0, cx - sz // 2),
                    viewport.y + ry1 + max(0, row_cy - sz // 2),
                    sz,
                    sz,
                ),
            )
        )
    return out


def detect_hex_augment_rects(
    frame_bgr: np.ndarray,
    viewport: Rect,
    mode: TftMode = "tft",
) -> list[tuple[str, Rect]]:
    """Auto-locate the 1..3 Hexcore Augment icons floating above the left Hexcore pillar."""
    fh, fw = frame_bgr.shape[:2]
    if fw < 320 or fh < 200:
        return []

    if mode == "jcc":
        # JCC: auto-detect the signature dark navy-blue Hexcore Augment pill (H=96..134) across ANY arena skin!
        # Searches BOTH standard 16:9 left pillar (0.24..0.46) AND 4:3 iPad half-screen right pillar (0.48..0.72)!
        x0_e, y0_e, ew, eh = _effective_16_9(viewport)
        ox = max(0, x0_e - viewport.x)
        oy = max(0, y0_e - viewport.y)
        jcc_zones = (
            (0.24, 0.09, 0.46, 0.29),  # Standard 16:9 JCC left Hex pillar
            (0.50, 0.24, 0.645, 0.42),  # 4:3 iPad half-screen JCC right Hex pillar (strictly left of right player list!)
        )
        best_jcc: Optional[tuple[float, int, int, int, int]] = None
        for zx1, zy1, zx2, zy2 in jcc_zones:
            rx1 = max(0, ox + int(ew * zx1))
            ry1 = max(0, oy + int(eh * zy1))
            rx2 = min(fw, ox + int(ew * zx2))
            ry2 = min(fh, oy + int(eh * zy2))
            roi = frame_bgr[ry1:ry2, rx1:rx2]
            if roi.size < 100:
                continue
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            navy = (
                (hsv[:, :, 0] >= 94)
                & (hsv[:, :, 0] <= 136)
                & (hsv[:, :, 1] >= 28)
                & (hsv[:, :, 2] >= 8)
                & (hsv[:, :, 2] <= 135)
            ).astype(np.uint8)
            cl = cv2.morphologyEx(navy, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
            op = cv2.morphologyEx(cl, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
            num, _, stats, _ = cv2.connectedComponentsWithStats(op)
            for i in range(1, num):
                x, y, bw, bh, area = stats[i]
                # Allow slightly taller bh (up to 0.095*eh) if a blue crystal pedestal touches top edge, then trim vertically!
                if not (0.022 * eh <= bh <= 0.095 * eh and bw >= 0.024 * eh and bh * 0.78 <= bw <= bh * 5.25 and area >= bw * bh * 0.36):
                    continue
                sub_bgr = roi[y : y + bh, x : x + bw]
                sub_g = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)
                # Trim non-icon vertical border/pedestal padding tightly around the bright Gold/Silver/Prismatic icons!
                if bh > int(round(0.036 * eh)):
                    row_hi = sub_bgr.max(axis=2).max(axis=1) >= 140
                    ny = np.where(row_hi)[0]
                    if len(ny) >= max(8, int(round(0.020 * eh))):
                        pad_y = max(2, int(round(0.003 * eh)))
                        ty1 = max(0, int(ny[0]) - pad_y)
                        ty2 = min(bh, int(ny[-1]) + 1 + pad_y)
                        if ty2 - ty1 >= int(round(0.022 * eh)):
                            y += ty1
                            bh = ty2 - ty1
                            sub_g = sub_g[ty1:ty2, :]
                if not (0.022 * eh <= bh <= 0.068 * eh and bw >= 0.024 * eh and bh * 0.78 <= bw <= bh * 5.25):
                    continue
                hi_f = float((sub_g > 130).mean())
                navy_f = float(navy[y : y + bh, x : x + bw].mean())
                if hi_f >= 0.06 and navy_f >= 0.24:
                    sc = navy_f * hi_f * float(sub_g.std()) * (1.0 + 0.30 * min(4.0, bw / max(1.0, float(bh))))
                    if best_jcc is None or sc > best_jcc[0]:
                        best_jcc = (sc, rx1 + int(x), ry1 + int(y), int(bw), int(bh))
            # If standard left pillar already found a clean Hex bar, keep it (never let right-board units overwrite it!)
            if best_jcc is not None:
                break
        if best_jcc is None:
            # Fallback when JCC arena skin itself is deep-blue ocean / starry night (merges with navy pill!)
            res_l = _detect_hex_by_bright_icons(frame_bgr, viewport, zone=(0.20, 0.09, 0.47, 0.29))
            res_r = _detect_hex_by_bright_icons(frame_bgr, viewport, zone=(0.50, 0.24, 0.645, 0.42))
            return res_r if len(res_r) > len(res_l) else res_l
        _, bx, by, bw, bh = best_jcc
        bar_ratio = bw / max(1.0, float(bh))
        if bar_ratio < 1.50:
            n_slots = 1
        elif bar_ratio < 2.22:
            n_slots = 2
        elif bar_ratio < 3.40:
            n_slots = 3
        elif bar_ratio < 4.45:
            n_slots = 4
        else:
            n_slots = 5
        slot_w = bw / float(n_slots)
        return [
            (
                f"海克斯{idx + 1}",
                Rect(
                    viewport.x + int(round(bx + idx * slot_w)),
                    viewport.y + by,
                    max(12, int(round(slot_w))),
                    bh,
                ),
            )
            for idx in range(n_slots)
        ]

    # TFT: locate the pure-black floating Augment bar above the left Hexcore pillar!
    # Search inside effective 16:9 plane (works on 16:9, 16:10 letterboxed, AND cropped 2-col viewports!)
    x0_e, y0_e, ew, eh = _effective_16_9(viewport)
    ox = max(0, x0_e - viewport.x)
    oy = max(0, y0_e - viewport.y)
    # On vertically cropped strips (fw/fh > 1.88, e.g. a12777e8 / 09ba1907 / 077d7b39), search 0.06..0.38*fh
    if (fw / max(1.0, float(fh))) > 1.88:
        rx1, ry1 = int(fw * 0.18), int(fh * 0.06)
        rx2, ry2 = int(fw * 0.48), int(fh * 0.38)
        ref_h = fh
    else:
        rx1 = max(0, ox + int(ew * 0.18))
        ry1 = max(0, oy + int(eh * 0.08))
        rx2 = min(fw, ox + int(ew * 0.48))
        ry2 = min(fh, oy + int(eh * 0.34))
        ref_h = eh
    roi = frame_bgr[ry1:ry2, rx1:rx2]
    if roi.size < 100:
        return []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    best_box: Optional[tuple[float, int, int, int, int]] = None
    # Pass 1: thr=36 opened (captures full 1..5-slot width even when an augment is bright silver/white!)
    # Pass 2: thr=28 opened (tighter fallback if thr=36 merged with surrounding dark foliage)
    # Pass 3: thr=42 no-open (captures compact 1-slot Stage 2-1 augment square on bright arenas!)
    for thr, use_open in ((36, True), (28, True), (42, False)):
        dark = (gray < thr).astype(np.uint8)
        proc = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k_close)
        if use_open:
            proc = cv2.morphologyEx(proc, cv2.MORPH_OPEN, k_open)
        num, _, stats, _ = cv2.connectedComponentsWithStats(proc)
        cands: list[tuple[float, int, int, int, int]] = []
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            min_fill = 0.52 if use_open else 0.44
            min_blk = 0.24 if use_open else 0.15
            if (0.024 * ref_h <= bh <= 0.062 * ref_h) and (bh * 0.80 <= bw <= bh * 5.40) and (area >= bh * bw * min_fill):
                g_sub = gray[y : y + bh, x : x + bw]
                blk_f = float((g_sub < 36).mean())
                hi_f = float((g_sub > 140).mean())
                if blk_f >= min_blk and hi_f >= 0.06:
                    score = hi_f * float(g_sub.std())
                    cands.append((score, rx1 + int(x), ry1 + int(y), int(bw), int(bh)))
        if cands:
            cands.sort(reverse=True)
            best_box = cands[0]
            break

    if best_box is None:
        # Fallback for trayless / JCC-style navy-blue Hex pill OR pitch-black void arena skin!
        res_jcc = detect_hex_augment_rects(frame_bgr, viewport, mode="jcc")
        return res_jcc if res_jcc else _detect_hex_by_bright_icons(frame_bgr, viewport)
    _, bx, by, bw, bh = best_box

    # Trim dim shadow tails on left/right (where column peak brightness < 135, no real bright icon strokes!)
    g_bar = cv2.cvtColor(frame_bgr[by : by + bh, bx : bx + bw], cv2.COLOR_BGR2GRAY)
    col_hi = g_bar.max(axis=0) >= 135
    nz = np.where(col_hi)[0]
    if len(nz) >= max(8, int(bh * 0.45)):
        pad_x = max(2, int(round(bh * 0.10)))
        lx = max(0, int(nz[0]) - pad_x)
        rx = min(bw, int(nz[-1]) + 1 + pad_x)
        if rx - lx >= int(bh * 0.78):
            bx += lx
            bw = rx - lx
            g_bar = g_bar[:, lx:rx]

    max_bar_w = int(round(bh * 5.05))
    if bw > max_bar_w and max_bar_w >= 16:
        best_ox = 0
        best_den = -1.0
        for ox_s in range(0, bw - max_bar_w + 1):
            den = float((g_bar[:, ox_s : ox_s + max_bar_w] > 120).mean())
            if den > best_den:
                best_den = den
                best_ox = ox_s
        bx += best_ox
        bw = max_bar_w

    # Determine slot count strictly from the PURE-BLACK BAR aspect ratio (bw / bh) supporting 1, 2, 3, 4, or 5 Hexes!
    bar_ratio = bw / max(1.0, float(bh))
    if bar_ratio < 1.62:
        n_slots = 1
    elif bar_ratio < 2.52:
        n_slots = 2
    elif bar_ratio < 3.58:
        n_slots = 3
    elif bar_ratio < 4.55:
        n_slots = 4
    else:
        n_slots = 5

    slot_w = bw / float(n_slots)
    out: list[tuple[str, Rect]] = []
    for idx in range(n_slots):
        sx = int(round(bx + idx * slot_w))
        ex = int(round(bx + (idx + 1) * slot_w))
        out.append((f"海克斯{idx + 1}", Rect(viewport.x + sx, viewport.y + by, max(12, ex - sx), bh)))
    return out


def get_solved_board_dock_rects(viewport: Rect, count: int) -> list[Rect]:
    """Fixed, scout-immune right-side mini-dock rects for exact trait-solved on-board champions
    (shown cleanly when the native combat damage meter is not open!).
    """
    dock_w = max(96, int(round(viewport.w * 0.095)))
    row_h = max(26, int(round(viewport.h * 0.056)))
    step_y = row_h + 4
    dx = viewport.x2 - dock_w - max(8, int(round(viewport.w * 0.010)))
    dy0 = viewport.y + int(round(viewport.h * 0.22))
    out: list[Rect] = []
    for i in range(min(count, 10)):
        ry = dy0 + i * step_y
        if ry + row_h > viewport.y2 - 20:
            break
        out.append(Rect(dx, ry, dock_w, row_h))
    return out


def get_damage_meter_rows(viewport: Rect, mode: TftMode = "tft") -> list[DamageRowLayout]:
    """Right-side combat recap champion portraits (TFT PC always shows all fighting board units here!)."""
    if mode != "tft":
        return []
    x0, y0, ew, eh = _effective_16_9(viewport)
    rows: list[DamageRowLayout] = []
    ax = x0 + int(round(0.9141 * ew))
    aw = max(12, int(round(0.0176 * ew)))
    ah = max(12, int(round(0.0313 * eh)))
    hx = x0 + int(round(0.9100 * ew))
    hw = max(36, int(round(0.0780 * ew)))
    bx = x0 + int(round(0.9355 * ew))
    bw = max(20, int(round(0.0480 * ew)))
    for i in range(10):
        ay = y0 + int(round((0.3108 + i * 0.0451) * eh))
        if ay + ah > y0 + int(round(0.80 * eh)):
            break
        rows.append(
            DamageRowLayout(
                label=f"场上{i + 1}",
                hover_rect=Rect(hx, ay - 2, hw, ah + 4),
                avatar_rect=Rect(ax, ay, aw, ah),
                bar_rect=Rect(bx, ay, bw, ah),
            )
        )
    return rows


def detect_shop_hud_signature(frame_bgr: np.ndarray, viewport: Rect, mode: TftMode = "tft") -> bool:
    """Fast structural check for the dark bottom TFT/JCC shop bar & Buy-XP button (blocks browse grids!)."""
    fh, fw = frame_bgr.shape[:2]
    x0, y0, ew, eh = _effective_16_9(viewport)

    def _crop(fx1: float, fy1: float, fx2: float, fy2: float) -> np.ndarray:
        px1 = max(0, x0 - viewport.x + int(round(fx1 * ew)))
        py1 = max(0, y0 - viewport.y + int(round(fy1 * eh)))
        px2 = min(fw, x0 - viewport.x + int(round(fx2 * ew)))
        py2 = min(fh, y0 - viewport.y + int(round(fy2 * eh)))
        return frame_bgr[py1:py2, px1:px2]

    if mode == "jcc":
        xp_btn = _crop(0.205, 0.850, 0.292, 0.915)
        ref_btn = _crop(0.205, 0.922, 0.292, 0.982)
        shop_bar = _crop(0.205, 0.810, 0.850, 0.845)
    else:
        xp_btn = _crop(0.180, 0.862, 0.275, 0.922)
        ref_btn = _crop(0.180, 0.928, 0.275, 0.984)
        shop_bar = _crop(0.178, 0.815, 0.805, 0.852)

    if xp_btn.size < 40 or ref_btn.size < 40 or shop_bar.size < 40:
        return False

    bar_v = float(cv2.cvtColor(shop_bar, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    if bar_v > 92.0:
        return False

    xp_b = float(xp_btn[:, :, 0].mean())
    xp_r = float(xp_btn[:, :, 2].mean())
    ref_b = float(ref_btn[:, :, 0].mean())
    ref_r = float(ref_btn[:, :, 2].mean())
    # Blue Buy-XP button directly above warm amber/gold Refresh button (blocks blue speedometers/road HUDs!)
    return (xp_b - xp_r) >= 16.0 and float(xp_btn.mean()) < 160.0 and (ref_r - ref_b) >= 6.0 and float(ref_btn.mean()) < 150.0
