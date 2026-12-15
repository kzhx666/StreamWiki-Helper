"""Dead by Daylight (黎明杀机) official live data sync & silhouette visual indices.

Data source: `ARBSOLUTIONS/dbd-toolbox` (automatically synced with DBD Wiki, Patch 10.3.2+):
- 339 Perks (Survivor + Killer) with transparent white-alpha PNG silhouettes
- 38 Survivor Items (Toolboxes, Med-Kits, Flashlights, Maps, Keys, Firecrackers, Fog Vials)
- 954 Item & Killer-Power Add-ons with transparent PNG icons
- Curated official Simplified Chinese names + concurrent automatic zh-CN translation cache
  stored cleanly in `data/dbd/dbd_db_zh.json`!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import html as html_lib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional

import cv2
import httpx
import numpy as np

from src.config import get_game_data_dir
from src.core.models import AbilityInfo, HeroInfo, ItemInfo
from src.core.vision import FeatureIndex
from src.games.dbd.zh_names import (
    CANONICAL_ITEM_ZH,
    CANONICAL_PERK_ZH,
    ITEM_TYPE_ZH,
    RARITY_ZH,
    SURVIVOR_NAME_ZH,
)

DBD_RAW_BASE = "https://raw.githubusercontent.com/ARBSOLUTIONS/dbd-toolbox/main/data"
DBD_META_URL = f"{DBD_RAW_BASE}/meta.json"
DBD_PERKS_URL = f"{DBD_RAW_BASE}/perks.json"
DBD_ITEMS_URL = f"{DBD_RAW_BASE}/items.json"
DBD_ADDONS_URL = f"{DBD_RAW_BASE}/addons.json"
DBD_SURVIVORS_URL = f"{DBD_RAW_BASE}/survivors.json"
DBD_WIKI_API_URL = "https://deadbydaylight.wiki.gg/api.php"


def _make_survivor_oval_mask(size: int = 28) -> np.ndarray:
    """Oval head-and-shoulders mask strictly inside a DBD circular Survivor HUD portrait (zero background/Obsession claw leak!)."""
    yy, xx = np.mgrid[0:size, 0:size]
    cx = (size - 1) * 0.50
    cy = (size - 1) * 0.48
    rx = size * 0.37
    ry = size * 0.42
    return (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0


_SURV_OVAL_MASK_28 = _make_survivor_oval_mask(28)


def compute_dbd_survivor_zncc(img_bgr: np.ndarray, size: int = 28) -> np.ndarray:
    """Oval head-and-shoulders RGB-ZNCC descriptor for DBD left-side circular Survivor HUD portraits.

    Applies mild Lanczos4 + Unsharp Mask clarity enhancement on small (<52px) livestream patches.
    """
    if img_bgr.ndim == 3 and img_bgr.shape[2] == 4:
        a = img_bgr[:, :, 3:4].astype(np.float32) / 255.0
        comp = (img_bgr[:, :, :3].astype(np.float32) * a + 34.0 * (1.0 - a)).astype(np.uint8)
    else:
        comp = img_bgr
        if min(comp.shape[:2]) < 52:
            up = cv2.resize(comp, (56, 56), interpolation=cv2.INTER_LANCZOS4)
            blur = cv2.GaussianBlur(up, (0, 0), 0.9)
            comp = cv2.addWeighted(up, 1.38, blur, -0.38, 0)
    resized = cv2.resize(comp, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    vec = resized[_SURV_OVAL_MASK_28].ravel()
    vec -= vec.mean()
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-6 else np.zeros_like(vec)


def _render_dbd_survivor_scales(icon_path: Path, size: int = 28) -> list[np.ndarray]:
    """Render official DBD Survivor bust PNG zoomed to exact in-game circular HUD head framing.

    Official Sxx_Portrait.png (128x128 RGBA) includes full torso & transparent top margin,
    whereas DBD's in-game left-side circular HUD zooms ~1.4x onto the head/collar anchored at
    alpha y_min and horizontally centered around the bust/head median x.
    """
    if not icon_path.exists():
        return []
    try:
        raw = cv2.imdecode(np.fromfile(str(icon_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        return []
    if raw is None or raw.size == 0:
        return []
    h, w = raw.shape[:2]
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3]
        a = alpha[:, :, None].astype(np.float32) / 255.0
        rgb = raw[:, :, :3].astype(np.float32)
    else:
        alpha = np.full((h, w), 255, dtype=np.uint8)
        a = np.ones((h, w, 1), dtype=np.float32)
        rgb = raw[:, :, :3].astype(np.float32) if raw.ndim == 3 else np.repeat(raw[:, :, None], 3, axis=2).astype(np.float32)

    ys, xs = np.where(alpha > 40)
    if len(ys) < 10:
        return []
    y_min = int(ys.min())
    full_cx = float(np.median(xs))
    hys, hxs = np.where(alpha[: min(h, y_min + int(h * 0.42)), :] > 40)
    head_cx = float(np.median(hxs)) if len(hxs) > 5 else full_cx

    comp = np.clip(rgb * a + 24.0 * (1.0 - a), 0.0, 255.0).astype(np.uint8)
    cx_list = [full_cx]
    mid_cx = 0.5 * (full_cx + head_cx)
    if abs(mid_cx - full_cx) >= 2.0:
        cx_list.extend([mid_cx, head_cx])
    else:
        cx_list.extend([full_cx - 3.0, full_cx + 3.0])

    vecs: list[np.ndarray] = []
    for cx_c in cx_list:
        for frac in (0.60, 0.66, 0.72):
            csz = max(24, int(round(h * frac)))
            x0 = int(round(cx_c - csz * 0.5))
            y0 = max(0, y_min - 1)
            canvas = np.full((csz, csz, 3), 24, dtype=np.uint8)
            sx0 = max(0, x0)
            sy0 = max(0, y0)
            sx1 = min(w, x0 + csz)
            sy1 = min(h, y0 + csz)
            if sx1 > sx0 and sy1 > sy0:
                canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = comp[sy0:sy1, sx0:sx1]
            vecs.append(compute_dbd_survivor_zncc(canvas, size=size))
    return vecs


def _make_power_mask(size: int = 32) -> np.ndarray:
    """Boolean mask for Killer Power square EXCLUDING the bottom-left white mouse-click badge!"""
    yy, xx = np.mgrid[0:size, 0:size]
    # Mask out bottom-left 30%x30% corner where DBD overlays the white LMB/RMB mouse icon
    mouse_corner = (yy >= int(round(size * 0.70))) & (xx <= int(round(size * 0.30)))
    return ~mouse_corner


_POWER_MASK_32 = _make_power_mask(32)


def _make_addon_plus_mask(size: int = 28) -> np.ndarray:
    """Boolean mask for DBD Add-on square EXCLUDING the bright white '+' badge in top-right corner!"""
    yy, xx = np.mgrid[0:size, 0:size]
    plus_corner = (yy <= int(round(size * 0.36))) & (xx >= int(round(size * 0.61)))
    return ~plus_corner


_ADDON_PLUS_MASK_28 = _make_addon_plus_mask(28)


def compute_dbd_addon_zncc(gray_or_bgr: np.ndarray, size: int = 28, border_trim: float = 0.05) -> np.ndarray:
    """Super-Resolution Clarity-Enhanced + Dual-Channel (Silhouette + Sobel Edge) '+'-masked ZNCC for DBD Add-ons.

    Enhances tiny compressed livestream icons (18-55px) via 64x64 Lanczos4 upscale, edge-preserving
    bilateral denoise, Unsharp Mask sharpening, and ambient haze removal before fusing crisp white-art
    silhouette (0.78) + Sobel contour structure (0.22).
    """
    if gray_or_bgr.ndim == 3 and gray_or_bgr.shape[2] == 4:
        alpha = gray_or_bgr[:, :, 3].astype(np.float32) / 255.0
        gray_rgb = cv2.cvtColor(gray_or_bgr[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        raw_w = gray_rgb * alpha
        up = cv2.resize(raw_w, (64, 64), interpolation=cv2.INTER_AREA)
    elif gray_or_bgr.ndim == 3:
        h, w = gray_or_bgr.shape[:2]
        m = max(1, int(round(min(h, w) * border_trim))) if border_trim > 0 else 0
        inn = gray_or_bgr[m : max(m + 4, h - m), m : max(m + 4, w - m)] if m > 0 else gray_or_bgr
        # 1. Lanczos4 super-resolution to 64x64 + mild bilateral denoise + Unsharp Mask sharpening
        up_bgr = cv2.resize(inn, (64, 64), interpolation=cv2.INTER_LANCZOS4)
        up_bgr = cv2.bilateralFilter(up_bgr, d=5, sigmaColor=20, sigmaSpace=20)
        blur = cv2.GaussianBlur(up_bgr, (0, 0), 1.1)
        sharp_bgr = cv2.addWeighted(up_bgr, 1.55, blur, -0.55, 0)
        # 2. Extract rarity-invariant white artwork + strip ambient snow/fog/rarity haze floor
        hsv = cv2.cvtColor(sharp_bgr, cv2.COLOR_BGR2HSV)
        raw_w = np.clip(hsv[:, :, 2].astype(np.float32) - 0.78 * hsv[:, :, 1].astype(np.float32), 0.0, 255.0)
        bg = min(80.0, float(np.percentile(raw_w, 30)))
        up = np.clip(raw_w - bg, 0.0, 255.0)
    else:
        up = cv2.resize(gray_or_bgr.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)

    # Channel A: Sharpened white-artwork silhouette
    res_l = cv2.resize(up, (size, size), interpolation=cv2.INTER_AREA)
    vl = res_l[_ADDON_PLUS_MASK_28].ravel()
    vl = vl - vl.mean()
    nl = float(np.linalg.norm(vl))
    vl = (vl / nl) if nl > 1e-6 else np.zeros_like(vl)

    # Channel B: Sobel gradient magnitude (captures crisp internal contours & outlines!)
    gx = cv2.Sobel(up, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(up, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    res_e = cv2.resize(mag, (size, size), interpolation=cv2.INTER_AREA)
    ve = res_e[_ADDON_PLUS_MASK_28].ravel()
    ve = ve - ve.mean()
    ne = float(np.linalg.norm(ve))
    ve = (ve / ne) if ne > 1e-6 else np.zeros_like(ve)

    comb = np.concatenate([vl * 0.78, ve * 0.22])
    nc = float(np.linalg.norm(comb))
    return comb / nc if nc > 1e-6 else np.zeros_like(comb)


def _render_dbd_addon_scales(icon_path: Path, size: int = 28) -> list[np.ndarray]:
    """Render official transparent DBD Add-on PNG (64x64 lum*alpha, '+'-masked, native + 3 fill scales)."""
    try:
        raw = cv2.imdecode(np.fromfile(str(icon_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        return []
    if raw is None or raw.size == 0:
        return []
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3].astype(np.float32)
        gray_rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        lum = gray_rgb * (alpha / 255.0)
    elif raw.ndim == 3:
        lum = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        lum = raw.astype(np.float32)

    nz = np.where(lum > 25)
    if len(nz[0]) < 12:
        return []
    y1, y2 = int(nz[0].min()), int(nz[0].max()) + 1
    x1, x2 = int(nz[1].min()), int(nz[1].max()) + 1
    cropped = lum[y1:y2, x1:x2]
    ch, cw = cropped.shape[:2]
    side = max(ch, cw)
    sq = np.zeros((side, side), dtype=np.float32)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    sq[oy : oy + ch, ox : ox + cw] = cropped

    vecs: list[np.ndarray] = [compute_dbd_addon_zncc(lum, size=size, border_trim=0.0)]
    for fill in (0.76, 0.86, 0.96):
        canvas = np.zeros((64, 64), dtype=np.float32)
        d = max(16, int(round(64 * fill)))
        small = cv2.resize(sq, (d, d), interpolation=cv2.INTER_AREA)
        off = (64 - d) // 2
        canvas[off : off + d, off : off + d] = small
        vecs.append(compute_dbd_addon_zncc(canvas, size=size, border_trim=0.0))
    return vecs


def compute_dbd_power_zncc(gray_or_bgr: np.ndarray, size: int = 32, border_trim: float = 0.13) -> np.ndarray:
    """Mouse-badge-immune, red-border-trimmed white-stroke ZNCC for DBD Killer Power icons."""
    if gray_or_bgr.ndim == 3 and gray_or_bgr.shape[2] == 4:
        gray = gray_or_bgr[:, :, 3].astype(np.float32)
    elif gray_or_bgr.ndim == 3:
        hsv = cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2HSV)
        raw_w = np.clip(hsv[:, :, 2].astype(np.float32) - 0.80 * hsv[:, :, 1].astype(np.float32), 0.0, 255.0)
        bg = min(80.0, float(np.percentile(raw_w, 25)))
        gray = np.clip(raw_w - bg, 0.0, 255.0)
    else:
        gray = gray_or_bgr.astype(np.float32)

    h, w = gray.shape[:2]
    m = max(1, int(round(min(h, w) * border_trim))) if border_trim > 0 else 0
    inn = gray[m : max(m + 6, h - m), m : max(m + 6, w - m)] if m > 0 else gray
    resized = cv2.resize(inn, (size, size), interpolation=cv2.INTER_AREA)
    vec = resized[_POWER_MASK_32].ravel()
    vec -= vec.mean()
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-6 else np.zeros_like(vec)


def _render_dbd_power_scales(icon_path: Path, size: int = 32, include_mirror: bool = False) -> list[np.ndarray]:
    """Render official transparent DBD Killer Power PNG (white-stroke lum*alpha, native + 3 scales)."""
    try:
        raw = cv2.imdecode(np.fromfile(str(icon_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        return []
    if raw is None or raw.size == 0:
        return []
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3].astype(np.float32)
        gray_rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Weight RGB luminance by alpha to strip thick dark drop-shadow halos present on DBD Wiki Power PNGs!
        lum = gray_rgb * (alpha / 255.0)
    elif raw.ndim == 3:
        lum = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        lum = raw.astype(np.float32)

    nz = np.where(lum > 28)
    if len(nz[0]) < 16:
        return []
    y1, y2 = int(nz[0].min()), int(nz[0].max()) + 1
    x1, x2 = int(nz[1].min()), int(nz[1].max()) + 1
    cropped = lum[y1:y2, x1:x2]
    ch, cw = cropped.shape[:2]
    side = max(ch, cw)
    sq = np.zeros((side, side), dtype=np.float32)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    sq[oy : oy + ch, ox : ox + cw] = cropped

    variants: list[tuple[np.ndarray, np.ndarray]] = [(lum, sq)]
    if include_mirror:
        # Nemesis's in-game HUD T-Virus fist is horizontally mirrored while keeping the top-right I/II/III numeral!
        lh, lw = lum.shape[:2]
        mir_full = cv2.flip(lum, 1)
        mir_full[: int(lh * 0.32), : int(lw * 0.35)] = 0.0
        mir_full[: int(lh * 0.32), int(lw * 0.68) :] = lum[: int(lh * 0.32), int(lw * 0.68) :]
        mir_sq = cv2.flip(sq, 1)
        mir_sq[: int(side * 0.32), : int(side * 0.35)] = 0.0
        mir_sq[: int(side * 0.32), int(side * 0.68) :] = sq[: int(side * 0.32), int(side * 0.68) :]
        variants.append((mir_full, mir_sq))

    vecs: list[np.ndarray] = []
    for base_full, base_sq in variants:
        vecs.append(compute_dbd_power_zncc(base_full, size=size, border_trim=0.0))
        for fill in (0.80, 0.90, 0.98):
            canvas = np.zeros((size, size), dtype=np.float32)
            d = max(12, int(round(size * fill)))
            small = cv2.resize(base_sq, (d, d), interpolation=cv2.INTER_AREA)
            off = (size - d) // 2
            canvas[off : off + d, off : off + d] = small
            vecs.append(compute_dbd_power_zncc(canvas, size=size, border_trim=0.0))
    return vecs


def _extract_wiki_power_desc(body: str) -> str:
    """Extract clean official English Killer Power gameplay description from a DBD Wiki Powers tab panel."""
    # Remove heading and right-floating icon assembly box
    frag = re.sub(r'<h2[^>]*>.*?</h2>', '', body, count=1, flags=re.S | re.I)
    frag = re.sub(r'<div class="flex flexColumn floatRight">.*?</div>\s*</div>\s*</div>\s*</div>', '', frag, count=1, flags=re.S | re.I)
    # Remove flavour quote italic line at top (usually in <i><span ...>"..."</span></i>)
    frag = re.sub(r'^\s*(?:<p[^>]*>\s*</p>\s*)*<i>.*?</i>\s*(?:<br\s*/?>\s*)*', '', frag, count=1, flags=re.S | re.I)
    # Cut off before Trivia / Change Log / Patch History sections if present
    frag = re.split(r'<h[34][^>]*>', frag, maxsplit=1, flags=re.I)[0]
    frag = re.sub(r'<br\s*/?>', '\n', frag, flags=re.I)
    frag = re.sub(r'</li>', '\n', frag, flags=re.I)
    frag = re.sub(r'<li[^>]*>', '• ', frag, flags=re.I)
    frag = re.sub(r'</p>', '\n', frag, flags=re.I)
    frag = re.sub(r'<[^>]+>', '', frag)
    txt = html_lib.unescape(frag)
    lines = [re.sub(r'[ \t]+', ' ', ln).strip() for ln in txt.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("Main Article:")]
    # Keep a rich, readable gameplay summary (up to ~760 chars so tooltip fits crisply on screen!)
    out_lines: list[str] = []
    tot = 0
    for ln in lines:
        if tot + len(ln) > 760 and len(out_lines) >= 2:
            break
        out_lines.append(ln)
        tot += len(ln) + 1
    return "\n".join(out_lines)


def _fetch_dbd_killer_powers(client: httpx.Client) -> dict[str, dict[str, Any]]:
    """Fetch official Killer -> {icons: [(fn, url), ...], description: en_desc} for all 45 Killers from DBD Wiki."""
    out: dict[str, dict[str, Any]] = {}
    try:
        r = client.get(
            DBD_WIKI_API_URL,
            headers={"User-Agent": "DbdSkillHelper/1.0"},
            params={"action": "parse", "page": "Powers", "prop": "text", "format": "json"},
            timeout=20.0,
        )
        r.raise_for_status()
        html = r.json().get("parse", {}).get("text", {}).get("*", "")
    except Exception:
        return out
    if not html:
        return out

    id_to_name = dict(re.findall(r'aria-controls="([^"]+)"[^>]*>([^<]+)</a>', html))
    panels = re.findall(r'<article[^>]*id="([^"]+)"[^>]*>(.*?)</article>', html, flags=re.S)
    for pid, body in panels:
        kname = id_to_name.get(pid, "").strip()
        if not kname:
            continue
        raw_urls = re.findall(r'src="(/images/(?:thumb/)?(?:T_UI_)?[Ii]conPowers_[^"]+)"', body)
        icons: list[tuple[str, str]] = []
        seen: set[str] = set()
        for u in raw_urls:
            u_noq = u.split("?")[0]
            m = re.match(r'^/images/thumb/((?:T_UI_)?[Ii]conPowers_[^/]+\.png)/', u_noq)
            fn = m.group(1) if m else u_noq.rsplit("/", 1)[-1]
            if fn not in seen:
                seen.add(fn)
                icons.append((fn, f"https://deadbydaylight.wiki.gg/images/{fn}"))
        desc = _extract_wiki_power_desc(body)
        if icons or desc:
            out[kname] = {"icons": icons, "description": desc}
    return out


def _make_diamond_mask(size: int = 32, radius_frac: float = 0.86) -> np.ndarray:
    """Boolean L1-diamond mask strictly inside a DBD rotated-square Perk icon."""
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    r = c * radius_frac
    return (np.abs(xx - c) + np.abs(yy - c)) <= r


# Strict inner diamond (0.76) excludes DBD's 3 white '///' tier ticks at top-right & outer purple frame!
_DIAMOND_MASK_32 = _make_diamond_mask(32, 0.76)


def compute_dbd_perk_zncc(gray_or_bgr: np.ndarray, size: int = 32) -> np.ndarray:
    """Diamond-masked zero-mean unit-norm white-stroke ZNCC for DBD Perks (100% tier-color & fog invariant!)."""
    if gray_or_bgr.ndim == 3 and gray_or_bgr.shape[2] == 4:
        alpha = gray_or_bgr[:, :, 3].astype(np.float32)
        gray = alpha
    elif gray_or_bgr.ndim == 3:
        # Subtract saturation from value (V - 0.85 * S) + strip ambient bright snow/fog haze floor -> pure black bg!
        hsv = cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2HSV)
        raw_w = np.clip(hsv[:, :, 2].astype(np.float32) - 0.85 * hsv[:, :, 1].astype(np.float32), 0.0, 255.0)
        bg = min(78.0, float(np.percentile(raw_w, 25)))
        gray = np.clip(raw_w - bg, 0.0, 255.0)
    else:
        gray = gray_or_bgr.astype(np.float32)

    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    vec = resized[_DIAMOND_MASK_32].ravel()
    vec -= vec.mean()
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-6 else np.zeros_like(vec)


def compute_dbd_item_zncc(gray_or_bgr: np.ndarray, size: int = 32) -> np.ndarray:
    """Inner-square zero-mean unit-norm white-stroke ZNCC for DBD Items & Add-ons (rarity-color invariant!)."""
    if gray_or_bgr.ndim == 3 and gray_or_bgr.shape[2] == 4:
        gray = gray_or_bgr[:, :, 3].astype(np.float32)
    elif gray_or_bgr.ndim == 3:
        # Subtract colored rarity fill + strip bright fog haze floor so pure-white item art pops on pure black!
        hsv = cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2HSV)
        raw_w = np.clip(hsv[:, :, 2].astype(np.float32) - 0.65 * hsv[:, :, 1].astype(np.float32), 0.0, 255.0)
        bg = min(75.0, float(np.percentile(raw_w, 25)))
        gray = np.clip(raw_w - bg, 0.0, 255.0)
    else:
        gray = gray_or_bgr.astype(np.float32)

    h, w = gray.shape[:2]
    m = max(1, int(min(h, w) * 0.06))
    inn = gray[m : max(m + 4, h - m), m : max(m + 4, w - m)]
    resized = cv2.resize(inn, (size, size), interpolation=cv2.INTER_AREA).ravel()
    resized -= resized.mean()
    n = float(np.linalg.norm(resized))
    return resized / n if n > 1e-6 else np.zeros_like(resized)


def _render_dbd_alpha_scales(icon_path: Path, is_perk: bool, size: int = 32) -> list[np.ndarray]:
    """Render official transparent DBD icon PNG at 3 slight fill ratios matching in-game HUD padding."""
    try:
        raw = cv2.imdecode(np.fromfile(str(icon_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        return []
    if raw is None or raw.size == 0:
        return []
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3].astype(np.float32)
    elif raw.ndim == 3:
        alpha = raw.max(axis=2).astype(np.float32)
    else:
        alpha = raw.astype(np.float32)

    nz = np.where(alpha > 25)
    if len(nz[0]) < 12:
        return []
    y1, y2 = int(nz[0].min()), int(nz[0].max()) + 1
    x1, x2 = int(nz[1].min()), int(nz[1].max()) + 1
    cropped = alpha[y1:y2, x1:x2]
    ch, cw = cropped.shape[:2]
    side = max(ch, cw)
    sq = np.zeros((side, side), dtype=np.float32)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    sq[oy : oy + ch, ox : ox + cw] = cropped

    vecs: list[np.ndarray] = []
    if is_perk:
        # Include the native un-cropped official PNG frame directly (preserves exact vertical/asymmetric placement
        # inside DBD's diamond for hooks/skulls like Pain Resonance!) alongside centered scale variants.
        vecs.append(compute_dbd_perk_zncc(alpha, size=size))
    fills = (0.66, 0.76) if is_perk else (0.72, 0.82, 0.90)
    for fill in fills:
        canvas = np.zeros((size, size), dtype=np.float32)
        d = max(10, int(round(size * fill)))
        small = cv2.resize(sq, (d, d), interpolation=cv2.INTER_AREA)
        off = (size - d) // 2
        canvas[off : off + d, off : off + d] = small
        if is_perk:
            vecs.append(compute_dbd_perk_zncc(canvas, size=size))
        else:
            vecs.append(compute_dbd_item_zncc(canvas, size=size))
    return vecs


def _batch_translate_en_to_zh(texts: list[str], client: httpx.Client) -> list[str]:
    """Translate a list of short English DBD texts to Simplified Chinese via chunked gtx endpoint."""
    if not texts:
        return []
    out = list(texts)
    # Chunk strings separated by a unique marker so ~12 strings translate per single HTTP call!
    SEP = "\n@@DBDSEP@@\n"
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_len = 0
    for idx, t in enumerate(texts):
        tl = len(t) + len(SEP)
        if cur and (cur_len + tl > 2600 or len(cur) >= 12):
            chunks.append(cur)
            cur = []
            cur_len = 0
        cur.append(idx)
        cur_len += tl
    if cur:
        chunks.append(cur)

    def _tr_chunk(indices: list[int]) -> tuple[list[int], Optional[list[str]]]:
        joined = SEP.join(texts[i] for i in indices)
        try:
            r = client.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": "en", "tl": "zh-CN", "dt": "t", "q": joined},
                timeout=12.0,
            )
            if r.status_code != 200:
                return indices, None
            data = r.json()
            full_zh = "".join(seg[0] for seg in (data[0] or []) if seg and seg[0])
            parts = [p.strip() for p in re.split(r"\s*@@\s*DBDSEP\s*@@\s*", full_zh, flags=re.I)]
            if len(parts) == len(indices):
                return indices, parts
        except Exception:
            pass
        return indices, None

    with ThreadPoolExecutor(max_workers=6) as pool:
        for indices, parts in pool.map(_tr_chunk, chunks):
            if parts is not None:
                for i, zh in zip(indices, parts):
                    if zh:
                        out[i] = zh
            else:
                # Fallback: translate each failed chunk item individually so no English slips through!
                for i in indices:
                    try:
                        r = client.get(
                            "https://translate.googleapis.com/translate_a/single",
                            params={"client": "gtx", "sl": "en", "tl": "zh-CN", "dt": "t", "q": texts[i]},
                            timeout=12.0,
                        )
                        if r.status_code == 200:
                            data = r.json()
                            zh_one = "".join(seg[0] for seg in (data[0] or []) if seg and seg[0])
                            if zh_one:
                                out[i] = zh_one
                    except Exception:
                        pass
    return out


class DbdDataStore:
    """Local database, icon cache, and silhouette indices for 黎明杀机 (Dead by Daylight)."""

    _shared_instance: Optional["DbdDataStore"] = None

    @classmethod
    def get_shared(cls) -> "DbdDataStore":
        if cls._shared_instance is None:
            cls._shared_instance = cls()
        return cls._shared_instance

    def __init__(self) -> None:
        self.root = get_game_data_dir("dbd")
        self.icons_dir = self.root / "icons"
        for sub in ("perks", "items", "addons", "powers", "survivors"):
            (self.icons_dir / sub).mkdir(parents=True, exist_ok=True)

        self.db_json_path = self.root / "dbd_db_zh.json"
        self.sync_meta_path = self.root / "sync_meta.json"
        self.perk_index_path = self.root / "perk_index.npz"
        self.item_index_path = self.root / "item_index.npz"
        self.addon_index_path = self.root / "addon_index.npz"
        self.killer_addon_index_path = self.root / "killer_addon_index.npz"
        self.killer_power_index_path = self.root / "killer_power_index.npz"
        self.survivor_index_path = self.root / "survivor_index.npz"

        self.patch: str = ""
        self.perks_by_id: dict[str, AbilityInfo] = {}
        self.perk_role_by_id: dict[str, str] = {}
        self.perk_en_by_id: dict[str, str] = {}
        self.items_by_short: dict[str, ItemInfo] = {}
        self.item_rarity_by_short: dict[str, str] = {}
        self.item_type_by_short: dict[str, str] = {}
        self.addons_by_short: dict[str, ItemInfo] = {}
        self.addon_rarity_by_short: dict[str, str] = {}
        self.addon_role_by_short: dict[str, str] = {}
        self.addon_killer_by_short: dict[str, str] = {}
        self.addon_power_by_short: dict[str, str] = {}
        self.killer_power_icons: dict[str, list[str]] = {}
        self.power_icon_by_killer: dict[str, str] = {}
        self.power_name_by_killer: dict[str, str] = {}
        self.power_desc_by_killer: dict[str, str] = {}
        self.survivors_by_id: dict[int, HeroInfo] = {}
        self.survivor_id_by_slug: dict[str, int] = {}

        self.perk_index = FeatureIndex()
        self.item_index = FeatureIndex()
        self.addon_index = FeatureIndex()
        self.killer_addon_index = FeatureIndex()
        self.killer_power_index = FeatureIndex()
        self.survivor_index = FeatureIndex()

    def is_ready(self) -> bool:
        return (
            self.db_json_path.exists()
            and self.perk_index_path.exists()
            and self.item_index_path.exists()
            and len(self.perks_by_id) > 0
        )

    def get_sync_meta(self) -> dict[str, Any]:
        if not self.sync_meta_path.exists():
            return {}
        try:
            d = json.loads(self.sync_meta_path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def _save_sync_meta(self) -> None:
        meta = {
            "patch": self.patch,
            "perk_count": len(self.perks_by_id),
            "item_count": len(self.items_by_short),
            "addon_count": len(self.addons_by_short),
            "last_synced_ts": int(time.time()),
        }
        try:
            self.sync_meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def check_for_updates(self, max_age_days: float = 7.0) -> tuple[bool, str, bool]:
        meta = self.get_sync_meta()
        saved_patch = str(meta.get("patch", ""))
        last_ts = float(meta.get("last_synced_ts", 0) or 0)
        try:
            with httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, timeout=8.0, follow_redirects=True) as client:
                r = client.get(DBD_META_URL)
                r.raise_for_status()
                live_patch = str(r.json().get("patch", ""))
        except Exception:
            return False, "", False

        if live_patch and saved_patch and live_patch != saved_patch:
            return True, f"检测到黎明杀机新版本（v{saved_patch} → v{live_patch}）", False
        if last_ts > 0 and (time.time() - last_ts) >= max_age_days * 86400.0:
            return True, "例行检查黎明杀机最新技能、物品与配件数据", False
        return False, "", False

    def load(self) -> bool:
        if not self.db_json_path.exists():
            return False
        try:
            db = json.loads(self.db_json_path.read_text(encoding="utf-8"))
            self.patch = str(db.get("patch", ""))
            self._populate_from_db_dict(db)
            p_ok = self.perk_index.load_npz(self.perk_index_path)
            i_ok = self.item_index.load_npz(self.item_index_path)
            a_ok = (not self.addons_by_short) or self.addon_index.load_npz(self.addon_index_path)
            has_k_addons = any(r == "killer" for r in self.addon_role_by_short.values())
            ka_ok = (not has_k_addons) or self.killer_addon_index.load_npz(self.killer_addon_index_path)
            kp_ok = (not self.killer_power_icons) or self.killer_power_index.load_npz(self.killer_power_index_path)
            sv_ok = (not self.survivors_by_id) or self.survivor_index.load_npz(self.survivor_index_path)
            p_dim_ok = self.perk_index.matrix is not None and self.perk_index.matrix.shape[1] == int(_DIAMOND_MASK_32.sum())
            a_dim_ok = (not self.addons_by_short) or (
                self.addon_index.matrix is not None and self.addon_index.matrix.shape[1] == int(_ADDON_PLUS_MASK_28.sum()) * 2
            )
            ka_dim_ok = (not has_k_addons) or (
                self.killer_addon_index.matrix is not None
                and self.killer_addon_index.matrix.shape[1] == int(_ADDON_PLUS_MASK_28.sum()) * 2
            )
            sv_dim_ok = (not self.survivors_by_id) or (
                self.survivor_index.matrix is not None
                and self.survivor_index.matrix.shape[1] == int(_SURV_OVAL_MASK_28.sum()) * 3
            )
            if not (p_ok and i_ok and a_ok and ka_ok and kp_ok and sv_ok and p_dim_ok and a_dim_ok and ka_dim_ok and sv_dim_ok):
                self.rebuild_indices()
            return len(self.perks_by_id) > 0
        except Exception:
            return False

    def _populate_from_db_dict(self, db: dict[str, Any]) -> None:
        self.perks_by_id.clear()
        self.perk_role_by_id.clear()
        self.perk_en_by_id.clear()
        self.items_by_short.clear()
        self.item_rarity_by_short.clear()
        self.item_type_by_short.clear()
        self.addons_by_short.clear()
        self.addon_rarity_by_short.clear()
        self.addon_role_by_short.clear()
        self.addon_killer_by_short.clear()
        self.addon_power_by_short.clear()
        self.killer_power_icons.clear()
        self.power_icon_by_killer.clear()
        self.power_name_by_killer.clear()
        self.power_desc_by_killer.clear()
        self.survivors_by_id.clear()
        self.survivor_id_by_slug.clear()

        for idx, pd in enumerate(db.get("perks", [])):
            pid = str(pd["id"])
            role = str(pd.get("role", "survivor"))
            role_zh = "杀手技能" if role == "killer" else "逃生者技能"
            char_name = str(pd.get("character", "") or "通用")
            en_name = str(pd.get("english_name", ""))
            zh_name = str(pd.get("name", en_name))
            ab = AbilityInfo(
                id=300000 + idx,
                internal_name=pid,
                name=zh_name,
                hero_id=0,
                hero_name=f"{role_zh} · {char_name}",
                description=str(pd.get("description", "")),
                damage_type=role_zh,
                icon_path=str(self.icons_dir / "perks" / f"{pid}.png"),
            )
            self.perks_by_id[pid] = ab
            self.perk_role_by_id[pid] = role
            self.perk_en_by_id[pid] = en_name

        for idx, idict in enumerate(db.get("items", [])):
            sn = str(idict["id"])
            rar = str(idict.get("rarity", "common"))
            itype = str(idict.get("item_type", ""))
            it = ItemInfo(
                id=400000 + idx,
                internal_name=sn,
                short_name=sn,
                name=str(idict["name"]),
                english_name=str(idict.get("english_name", "")),
                cost=0,
                neutral_tier=-1,
                description=str(idict.get("description", "")),
                lore=str(idict.get("quote", "")),
                stats=[
                    f"类型：{ITEM_TYPE_ZH.get(itype, itype or '物品')}",
                    f"稀有度：{RARITY_ZH.get(rar, rar)}",
                ],
                icon_path=str(self.icons_dir / "items" / f"{sn}.png"),
            )
            self.items_by_short[sn] = it
            self.item_rarity_by_short[sn] = rar
            self.item_type_by_short[sn] = itype

        for idx, adict in enumerate(db.get("addons", [])):
            sn = str(adict["id"])
            rar = str(adict.get("rarity", "common"))
            role = str(adict.get("role", "survivor"))
            parent = str(adict.get("parent", ""))
            killer = str(adict.get("killer", ""))
            power = str(adict.get("power", ""))
            role_zh = "杀手配件" if role == "killer" else "物品配件"
            stats = [f"类型：{role_zh}", f"稀有度：{RARITY_ZH.get(rar, rar)}"]
            if killer:
                stats.append(f"杀手：{killer}")
            if power or parent:
                stats.append(f"适用：{power or parent}")
            it = ItemInfo(
                id=500000 + idx,
                internal_name=sn,
                short_name=sn,
                name=str(adict["name"]),
                english_name=str(adict.get("english_name", "")),
                cost=0,
                neutral_tier=-1,
                description=str(adict.get("description", "")),
                lore=str(adict.get("quote", "")),
                stats=stats,
                icon_path=str(self.icons_dir / "addons" / f"{sn}.png"),
            )
            self.addons_by_short[sn] = it
            self.addon_rarity_by_short[sn] = rar
            self.addon_role_by_short[sn] = role
            self.addon_killer_by_short[sn] = killer
            self.addon_power_by_short[sn] = power or parent
            if killer and power and killer not in self.power_name_by_killer:
                self.power_name_by_killer[killer] = power

        for prow in db.get("powers", []):
            kn = str(prow.get("killer") or "").strip()
            fns = [str(x) for x in prow.get("icons", []) if x]
            pdesc = str(prow.get("description") or "").strip()
            if not kn:
                continue
            if pdesc:
                self.power_desc_by_killer[kn] = pdesc
            if fns:
                self.killer_power_icons[kn] = fns
                for fn in fns:
                    fp = self.icons_dir / "powers" / fn
                    if fp.exists():
                        self.power_icon_by_killer[kn] = str(fp)
                        break

        for idx, srow in enumerate(db.get("survivors", [])):
            slug = str(srow.get("id") or "").strip()
            if not slug:
                continue
            sid = 600001 + idx
            en_name = str(srow.get("english_name") or srow.get("name") or slug)
            zh_name = SURVIVOR_NAME_ZH.get(en_name) or str(srow.get("name") or en_name)
            perk_ids = [str(pid) for pid in srow.get("perks", []) if str(pid) in self.perks_by_id]
            abilities = [self.perks_by_id[pid] for pid in perk_ids]
            p_path = str(self.icons_dir / "survivors" / f"{slug}.png")
            hero = HeroInfo(
                id=sid,
                internal_name=slug,
                short_name=slug,
                name=zh_name,
                english_name=en_name,
                primary_attr="逃生者 · 黎明杀机",
                attack_type=f"{len(abilities)} 个专属传承技能",
                portrait_path=p_path,
                icon_path=p_path,
                abilities=abilities,
            )
            self.survivors_by_id[sid] = hero
            self.survivor_id_by_slug[slug] = sid

    def rebuild_indices(self, progress_cb: Optional[Callable[[int, int, str], None]] = None) -> None:
        if progress_cb:
            progress_cb(75, 100, "正在构建黎明杀机技能菱形视觉索引...")
        perk_entries: list[tuple[str, np.ndarray]] = []
        for pid, ab in self.perks_by_id.items():
            for vec in _render_dbd_alpha_scales(Path(ab.icon_path), is_perk=True, size=32):
                perk_entries.append((pid, vec))
        self.perk_index.build(perk_entries)
        self.perk_index.save_npz(self.perk_index_path)

        if progress_cb:
            progress_cb(86, 100, "正在构建黎明杀机物品视觉索引...")
        item_entries: list[tuple[str, np.ndarray]] = []
        for sn, it in self.items_by_short.items():
            for vec in _render_dbd_alpha_scales(Path(it.icon_path), is_perk=False, size=32):
                item_entries.append((sn, vec))
        self.item_index.build(item_entries)
        self.item_index.save_npz(self.item_index_path)

        if progress_cb:
            progress_cb(94, 100, "正在构建黎明杀机配件视觉索引...")
        surv_addon_entries: list[tuple[str, np.ndarray]] = []
        killer_addon_entries: list[tuple[str, np.ndarray]] = []
        for sn, it in self.addons_by_short.items():
            role = self.addon_role_by_short.get(sn, "survivor")
            target_list = killer_addon_entries if role == "killer" else surv_addon_entries
            for vec in _render_dbd_addon_scales(Path(it.icon_path), size=28):
                target_list.append((sn, vec))
        if surv_addon_entries:
            self.addon_index.build(surv_addon_entries)
            self.addon_index.save_npz(self.addon_index_path)
        if killer_addon_entries:
            self.killer_addon_index.build(killer_addon_entries)
            self.killer_addon_index.save_npz(self.killer_addon_index_path)

        killer_power_entries: list[tuple[str, np.ndarray]] = []
        for kn, fns in self.killer_power_icons.items():
            for fn in fns:
                fp = self.icons_dir / "powers" / fn
                if not fp.exists():
                    continue
                for vec in _render_dbd_power_scales(fp, size=32, include_mirror=(kn == "The Nemesis")):
                    killer_power_entries.append((kn, vec))
        if killer_power_entries:
            self.killer_power_index.build(killer_power_entries)
            self.killer_power_index.save_npz(self.killer_power_index_path)

        survivor_entries: list[tuple[int, np.ndarray]] = []
        for sid, hero in self.survivors_by_id.items():
            for vec in _render_dbd_survivor_scales(Path(hero.portrait_path), size=28):
                survivor_entries.append((sid, vec))
        if survivor_entries:
            self.survivor_index.build(survivor_entries)
            self.survivor_index.save_npz(self.survivor_index_path)

        if progress_cb:
            progress_cb(100, 100, "黎明杀机视觉索引构建完成")

    def sync_from_official(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force_icons: bool = False,
    ) -> tuple[bool, str]:
        """Download latest DBD Perks (339), Items (38), Survivor Add-ons & PNG icons + build Chinese DB."""
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        try:
            if progress_cb:
                progress_cb(4, 100, "正在拉取黎明杀机最新章节技能、物品与配件数据...")
            with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
                meta = client.get(DBD_META_URL).json()
                raw_perks = client.get(DBD_PERKS_URL).json()
                raw_items = client.get(DBD_ITEMS_URL).json()
                raw_addons = client.get(DBD_ADDONS_URL).json()
                raw_survivors = client.get(DBD_SURVIVORS_URL).json()
                raw_powers = _fetch_dbd_killer_powers(client)
        except Exception as exc:
            return False, f"拉取黎明杀机数据失败: {exc}"

        patch = str(meta.get("patch") or "")
        # Load existing translations so incremental updates never re-translate unchanged entries!
        prev_zh_names: dict[str, str] = {}
        prev_zh_descs: dict[str, str] = {}
        if self.db_json_path.exists():
            try:
                old = json.loads(self.db_json_path.read_text(encoding="utf-8"))
                for sec in ("perks", "items", "addons"):
                    for row in old.get(sec, []):
                        k = f"{sec}:{row.get('id')}"
                        if row.get("name"):
                            prev_zh_names[k] = str(row["name"])
                        if row.get("description"):
                            prev_zh_descs[k] = str(row["description"])
                for row in old.get("powers", []):
                    kn = str(row.get("killer") or "")
                    if kn and row.get("description"):
                        prev_zh_descs[f"powers:{kn}"] = str(row["description"])
            except Exception:
                pass

        surv_addons = [a for a in raw_addons if str(a.get("role", "")).lower() == "survivor"]
        killer_addons = [a for a in raw_addons if str(a.get("role", "")).lower() == "killer"]
        # Include ALL survivor item add-ons (54) + ALL killer add-ons (~900 across all 45 killers!)
        selected_addons = surv_addons + killer_addons

        dl_tasks: dict[Path, str] = {}
        to_tr_keys: list[str] = []
        to_tr_texts: list[str] = []

        perks_out: list[dict[str, Any]] = []
        for row in raw_perks:
            pid = str(row.get("id") or "").strip()
            en_name = str(row.get("name") or "").strip()
            if not pid or not en_name:
                continue
            en_desc = str(row.get("description") or "").strip()
            k_prev = f"perks:{pid}"
            zh_name = CANONICAL_PERK_ZH.get(en_name) or prev_zh_names.get(k_prev, "")
            zh_desc = prev_zh_descs.get(k_prev, "")
            if not zh_name:
                to_tr_keys.append(f"pn:{pid}")
                to_tr_texts.append(en_name)
            if not zh_desc and en_desc:
                to_tr_keys.append(f"pd:{pid}")
                to_tr_texts.append(en_desc)
            perks_out.append(
                {
                    "id": pid,
                    "name": zh_name or en_name,
                    "english_name": en_name,
                    "role": str(row.get("role") or "survivor"),
                    "character": str(row.get("character") or "通用"),
                    "description": zh_desc or en_desc,
                }
            )
            ic_rel = row.get("icon", {}).get("local", "") if isinstance(row.get("icon"), dict) else ""
            if ic_rel:
                tp = self.icons_dir / "perks" / f"{pid}.png"
                if force_icons or not tp.exists():
                    dl_tasks[tp] = f"{DBD_RAW_BASE}{ic_rel}"

        items_out: list[dict[str, Any]] = []
        for row in raw_items:
            iid = str(row.get("id") or "").strip()
            en_name = str(row.get("name") or "").strip()
            if not iid or not en_name:
                continue
            en_desc = str(row.get("description") or "").strip()
            k_prev = f"items:{iid}"
            zh_name = CANONICAL_ITEM_ZH.get(en_name) or prev_zh_names.get(k_prev, "")
            zh_desc = prev_zh_descs.get(k_prev, "")
            if not zh_name:
                to_tr_keys.append(f"in:{iid}")
                to_tr_texts.append(en_name)
            if not zh_desc and en_desc:
                to_tr_keys.append(f"id:{iid}")
                to_tr_texts.append(en_desc)
            items_out.append(
                {
                    "id": iid,
                    "name": zh_name or en_name,
                    "english_name": en_name,
                    "item_type": str(row.get("type") or ""),
                    "rarity": str(row.get("rarity") or "common"),
                    "description": zh_desc or en_desc,
                    "quote": str(row.get("quote") or ""),
                }
            )
            ic_rel = row.get("icon", {}).get("local", "") if isinstance(row.get("icon"), dict) else ""
            if ic_rel:
                tp = self.icons_dir / "items" / f"{iid}.png"
                if force_icons or not tp.exists():
                    dl_tasks[tp] = f"{DBD_RAW_BASE}{ic_rel}"

        addons_out: list[dict[str, Any]] = []
        for row in selected_addons:
            aid = str(row.get("id") or "").strip()
            en_name = str(row.get("name") or "").strip()
            if not aid or not en_name:
                continue
            en_desc = str(row.get("description") or "").strip()
            k_prev = f"addons:{aid}"
            zh_name = prev_zh_names.get(k_prev, "")
            zh_desc = prev_zh_descs.get(k_prev, "")
            if not zh_name:
                to_tr_keys.append(f"an:{aid}")
                to_tr_texts.append(en_name)
            if not zh_desc and en_desc:
                to_tr_keys.append(f"ad:{aid}")
                to_tr_texts.append(en_desc)
            addons_out.append(
                {
                    "id": aid,
                    "name": zh_name or en_name,
                    "english_name": en_name,
                    "role": str(row.get("role") or "survivor"),
                    "parent": str(row.get("power") or row.get("killer") or ""),
                    "killer": str(row.get("killer") or ""),
                    "power": str(row.get("power") or ""),
                    "rarity": str(row.get("rarity") or "common"),
                    "description": zh_desc or en_desc,
                    "quote": str(row.get("quote") or ""),
                }
            )
            ic_rel = row.get("icon", {}).get("local", "") if isinstance(row.get("icon"), dict) else ""
            if ic_rel:
                tp = self.icons_dir / "addons" / f"{aid}.png"
                if force_icons or not tp.exists():
                    dl_tasks[tp] = f"{DBD_RAW_BASE}{ic_rel}"

        powers_out: list[dict[str, Any]] = []
        for kn, pdata in sorted(raw_powers.items()):
            fns: list[str] = []
            for fn, url in pdata.get("icons", []):
                fns.append(fn)
                tp = self.icons_dir / "powers" / fn
                if force_icons or not tp.exists():
                    dl_tasks[tp] = url
            en_pdesc = str(pdata.get("description") or "").strip()
            zh_pdesc = prev_zh_descs.get(f"powers:{kn}", "")
            if not zh_pdesc and en_pdesc:
                to_tr_keys.append(f"pwd:{kn}")
                to_tr_texts.append(en_pdesc)
            if fns or en_pdesc:
                powers_out.append({"killer": kn, "icons": fns, "description": zh_pdesc or en_pdesc})

        survivors_out: list[dict[str, Any]] = []
        for row in raw_survivors:
            slug = str(row.get("id") or "").strip()
            en_name = str(row.get("name") or "").strip()
            if not slug or not en_name:
                continue
            zh_name = SURVIVOR_NAME_ZH.get(en_name, en_name)
            survivors_out.append(
                {
                    "id": slug,
                    "name": zh_name,
                    "english_name": en_name,
                    "perks": [str(p) for p in row.get("perks", []) if p],
                }
            )
            p_rel = row.get("portrait", {}).get("local", "") if isinstance(row.get("portrait"), dict) else ""
            if p_rel:
                tp = self.icons_dir / "survivors" / f"{slug}.png"
                if force_icons or not tp.exists():
                    dl_tasks[tp] = f"{DBD_RAW_BASE}{p_rel}"

        # Batch translate missing Simplified Chinese names & descriptions concurrently
        if to_tr_texts:
            if progress_cb:
                progress_cb(15, 100, f"正在中文化黎明杀机技能、力量与配件说明 ({len(to_tr_texts)} 条)...")
            with httpx.Client(headers=headers, timeout=14.0, follow_redirects=True) as client:
                translated = _batch_translate_en_to_zh(to_tr_texts, client)
            tr_map = dict(zip(to_tr_keys, translated))
            for p_obj in perks_out:
                pid = p_obj["id"]
                if f"pn:{pid}" in tr_map:
                    p_obj["name"] = tr_map[f"pn:{pid}"]
                if f"pd:{pid}" in tr_map:
                    p_obj["description"] = tr_map[f"pd:{pid}"]
            for i_obj in items_out:
                iid = i_obj["id"]
                if f"in:{iid}" in tr_map:
                    i_obj["name"] = tr_map[f"in:{iid}"]
                if f"id:{iid}" in tr_map:
                    i_obj["description"] = tr_map[f"id:{iid}"]
            for a_obj in addons_out:
                aid = a_obj["id"]
                if f"an:{aid}" in tr_map:
                    a_obj["name"] = tr_map[f"an:{aid}"]
                if f"ad:{aid}" in tr_map:
                    a_obj["description"] = tr_map[f"ad:{aid}"]
            for pw_obj in powers_out:
                kn = pw_obj["killer"]
                if f"pwd:{kn}" in tr_map:
                    pw_obj["description"] = tr_map[f"pwd:{kn}"]

        # Concurrent icon download
        if dl_tasks:
            total_dl = len(dl_tasks)
            done_dl = 0

            def _dl_one(pair: tuple[Path, str]) -> bool:
                target, url = pair
                target.parent.mkdir(parents=True, exist_ok=True)
                dl_headers = {"User-Agent": "DbdSkillHelper/1.0"} if "wiki.gg" in url else headers
                try:
                    with httpx.Client(headers=dl_headers, timeout=14.0, follow_redirects=True) as c:
                        resp = c.get(url)
                        if resp.status_code == 200 and len(resp.content) > 120:
                            target.write_bytes(resp.content)
                            return True
                except Exception:
                    return False
                return False

            with ThreadPoolExecutor(max_workers=24) as pool:
                futs = [pool.submit(_dl_one, kv) for kv in dl_tasks.items()]
                for fut in as_completed(futs):
                    done_dl += 1
                    if progress_cb and (done_dl % 25 == 0 or done_dl == total_dl):
                        progress_cb(
                            30 + int(42 * done_dl / max(1, total_dl)),
                            100,
                            f"正在下载黎明杀机技能与物品图标 ({done_dl}/{total_dl})...",
                        )

        db_dict = {
            "patch": patch,
            "perks": perks_out,
            "items": items_out,
            "addons": addons_out,
            "powers": powers_out,
            "survivors": survivors_out,
        }
        self.patch = patch
        self.db_json_path.write_text(json.dumps(db_dict, ensure_ascii=False, indent=2), encoding="utf-8")
        self._populate_from_db_dict(db_dict)
        self.rebuild_indices(progress_cb=progress_cb)
        self._save_sync_meta()

        msg = (
            f"黎明杀机 v{patch} 同步完成！{len(self.perks_by_id)} 个技能 / "
            f"{len(self.items_by_short)} 件物品 / {len(self.addons_by_short)} 个配件。"
        )
        return True, msg
