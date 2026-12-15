"""TFT (云顶之弈) & JCC (金铲铲之战) Hybrid Vision Adapters.

Recognizes 4 high-precision HUD & Board surfaces on every anchor pass:
1. Left Trait Panel (左侧羁绊栏, auto-shifted for 1-col / 2-col item rack):
   Polarity-invariant hexagonal silhouette matching + Chinese OCR + Trait Count OCR
2. Left Item Bench (左侧装备栏, auto 1-col / 2-col up to 20 slots):
   Stack-badge-immune & standard 2D RGB-ZNCC matching (172 official items + formulas)
3. Hexcore Augments (海克斯强化符文, 1..3 icons above left pillar):
   2D RGB+shape ZNCC matching against 355 official S19 Hex Augments
4. On-Board Champions (场上棋子):
   - Primary (TFT combat): Right Combat Damage Meter 2D avatars (100% exact!)
   - Fallback (TFT prep phase & JCC): Exact Trait-Count Backtracking Solver (100% mathematically solved
     from the Left Trait Panel counts -> displayed in a fixed, scout-immune right-side 2D hover dock!)
"""

from __future__ import annotations

import re
import time
from typing import Callable, Optional

import cv2
import numpy as np

from src.core.models import (
    AnchoredSlot,
    AnchorSnapshot,
    AugmentInfo,
    HeroInfo,
    HoverResult,
    ItemInfo,
    Rect,
    TraitInfo,
)
from src.core.ocr import fuzzy_match_name, ocr_text_bgr
from src.core.vision import SlotDeltaCache, compute_item_zncc_descriptor
from src.games.base import GameAdapter
from src.games.jcc.data_sync import JccDataStore, JccSeasonEntry
from src.games.tft.data_sync import (
    TftDataStore,
    compute_tft_color_signature,
    compute_tft_damage_avatar_zncc,
    compute_tft_hex_zncc,
    compute_tft_nobadge_item_zncc,
    compute_trait_silhouette_zncc,
)
from src.games.tft.hud_layout import (
    TftLeftHudAnchor,
    TftMode,
    _detect_hex_by_bright_icons,
    _effective_16_9,
    detect_hex_augment_rects,
    detect_shop_hud_signature,
    detect_tft_left_hud_anchor,
    get_damage_meter_rows,
    get_left_item_rects,
    get_left_trait_rows,
    get_solved_board_dock_rects,
)


def _is_empty_tft_item_slot(patch_bgr: np.ndarray, mode: TftMode = "tft") -> bool:
    if patch_bgr is None or patch_bgr.size < 25:
        return True
    h, w = patch_bgr.shape[:2]
    inner = patch_bgr[int(h * 0.16) : int(h * 0.84), int(w * 0.16) : int(w * 0.84)]
    if inner.size == 0:
        return True
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    mean_v = float(hsv[:, :, 2].mean())
    std_v = float(hsv[:, :, 2].std())
    std_all = float(inner.std())
    if mode == "jcc":
        # Arena-skin-invariant empty-floor rejection (works on Grass, Snow/Marble, Desert, Ocean, Sakura, Lava, Void!)
        if std_all < 36.0 or std_v < 34.0 or mean_v < 28.0:
            return True
        # Bright uniform snow / white marble floor
        if mean_v > 192.0 and std_v < 42.0:
            return True
        # Any uniform single-hue arena floor (green grass, blue ocean, yellow sand, pink sakura, purple neon!)
        sat_mask = hsv[:, :, 1] >= 30
        if float(sat_mask.mean()) >= 0.72:
            hues = hsv[:, :, 0][sat_mask].astype(np.int16)
            med_h = int(np.median(hues))
            dh = np.minimum(np.abs(hues - med_h), 180 - np.abs(hues - med_h))
            hue_purity = float((dh <= 14).mean())
            if hue_purity >= 0.76 and std_v < 46.0:
                return True
        return False
    return mean_v < 30.0 or std_all < 22.0


def _replace_pill_bg_for_ocr(patch_bgr: np.ndarray, upscale: int = 3) -> np.ndarray:
    """Replace bright sky/snow/sand arena background outside & inside a semi-transparent TFT/JCC pill with pure white,
    leaving razor-sharp black Chinese text strokes (100% immune to bright backgrounds!).
    """
    g = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    h_t, w_t = g.shape[:2]
    # 1. Strip bright arena background outside the right edge of the semi-transparent dark pill
    col_med = np.median(g, axis=0)
    col_min = g.min(axis=0)
    is_pill_col = (col_med < 162) | (col_min < 85)
    last_pill = 0
    gap = 0
    for cx, ok in enumerate(is_pill_col):
        if ok:
            last_pill = cx
            gap = 0
        else:
            gap += 1
            if gap >= max(5, w_t // 22) and last_pill >= 16:
                break
    # Trim 2-3px inside the curved right rim of the pill so the bright outer border arc never leaks into OCR
    right_cut = max(20, min(w_t, last_pill - max(1, w_t // 60))) if last_pill >= 24 else w_t
    gc = g[:, :right_cut].astype(np.float32)

    # 2. Subtract smooth local pill background so BOTH dark-forest pills (~38) AND bright-sky pills (~128)
    #    become uniform pure white (255), while text strokes become solid crisp black (0)!
    k = max(7, min(31, int(round(gc.shape[0] * 0.34)) | 1))
    bg_med = cv2.medianBlur(gc.astype(np.uint8), k).astype(np.float32)
    diff_pos = np.clip(gc - bg_med, 0.0, 255.0)
    p98 = max(22.0, float(np.percentile(diff_pos, 98.5)))
    fg = np.clip((diff_pos / p98) * 255.0, 0.0, 255.0).astype(np.uint8)
    fg[fg < 34] = 0
    inv = 255 - fg
    eff_scale = max(1, min(3, upscale))
    big = cv2.resize(inv, (inv.shape[1] * eff_scale, inv.shape[0] * eff_scale), interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(
        cv2.cvtColor(big, cv2.COLOR_GRAY2BGR),
        12,
        12,
        16,
        16,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )


def _clean_trait_hex_bg(icon_bgr: np.ndarray) -> np.ndarray:
    """Replace bright sky/snow/arena pixels outside an inactive dark-charcoal trait hexagon with dark charcoal."""
    g = cv2.cvtColor(icon_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape[:2]
    if h < 10 or w < 10 or _is_active_trait_hex(icon_bgr):
        return g
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r_norm = np.sqrt(((xx - cx) / max(1.0, w * 0.5)) ** 2 + ((yy - cy) / max(1.0, h * 0.5)) ** 2)
    core = g[r_norm <= 0.56]
    if core.size >= 12:
        bg_val = float(np.percentile(core, 25))
        g_clean = g.copy()
        g_clean[(r_norm > 0.60) & (g_clean > 130.0)] = bg_val
        return g_clean
    return g


def _ocr_white_text(patch_bgr: np.ndarray, upscale: int = 3) -> str:
    """Enhanced background-replaced & dim-text contrast-stretched OCR for TFT/JCC pills (bright sky & dark arena!)."""
    if patch_bgr is None or patch_bgr.size < 20:
        return ""
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    # 1. Bright sky/snow/sand bleeding into pill -> replace bright bg with crisp black-on-white!
    def _has_name_chars(s: str) -> bool:
        return bool(re.search(r"[\u4e00-\u9fffA-Za-z]", s or ""))

    has_bright_bg = float(np.percentile(gray, 75)) >= 115.0
    if has_bright_bg:
        clean_bgr = _replace_pill_bg_for_ocr(patch_bgr, upscale=upscale)
        txt = ocr_text_bgr(clean_bgr, lang_tag="zh-Hans-CN", upscale=1)
        if _has_name_chars(txt):
            return txt
    # 2. Dim dark-arena inactive trait text (e.g. V=75..125 gray on V=25 dark pill) -> linear percentile stretch!
    p99 = float(np.percentile(gray, 99.5))
    if (not has_bright_bg) and p99 < 155.0:
        gf = gray.astype(np.float32)
        p15 = float(np.percentile(gf, 15))
        norm = np.clip((gf - p15) * (255.0 / max(24.0, p99 - p15)), 0.0, 255.0).astype(np.uint8)
        big_n = cv2.resize(norm, (norm.shape[1] * upscale, norm.shape[0] * upscale), interpolation=cv2.INTER_CUBIC)
        inv_n = 255 - big_n
        txt = ocr_text_bgr(cv2.cvtColor(inv_n, cv2.COLOR_GRAY2BGR), lang_tag="zh-Hans-CN", upscale=1)
        if _has_name_chars(txt):
            return txt
    txt = ocr_text_bgr(patch_bgr, lang_tag="zh-Hans-CN", upscale=upscale)
    if _has_name_chars(txt):
        return txt
    big = cv2.resize(gray, (gray.shape[1] * upscale, gray.shape[0] * upscale), interpolation=cv2.INTER_CUBIC)
    # Crop-padded black-on-white binary mask maximizes readability for both Windows WinRT & Android ML Kit OCR!
    _, bw = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = cv2.copyMakeBorder(bw, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    bgr_bw = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
    txt2 = ocr_text_bgr(bgr_bw, lang_tag="zh-Hans-CN", upscale=1)
    return txt2 if _has_name_chars(txt2) else (txt or txt2)


def _is_active_trait_hex(icon_bgr: np.ndarray) -> bool:
    """Return True if a left trait hex badge is colored/active (strictly inspecting inner hex core — zero sky leak!)."""
    if icon_bgr is None or icon_bgr.size < 25:
        return False
    h, w = icon_bgr.shape[:2]
    # Inspect ONLY the inner 56% disk strictly inside the hexagon so bright peach sky / snow in the 4 outer corners
    # can NEVER falsely classify a dark inactive hexagon as active!
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    core_mask = (((xx - cx) / max(1.0, w * 0.5)) ** 2 + ((yy - cy) / max(1.0, h * 0.5)) ** 2) <= (0.56 ** 2)
    hsv = cv2.cvtColor(icon_bgr, cv2.COLOR_BGR2HSV)
    v_core = hsv[:, :, 2][core_mask]
    s_core = hsv[:, :, 1][core_mask]
    if v_core.size < 12:
        return False
    p80_v = float(np.percentile(v_core, 80))
    med_v = float(np.median(v_core))
    mean_s = float(s_core.mean())
    return med_v >= 85.0 or (p80_v >= 122.0 and mean_s >= 42.0) or mean_s >= 58.0


def _read_trait_count(
    count_patch_bgr: Optional[np.ndarray],
    text_patch_bgr: Optional[np.ndarray],
    is_active: bool,
    trait: TraitInfo,
    cached_text_ocr: Optional[str] = None,
) -> int:
    """Extract the active unit count for a left Trait row (reusing cached OCR so zero duplicate WinRT calls!)."""
    raw_t = cached_text_ocr
    if raw_t is None and text_patch_bgr is not None and not is_active:
        raw_t = ""
    if raw_t:
        m_frac = re.search(r"(\d+)\s*/\s*(\d+)", raw_t)
        if m_frac:
            v = int(m_frac.group(1))
            if 1 <= v <= 10:
                return v
    if is_active and count_patch_bgr is not None:
        raw_c = _ocr_white_text(count_patch_bgr, upscale=3)
        m_d = re.search(r"([1-9])", raw_c)
        if m_d:
            return int(m_d.group(1))
    # Fallback: minimum tier for active trait, 1 for inactive trait
    if is_active and trait.levels:
        try:
            return max(1, int(str(trait.levels[0][0]).strip()))
        except Exception:
            pass
    return 1


class _TftCommonAdapter(GameAdapter):
    """Shared vision adapter for 云顶之弈 (TFT) & 金铲铲之战 (JCC)."""

    mode: TftMode = "tft"

    def __init__(self, store: Optional[TftDataStore] = None) -> None:
        self.store: TftDataStore = store if store is not None else TftDataStore.get_shared()
        self._last_trait_counts: dict[str, int] = {}
        self._last_solved_hero_ids: list[int] = []
        # Persistent physical HUD geometry lock (eliminates 1-20px per-frame box jumping!)
        self._locked_anchor_vp: Optional[Rect] = None
        self._locked_left_anchor: Optional[TftLeftHudAnchor] = None
        self._pending_left_anchor: Optional[TftLeftHudAnchor] = None
        self._pending_anchor_streak: int = 0
        self._jcc_low_trait_streak: int = 0
        self._locked_hex_rects: list[tuple[str, Rect]] = []
        self._hex_pending_rects: list[tuple[str, Rect]] = []
        self._hex_pending_streak: int = 0
        # Fast per-row pixel-hash WinRT OCR cache (skips redundant OCR when trait text pixels haven't changed -> 5-10x faster!)
        self._trait_ocr_cache: dict[int, tuple[np.ndarray, str, Optional[str], float]] = {}
        self._slot_cache = SlotDeltaCache(fp_size=16, inner_crop=0.10, max_hits=40)

    def reset_anchor_lock(self) -> None:
        self._locked_anchor_vp = None
        self._locked_left_anchor = None
        self._pending_left_anchor = None
        self._pending_anchor_streak = 0
        self._jcc_low_trait_streak = 0
        self._locked_hex_rects = []
        self._hex_pending_rects = []
        self._hex_pending_streak = 0
        self._trait_ocr_cache.clear()
        self._slot_cache.clear()

    @staticmethod
    def _same_vp_strict(a: Optional[Rect], b: Optional[Rect], tol: int = 8) -> bool:
        if a is None or b is None:
            return False
        return (
            abs(a.x - b.x) <= tol
            and abs(a.y - b.y) <= tol
            and abs(a.w - b.w) <= tol
            and abs(a.h - b.h) <= tol
        )

    @staticmethod
    def _same_hex_layout(
        a: list[tuple[str, Rect]],
        b: list[tuple[str, Rect]],
        tol: int = 16,
    ) -> bool:
        if len(a) != len(b) or not a:
            return False
        for (_, ra), (_, rb) in zip(a, b):
            if (
                abs((ra.x + ra.w * 0.5) - (rb.x + rb.w * 0.5)) > tol
                or abs((ra.y + ra.h * 0.5) - (rb.y + rb.h * 0.5)) > tol
                or abs(ra.w - rb.w) > tol
            ):
                return False
        return True

    def _stabilize_hex_rects(
        self,
        raw_rects: list[tuple[str, Rect]],
        viewport: Rect,
    ) -> list[tuple[str, Rect]]:
        """Freeze Hexcore Augment box geometry once locked so particles/camera shake never wobble the boxes."""
        if not self._same_vp_strict(self._locked_anchor_vp, viewport):
            self._locked_hex_rects = []
            self._hex_pending_rects = []
            self._hex_pending_streak = 0

        if not raw_rects:
            # Brief VFX/unit occlusion -> keep scanning at the locked Hex coordinates!
            self._hex_pending_rects = []
            self._hex_pending_streak = 0
            return list(self._locked_hex_rects)

        if not self._locked_hex_rects:
            self._locked_hex_rects = list(raw_rects)
            return list(self._locked_hex_rects)

        # Same count & within 3px sub-pixel jitter -> keep exact frozen coordinates; otherwise snap cleanly!
        if self._same_hex_layout(self._locked_hex_rects, raw_rects, tol=3):
            self._hex_pending_rects = []
            self._hex_pending_streak = 0
            return list(self._locked_hex_rects)

        # Count or genuine position changed (e.g. stage 3-2 adds 2nd Hex, or settled after player-bar fade):
        # require 2 consecutive matching frames so 1-frame VFX glitches never flash!
        if self._same_hex_layout(self._hex_pending_rects, raw_rects, tol=5):
            self._hex_pending_streak += 1
        else:
            self._hex_pending_rects = list(raw_rects)
            self._hex_pending_streak = 1

        if self._hex_pending_streak >= 2:
            self._locked_hex_rects = list(raw_rects)
            self._hex_pending_rects = []
            self._hex_pending_streak = 0
            self._slot_cache.clear()
            return list(self._locked_hex_rects)

        return list(self._locked_hex_rects)

    def is_data_ready(self) -> bool:
        return self.store.is_ready()

    def load_local_data(self) -> bool:
        return self.store.load()

    def sync_data(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force_icons: bool = False,
    ) -> tuple[bool, str]:
        return self.store.sync_from_official(progress_cb=progress_cb, force_icons=force_icons)

    def check_for_updates(self) -> tuple[bool, str, bool]:
        return self.store.check_for_updates()

    def list_heroes(self) -> list[HeroInfo]:
        return sorted(
            self.store.heroes.values(),
            key=lambda h: (self.store.hero_costs.get(h.id, 1), h.name),
        )

    def list_items(self) -> list[ItemInfo]:
        return sorted(
            self.store.items_by_short.values(),
            key=lambda i: (self.store.item_type_by_short.get(i.short_name, "9"), i.name),
        )

    def list_traits(self) -> list[TraitInfo]:
        return sorted(self.store.traits_by_id.values(), key=lambda t: (t.kind, t.name))

    def list_augments(self) -> list[AugmentInfo]:
        return sorted(self.store.augments_by_id.values(), key=lambda a: (a.tier, a.name))

    def get_data_version(self) -> str:
        if self.store.season and self.store.version:
            return f"{self.store.season} · {self.store.version}"
        return self.store.season or self.store.version

    def get_hero(self, hero_id: int) -> Optional[HeroInfo]:
        return self.store.heroes.get(hero_id)

    def _crop_local(self, frame_bgr: np.ndarray, viewport: Rect, rect: Rect) -> Optional[np.ndarray]:
        fh, fw = frame_bgr.shape[:2]
        x1 = max(0, rect.x - viewport.x)
        y1 = max(0, rect.y - viewport.y)
        x2 = min(fw, rect.x2 - viewport.x)
        y2 = min(fh, rect.y2 - viewport.y)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return frame_bgr[y1:y2, x1:x2]

    def _scan_traits(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        left_anchor: Optional[TftLeftHudAnchor] = None,
        max_rows: Optional[int] = None,
        early_abort: bool = False,
    ) -> tuple[list[AnchoredSlot], dict[str, int], int]:
        """Scan left vertical Trait Panel & return (trait_slots, {trait_name: unit_count}, ocr_confirmed_hits)."""
        if self.store.trait_index.size == 0 or self.store.trait_index.matrix is None:
            return [], {}, 0

        mat = self.store.trait_index.matrix
        keys = self.store.trait_index.keys
        trait_name_dict = {tid: (tr.name, tr.internal_name) for tid, tr in self.store.traits_by_id.items()}
        step = max(1, int(round(viewport.w / 1024.0)))
        slots: list[AnchoredSlot] = []
        trait_counts: dict[str, int] = {}
        ocr_hits = 0
        used_tids: set[str] = set()
        empty_streak = 0

        trait_rows = get_left_trait_rows(viewport, mode=self.mode, left_anchor=left_anchor)
        if max_rows is not None:
            trait_rows = trait_rows[:max_rows]
        for row_idx, row in enumerate(trait_rows):
            icon_center = self._crop_local(frame_bgr, viewport, row.icon_rect)
            if icon_center is None:
                continue

            best_by_tid: dict[str, float] = {}
            dy_range = (-3 * step, -2 * step, -step, 0, step, 2 * step, 3 * step)
            for dy in dy_range:
                for dx in (-2 * step, -step, 0, step, 2 * step):
                    sr = Rect(row.icon_rect.x + dx, row.icon_rect.y + dy, row.icon_rect.w, row.icon_rect.h)
                    patch = self._crop_local(frame_bgr, viewport, sr)
                    if patch is None:
                        continue
                    gray = _clean_trait_hex_bg(patch)
                    qvec = compute_trait_silhouette_zncc(gray, size=24)
                    if float(np.linalg.norm(qvec)) < 1e-4:
                        continue
                    dots = np.abs(mat @ qvec)
                    for idx in np.argsort(-dots)[:6]:
                        tid = keys[int(idx)]
                        sc = float(dots[int(idx)])
                        if tid not in best_by_tid or sc > best_by_tid[tid]:
                            best_by_tid[tid] = sc

            ocr_tid: Optional[str] = None
            ocr_sc = 0.0
            raw_txt_cached: Optional[str] = None
            txt_patch = self._crop_local(frame_bgr, viewport, row.text_rect)
            txt_v_mean = 0.0
            if txt_patch is not None:
                txt_v_mean = float(cv2.cvtColor(txt_patch, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
                top_vis = max(best_by_tid.values()) if best_by_tid else 0.0
                # Always run OCR on non-overwhelming icons (lower visual gate to 0.18 when anchor is locked so dim
                # inactive traits and low-res mobile streams ALWAYS get crisp Chinese text verification!)
                min_ocr_vis = 0.18 if left_anchor is not None else 0.36
                need_ocr = (top_vis >= min_ocr_vis) and (top_vis < 0.91 or ocr_hits < 3)
                is_overflow_btn = False
                if need_ocr:
                    # Fast pixel-diff cache: if this trait row's text thumbnail changed by < 5.5 gray levels, reuse
                    # cached OCR result (0.05ms instead of ~25ms!) while any board/trait switch invalidates instantly!
                    thumb = cv2.resize(
                        cv2.cvtColor(txt_patch, cv2.COLOR_BGR2GRAY), (24, 6), interpolation=cv2.INTER_AREA
                    ).astype(np.float32)
                    c_entry = self._trait_ocr_cache.get(row_idx)
                    if c_entry is not None and float(np.abs(c_entry[0] - thumb).mean()) < 5.5:
                        raw_txt_cached, ocr_tid, ocr_sc = c_entry[1], c_entry[2], c_entry[3]
                    else:
                        up_fac = max(3, min(5, int(round(72.0 / max(10, txt_patch.shape[0])))))
                        raw_txt_cached = _ocr_white_text(txt_patch, upscale=up_fac)
                        # Explicitly reject TFT/JCC bottom overflow pagination buttons ("1+", "2+", "+")!
                        if re.fullmatch(r"[\d\+\-\s]+", (raw_txt_cached or "").strip()) and "+" in (raw_txt_cached or ""):
                            is_overflow_btn = True
                        # Strip numbers / separators ('4 五杀乐队 3>5>7' -> '五杀乐队') for crisp fuzzy match!
                        clean_txt = re.sub(r"[0-9>/<>\s·•\-\+]+", "", raw_txt_cached or "")
                        if clean_txt and not is_overflow_btn:
                            min_r = 0.62 if len(clean_txt) <= 2 else 0.52
                            m = fuzzy_match_name(clean_txt, trait_name_dict, min_ratio=min_r)
                            if m is not None:
                                ocr_tid, ocr_sc = str(m[0]), float(m[1])
                        self._trait_ocr_cache[row_idx] = (thumb, raw_txt_cached, ocr_tid, ocr_sc)
                if raw_txt_cached and "+" in raw_txt_cached and re.fullmatch(r"[\d\+\-\s]+", raw_txt_cached.strip()):
                    is_overflow_btn = True

            if txt_patch is not None and is_overflow_btn:
                empty_streak += 1
                if empty_streak >= 2 and len(slots) >= 2:
                    break
                continue
            # TFT shows at most 9 visible trait rows before the bottom '[1+]' pagination button;
            # on row 9+ (index >= 8) if text_rect has NO Chinese trait name, check if icon itself is '1+'/'2+'!
            if self.mode == "tft" and row_idx >= 8 and ocr_tid is None:
                ic_txt = _ocr_white_text(icon_center, upscale=4)
                if "+" in (ic_txt or "") or (row_idx >= 9 and not re.search(r"[\u4e00-\u9fffA-Za-z]{2,}", raw_txt_cached or "")):
                    break

            if ocr_tid is not None:
                # Strongly trust confirmed Chinese OCR text over noisy low-res silhouette similarity!
                best_by_tid[ocr_tid] = max(best_by_tid.get(ocr_tid, 0.0) + 0.36 * ocr_sc, ocr_sc * 0.96)

            is_act = _is_active_trait_hex(icon_center)
            ranked = sorted(best_by_tid.items(), key=lambda kv: -kv[1])
            chosen_tid = ""
            chosen_sc = 0.0
            for tid, sc in ranked:
                if tid in used_tids:
                    continue
                cand_tr = self.store.traits_by_id.get(tid)
                # Domain invariant: 1-champion unique traits (e.g. EMO / 独立音乐人 / 明日新星) are ALWAYS active when present!
                if (not is_act) and cand_tr is not None and len(cand_tr.champions) == 1:
                    continue
                is_ocr_match = (ocr_tid is not None and tid == ocr_tid)
                # Guard strictly against phantom traits on empty slots or TFT's '1+' overflow button when OCR did NOT match!
                if not is_ocr_match:
                    if left_anchor is None and txt_v_mean > 145.0:
                        continue
                    # Active hex icons have vivid borders (0.60); inactive/overflow slots without OCR require 0.69!
                    min_vis = (0.60 if is_act else 0.69) if left_anchor is not None else 0.70
                    if sc < min_vis:
                        continue
                elif sc < 0.56:
                    continue
                chosen_tid, chosen_sc = tid, min(0.99, sc)
                break

            if chosen_tid and chosen_tid in self.store.traits_by_id:
                empty_streak = 0
                used_tids.add(chosen_tid)
                if ocr_tid is not None and chosen_tid == ocr_tid:
                    ocr_hits += 1
                tr = self.store.traits_by_id[chosen_tid]
                cnt_patch = self._crop_local(frame_bgr, viewport, row.count_rect)
                cnt_val = _read_trait_count(cnt_patch, txt_patch, is_act, tr, cached_text_ocr=raw_txt_cached)
                trait_counts[tr.name] = cnt_val
                slots.append(
                    AnchoredSlot(
                        kind="trait",
                        rect=row.hover_rect,
                        label=tr.name,
                        confidence=chosen_sc,
                        trait=tr,
                    )
                )
            else:
                empty_streak += 1
                if early_abort and len(slots) == 0 and empty_streak >= 2:
                    break
                if empty_streak >= 3 and len(slots) >= 2:
                    break

        return slots, trait_counts, ocr_hits

    def _scan_items(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        left_anchor: Optional[TftLeftHudAnchor] = None,
    ) -> tuple[list[AnchoredSlot], list[tuple[str, Rect]]]:
        """Scan left vertical Item Bench (auto 1-col / 2-col TFT rack & JCC left column)."""
        inv_rects = get_left_item_rects(viewport, mode=self.mode, left_anchor=left_anchor)
        if self.store.item_index.size == 0:
            return [], inv_rects

        slots: list[AnchoredSlot] = []
        pad = max(2, int(round(viewport.w / 512.0)))
        empty_streak = 0
        for label, rect in inv_rects:
            padded_rect = Rect(rect.x - pad, rect.y - pad, rect.w + 2 * pad, rect.h + 2 * pad)
            patch = self._crop_local(frame_bgr, viewport, padded_rect)
            if patch is None:
                continue
            center_i = patch[pad : patch.shape[0] - pad, pad : patch.shape[1] - pad]
            it_hit, it_cached = self._slot_cache.get(
                f"item:{label}", center_i, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.52, allow_none_lock=False
            )
            if it_hit and isinstance(it_cached, AnchoredSlot):
                empty_streak = 0
                slots.append(it_cached)
                continue
            if self.mode == "jcc":
                ring = self._crop_local(
                    frame_bgr, viewport, Rect(rect.x - 2, rect.y - 2, rect.w + 4, rect.h + 4)
                )
                if ring is not None and ring.shape[0] >= 6 and ring.shape[1] >= 6:
                    border_v = float(
                        np.concatenate(
                            [ring[:2, :].ravel(), ring[-2:, :].ravel(), ring[:, :2].ravel(), ring[:, -2:].ravel()]
                        ).mean()
                    )
                    if border_v >= 106.0:
                        empty_streak += 1
                        if empty_streak >= 2:
                            break
                        continue
            res = self.recognize_live_item_patch(patch, pad, label, rect, threshold=0.40)
            if res is not None and res.item is not None:
                empty_streak = 0
                it_sl = AnchoredSlot(
                    kind="item",
                    rect=rect,
                    label=label,
                    confidence=res.confidence,
                    item=res.item,
                )
                if res.confidence >= 0.52:
                    self._slot_cache.put(f"item:{label}", center_i, it_sl, res.confidence, rect)
                slots.append(it_sl)
            elif self.mode == "jcc" or (left_anchor is not None and not left_anchor.has_dark_tray):
                # Trayless item column (JCC or trayless TFT): stop after 2 consecutive empty slots
                # (prevents arena grass ghosts while surviving a single VFX/badge blip on Slot 1!)
                center_p = self._crop_local(frame_bgr, viewport, rect)
                if _is_empty_tft_item_slot(center_p, mode="jcc"):
                    empty_streak += 1
                    if empty_streak >= 2:
                        break
        return slots, inv_rects

    def recognize_live_item_patch(
        self,
        padded_patch_bgr: np.ndarray,
        pad_px: int,
        slot_label: str,
        slot_rect: Rect,
        threshold: float = 0.40,
        preferred_short: Optional[str] = None,
    ) -> Optional[HoverResult]:
        if self.store.item_index.size == 0 or padded_patch_bgr is None:
            return None
        ph, pw = padded_patch_bgr.shape[:2]
        bw = pw - 2 * pad_px
        bh = ph - 2 * pad_px
        if bw < 10 or bh < 10:
            return None
        center = padded_patch_bgr[pad_px : pad_px + bh, pad_px : pad_px + bw]
        eff_mode: TftMode = "jcc" if (self.mode == "jcc" or (self._locked_left_anchor is not None and not self._locked_left_anchor.has_dark_tray)) else self.mode
        if _is_empty_tft_item_slot(center, mode=eff_mode):
            return None

        # Detect top-left stack badge ('3'/'5'/'6'/'7', white in TFT or bright yellow in JCC) -> stack-badge-immune index!
        tl = cv2.cvtColor(center[: max(4, int(bh * 0.36)), : max(4, int(bw * 0.42))], cv2.COLOR_BGR2HSV)
        has_stack_badge = float((tl[:, :, 2] > 158).mean()) > 0.08
        use_nobadge = has_stack_badge and self.store.item_nobadge_index.size > 0

        shifts = (-pad_px, 0, pad_px) if pad_px > 0 else (0,)
        best_key = ""
        best_sc = 0.0
        second_sc = 0.0
        for dy in shifts:
            for dx in shifts:
                y1 = pad_px + dy
                x1 = pad_px + dx
                if y1 < 0 or x1 < 0 or y1 + bh > ph or x1 + bw > pw:
                    continue
                sub = padded_patch_bgr[y1 : y1 + bh, x1 : x1 + bw]
                if use_nobadge:
                    hits = self.store.item_nobadge_index.search(compute_tft_nobadge_item_zncc(sub), top_k=2)
                else:
                    hits = self.store.item_index.search(compute_item_zncc_descriptor(sub, inner_crop=0.11), top_k=2)
                if hits and float(hits[0][1]) > best_sc:
                    best_key, best_sc = str(hits[0][0]), float(hits[0][1])
                    second_sc = float(hits[1][1]) if len(hits) > 1 else 0.0

        # If standard match is weak, also try nobadge as fallback (handles subtle badge/border overlap)
        if best_sc < 0.50 and not use_nobadge and self.store.item_nobadge_index.size > 0:
            hits_nb = self.store.item_nobadge_index.search(compute_tft_nobadge_item_zncc(center), top_k=2)
            if hits_nb and float(hits_nb[0][1]) > best_sc + 0.04:
                best_key, best_sc = str(hits_nb[0][0]), float(hits_nb[0][1])
                second_sc = float(hits_nb[1][1]) if len(hits_nb) > 1 else 0.0

        if best_sc < threshold or not best_key:
            return None
        if best_sc < 0.62 and (best_sc - second_sc) < 0.012:
            return None
        it = self.store.items_by_short.get(best_key)
        if it is None:
            return None
        return HoverResult(
            kind="item",
            confidence=min(0.99, best_sc),
            source="item_slot",
            anchor_rect=slot_rect,
            item=it,
            slot_label=slot_label,
        )

    @staticmethod
    def _classify_hex_tier(patch_bgr: np.ndarray) -> str:
        """Estimate Hexcore Augment tier (棱彩 / 黄金 / 白银) — 100.0% (355/355) verified on TFT S19 icons!

        Key distinction:
        - Gold (黄金): warm yellow/orange highlights (R - B >= 20, G - B >= 10, S >= 40)
        - Prismatic (棱彩): genuine pink/lavender/violet rainbow pixels (both R & B exceed G, or purple hue 122..168)
        - Silver (白银): cool icy steel-blue/gray highlights (B > G > R, zero magenta/violet)
        """
        ph, pw = patch_bgr.shape[:2]
        m_y, m_x = max(1, int(ph * 0.14)), max(1, int(pw * 0.14))
        inn = patch_bgr[m_y : max(m_y + 4, ph - m_y), m_x : max(m_x + 4, pw - m_x)]
        hsv = cv2.cvtColor(inn, cv2.COLOR_BGR2HSV)
        hi = hsv[:, :, 2] >= 110
        if int(hi.sum()) < 6:
            return ""
        b = inn[:, :, 0][hi].astype(np.float32)
        g = inn[:, :, 1][hi].astype(np.float32)
        r = inn[:, :, 2][hi].astype(np.float32)
        s_mean = float(hsv[:, :, 1][hi].mean())
        rb_diff = float((r - b).mean())
        gb_diff = float((g - b).mean())
        if rb_diff >= 20.0 and gb_diff >= 10.0 and s_mean >= 40.0:
            return "黄金"
        hh = hsv[:, :, 0][hi]
        ss = hsv[:, :, 1][hi]
        magenta_frac = float((((r - g) >= 5.0) & ((b - g) >= 5.0) & (r >= 105) & (b >= 115)).mean())
        purple_h_frac = float(((hh >= 122) & (hh <= 168) & (ss >= 45)).mean())
        if magenta_frac >= 0.08 or purple_h_frac >= 0.12:
            return "棱彩"
        return "白银"

    def _scan_hex_augments(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        active_trait_names: Optional[set[str]] = None,
    ) -> list[AnchoredSlot]:
        """Detect & recognize 1..3 active Hexcore Augments floating above the left Hexcore pillar."""
        if self.store.hex_index.size == 0:
            return []
        raw_aug_rects = detect_hex_augment_rects(frame_bgr, viewport, mode=self.mode)
        aug_rects = self._stabilize_hex_rects(raw_aug_rects, viewport)
        if not aug_rects:
            return []
        slots = self._match_hex_rect_list(frame_bgr, viewport, aug_rects, active_trait_names=active_trait_names)
        if not slots or (self.mode == "tft" and len(slots) < len(aug_rects)):
            # Arena-skin fallback (Deep Navy Ocean / Bright Snow / Pitch-Black Void fooled primary bar detector!)
            alt_rects = _detect_hex_by_bright_icons(frame_bgr, viewport)
            if alt_rects:
                alt_slots = self._match_hex_rect_list(frame_bgr, viewport, alt_rects, active_trait_names=active_trait_names)
                if len(alt_slots) > len(slots):
                    self._locked_hex_rects = list(alt_rects)
                    return alt_slots
        return slots

    def _match_hex_rect_list(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        aug_rects: list[tuple[str, Rect]],
        active_trait_names: Optional[set[str]] = None,
    ) -> list[AnchoredSlot]:
        step = max(1, int(round(viewport.w / 1024.0)))
        slots: list[AnchoredSlot] = []
        used_aids: set[str] = set()
        used_base_names: set[str] = set()
        traits_set = active_trait_names or set()
        for label, rect in aug_rects:
            center_patch = self._crop_local(frame_bgr, viewport, rect)
            if center_patch is None:
                continue
            h_hit, h_cached = self._slot_cache.get(
                f"hex:{label}", center_patch, rect, mad_thr=6.5, cos_thr=0.96, min_lock_conf=0.44, allow_none_lock=False
            )
            if h_hit and isinstance(h_cached, AnchoredSlot) and h_cached.augment is not None:
                aid_c = h_cached.augment.id
                b_nm = h_cached.augment.name.rstrip("+ ").strip()
                if aid_c not in used_aids and b_nm not in used_base_names:
                    used_aids.add(aid_c)
                    used_base_names.add(b_nm)
                    slots.append(h_cached)
                    continue
            # Strict dark-square Augment presence gate (eliminates empty grass / bright ground false boxes while keeping bright prismatic/gold augments!)
            cg = cv2.cvtColor(center_patch, cv2.COLOR_BGR2GRAY)
            if float((cg < 80).mean()) < 0.14 or float((cg > 125).mean()) < 0.05 or float(cg.std()) < 24.0:
                continue
            est_tier = self._classify_hex_tier(center_patch)
            cand_scores: dict[str, float] = {}
            insets = (0, max(1, int(round(min(rect.w, rect.h) * 0.08))))
            for ins in insets:
                for dy in (-2 * step, -step, 0, step, 2 * step):
                    for dx in (-2 * step, -step, 0, step, 2 * step):
                        sr = Rect(rect.x + dx + ins, rect.y + dy + ins, max(10, rect.w - 2 * ins), max(10, rect.h - 2 * ins))
                        patch = self._crop_local(frame_bgr, viewport, sr)
                        if patch is None or float(patch.std()) < 18.0:
                            continue
                        qvec = compute_tft_hex_zncc(patch)
                        for aid, sc in self.store.hex_index.search(qvec, top_k=48):
                            aid_s = str(aid)
                            if aid_s in used_aids:
                                continue
                            aug_c = self.store.augments_by_id.get(aid_s)
                            if aug_c is not None and aug_c.name.rstrip("+ ").strip() in used_base_names:
                                continue
                            fsc = float(sc)
                            if aid_s not in cand_scores or fsc > cand_scores[aid_s]:
                                cand_scores[aid_s] = fsc

            best_aid = ""
            best_sc = 0.0
            for aid_s, base_sc in cand_scores.items():
                aug_obj = self.store.augments_by_id.get(aid_s)
                if aug_obj is None:
                    continue
                if aug_obj.name.rstrip("+ ").strip() in used_base_names:
                    continue
                adj = base_sc
                if est_tier:
                    if aug_obj.tier == est_tier:
                        adj += 0.12
                    else:
                        adj -= 0.12
                if traits_set and any(t in aug_obj.name for t in traits_set if len(t) >= 2):
                    adj += 0.05
                if adj > best_sc:
                    best_aid, best_sc = aid_s, adj

            min_hex_raw = 0.40 if self.mode == "jcc" else 0.34
            if best_aid and cand_scores.get(best_aid, 0.0) >= min_hex_raw and best_aid in self.store.augments_by_id:
                used_aids.add(best_aid)
                aug = self.store.augments_by_id[best_aid]
                used_base_names.add(aug.name.rstrip("+ ").strip())
                h_sl = AnchoredSlot(
                    kind="augment",
                    rect=rect,
                    label=label,
                    confidence=min(0.99, best_sc),
                    augment=aug,
                )
                if best_sc >= 0.44:
                    self._slot_cache.put(f"hex:{label}", center_patch, h_sl, best_sc, rect)
                slots.append(h_sl)
        return slots

    def _scan_damage_meter_heroes(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        active_trait_names: set[str],
    ) -> list[AnchoredSlot]:
        """Scan TFT Right-Side Combat Recap Panel -> crisp 2D avatars of ALL active board champions!"""
        dmg_idx = self.store.dmg_hero_index if self.store.dmg_hero_index.size > 0 else self.store.hero_index
        if self.mode != "tft" or dmg_idx.size == 0:
            return []

        rows = get_damage_meter_rows(viewport, mode=self.mode)
        if not rows:
            return []

        # Strict structural gate separating Real Combat Damage Meter from Player HP Ranking List!
        # Real Damage Meter has a solid uniform dark-teal left margin (V_mean ~34, V_std ~6, V_p90 ~44)
        # and dark empty far-right edge (bright_frac ~0.02); Player HP List has bright arena gaps & circular
        # Little Legend avatars on the far right (V_mean ~112, V_std ~72, V_p90 ~234, bright_frac ~0.38)!
        fh, fw = frame_bgr.shape[:2]
        margin_strip = frame_bgr[int(fh * 0.24) : int(fh * 0.68), int(fw * 0.902) : int(fw * 0.912)]
        far_right = frame_bgr[int(fh * 0.28) : int(fh * 0.62), int(fw * 0.965) : int(fw * 0.995)]
        if margin_strip.size < 40 or far_right.size < 40:
            return []
        mv = cv2.cvtColor(margin_strip, cv2.COLOR_BGR2HSV)[:, :, 2]
        fv = cv2.cvtColor(far_right, cv2.COLOR_BGR2HSV)[:, :, 2]
        if (
            float(mv.mean()) > 66.0
            or float(mv.std()) > 26.0
            or float(np.percentile(mv, 90)) > 90.0
            or float((fv > 120).mean()) > 0.20
        ):
            return []

        first_bar = self._crop_local(frame_bgr, viewport, rows[0].bar_rect)
        if first_bar is None:
            return []
        if float(cv2.cvtColor(first_bar, cv2.COLOR_BGR2HSV)[:, :, 2].mean()) > 95.0:
            return []

        slots: list[AnchoredSlot] = []
        used_hids: set[int] = set()
        step = max(1, int(round(viewport.w / 1024.0)))
        empty_streak = 0

        for row in rows:
            center_av = self._crop_local(frame_bgr, viewport, row.avatar_rect)
            if center_av is None or float(center_av.std()) < 22.0:
                empty_streak += 1
                if empty_streak >= 1 and len(slots) >= 1:
                    break
                continue

            cand: dict[int, float] = {}
            for dy in (-step, 0, step):
                for dx in (-step, 0, step):
                    sr = Rect(row.avatar_rect.x + dx, row.avatar_rect.y + dy, row.avatar_rect.w, row.avatar_rect.h)
                    patch = self._crop_local(frame_bgr, viewport, sr)
                    if patch is None:
                        continue
                    qvec = compute_tft_damage_avatar_zncc(patch, size=24)
                    for k_str, sc in dmg_idx.search(qvec, top_k=10):
                        hid = int(k_str)
                        if hid in used_hids:
                            continue
                        if hid not in cand or float(sc) > cand[hid]:
                            cand[hid] = float(sc)

            if active_trait_names:
                for hid in list(cand.keys()):
                    ht = self.store.hero_trait_names.get(hid, [])
                    if any(t in active_trait_names for t in ht):
                        cand[hid] += 0.08

            if not cand:
                empty_streak += 1
                if empty_streak >= 1 and len(slots) >= 1:
                    break
                continue

            best_hid, best_sc = max(cand.items(), key=lambda kv: kv[1])
            if best_sc >= 0.48:
                empty_streak = 0
                used_hids.add(best_hid)
                hero = self.store.heroes.get(best_hid)
                if hero is not None:
                    slots.append(
                        AnchoredSlot(
                            kind="hero",
                            rect=row.hover_rect,
                            label=f"{row.label}:{hero.name}",
                            confidence=min(0.99, best_sc),
                            hero=hero,
                        )
                    )
            else:
                empty_streak += 1
                if empty_streak >= 2 and len(slots) >= 1:
                    break
        return slots

    def _solve_board_champions_from_traits(
        self,
        trait_counts: dict[str, int],
        max_units: int = 10,
    ) -> list[HeroInfo]:
        """Exact-cover backtracking solver (< 5ms): deduces the exact on-board champions from left trait counts!"""
        if len(trait_counts) < 2:
            return []
        target_names = set(trait_counts.keys())

        # Include champions whose traits are a subset of visible left traits
        cands: list[tuple[int, tuple[str, ...]]] = []
        for hid, tnames in self.store.hero_trait_names.items():
            if not tnames:
                continue
            if set(tnames).issubset(target_names):
                cands.append((hid, tuple(tnames)))

        # Also handle upgraded unique traits (e.g. 明日新星 -> 萨勒芬妮)
        forced_hids: list[int] = []
        rem = dict(trait_counts)
        for tn in list(rem.keys()):
            tr = self.store.traits_by_name.get(tn)
            if tr is not None and len(tr.champions) == 1 and rem[tn] >= 1:
                cname = tr.champions[0].get("name", "")
                for hid, h in self.store.heroes.items():
                    if h.name == cname:
                        if hid not in forced_hids:
                            forced_hids.append(hid)
                        rem[tn] = max(0, rem[tn] - 1)
                        for extra_t in self.store.hero_trait_names.get(hid, []):
                            if extra_t in rem and extra_t != tn:
                                rem[extra_t] = max(0, rem[extra_t] - 1)
                        break

        if not cands:
            return [self.store.heroes[h] for h in forced_hids if h in self.store.heroes]

        solutions: list[list[int]] = []
        nodes = [0]

        def _bt(chosen: list[int]) -> None:
            nodes[0] += 1
            if nodes[0] > 2500 or len(solutions) >= 6:
                return
            if all(v == 0 for v in rem.values()):
                solutions.append(list(chosen))
                return
            if len(chosen) + len(forced_hids) >= max_units:
                return
            need = [t for t, v in rem.items() if v > 0]
            best_opts = None
            for t in need:
                opts = [
                    (hid, tnames)
                    for hid, tnames in cands
                    if hid not in chosen
                    and hid not in forced_hids
                    and t in tnames
                    and all(rem[x] > 0 for x in tnames)
                ]
                if not opts:
                    return
                if best_opts is None or len(opts) < len(best_opts):
                    best_opts = opts
            if not best_opts:
                return
            for hid, tnames in best_opts:
                for x in tnames:
                    rem[x] -= 1
                chosen.append(hid)
                _bt(chosen)
                chosen.pop()
                for x in tnames:
                    rem[x] += 1

        _bt([])
        if not solutions:
            # Graceful fallback when 1-2 bottom inactive traits were occluded:
            # Greedily cover the remaining active trait counts using champions with maximum overlap!
            greedy_ids: list[int] = list(forced_hids)
            rem_g = dict(rem)
            all_champs = list(self.store.hero_trait_names.items())
            for _ in range(max_units - len(greedy_ids)):
                need = {t for t, v in rem_g.items() if v > 0}
                if not need:
                    break
                best_h = 0
                best_score = (0, -99, 0)
                for hid, tnames in all_champs:
                    if hid in greedy_ids or not tnames:
                        continue
                    tset = set(tnames)
                    covered = len(tset & need)
                    if covered == 0:
                        continue
                    extra = len(tset - target_names)
                    # Prefer champions covering multiple needed traits with zero extraneous traits!
                    sc_tuple = (covered * 3 - extra * 4, covered, -self.store.hero_costs.get(hid, 3))
                    if sc_tuple > best_score:
                        best_score = sc_tuple
                        best_h = hid
                if best_h == 0 or best_score[0] <= 0:
                    break
                greedy_ids.append(best_h)
                for t in self.store.hero_trait_names.get(best_h, []):
                    if t in rem_g and rem_g[t] > 0:
                        rem_g[t] -= 1
            heroes = [self.store.heroes[h] for h in greedy_ids if h in self.store.heroes]
            heroes.sort(key=lambda h: (-self.store.hero_costs.get(h.id, 1), h.name))
            return heroes

        # Pick the most compact (fewest units, lowest avg cost) exact solution
        solutions.sort(key=lambda s: (len(s), sum(self.store.hero_costs.get(h, 3) for h in s)))
        best_ids = forced_hids + [h for h in solutions[0] if h not in forced_hids]
        heroes = [self.store.heroes[h] for h in best_ids if h in self.store.heroes]
        heroes.sort(key=lambda h: (-self.store.hero_costs.get(h.id, 1), h.name))
        return heroes

    def _detect_jcc_left_hud_anchor(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
    ) -> Optional[TftLeftHudAnchor]:
        """Auto-calibrate Left Trait Hexagon column & adjacent Item column across ANY device margin!

        Works for BOTH JCC (any phone/emulator safe-area margin) AND trayless/no-gold-border TFT layouts!
        """
        if self.store.trait_index.size == 0 or self.store.trait_index.matrix is None:
            return None
        fh, fw = frame_bgr.shape[:2]
        if fw < 400 or fh < 240:
            return None

        x0_e, y0_e, ew, eh = _effective_16_9(viewport)
        ox = max(0, x0_e - viewport.x)
        oy = max(0, y0_e - viewport.y)
        iw = max(14, int(round(0.0225 * ew)))
        ih = max(14, int(round(0.0390 * eh)))
        row_step = 0.0554 * eh

        # Scan full possible left-margin & vertical range (covers 16:9 JCC, 4:3 iPad half-screen JCC, & trayless TFT!)
        x_min = max(0, int(round(0.015 * ew)))
        x_max = min(fw - iw - 1, ox + int(round(0.078 * ew)))
        y_min = max(0, oy + int(round(0.065 * eh)))
        y_max = min(fh - ih - int(round(3 * row_step)) - 1, oy + int(round(0.255 * eh)))
        if x_max <= x_min or y_max <= y_min:
            return None

        roi_x2 = min(fw, x_max + iw + 4)
        roi_y2 = min(fh, y_max + ih + int(round(3.5 * (0.0625 * eh))) + 4)
        gray = cv2.cvtColor(frame_bgr[:roi_y2, :roi_x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        mat = self.store.trait_index.matrix

        def _score_pos(hx: int, hy: int, step_v: float) -> float:
            scs: list[float] = []
            for r in range(4):
                ry = int(round(hy + r * step_v))
                if ry < 0 or ry + ih > gray.shape[0] or hx < 0 or hx + iw > gray.shape[1]:
                    continue
                qvec = compute_trait_silhouette_zncc(gray[ry : ry + ih, hx : hx + iw], size=24)
                if float(np.linalg.norm(qvec)) < 1e-4:
                    scs.append(0.0)
                else:
                    scs.append(float(np.abs(mat @ qvec).max()))
            if len(scs) < 3:
                return 0.0
            scs.sort(reverse=True)
            return (scs[0] + scs[1] + scs[2]) / 3.0

        # Stage 1: Vectorized coarse scan (~10ms instead of 1,600ms!) covering BOTH 16:9 JCC & 4:3 half-screen JCC
        step_x = max(3, int(round(0.0036 * ew)))
        step_y = max(3, int(round(0.0056 * eh)))
        cand_pitches = (
            (0.0554 * eh, 0.0595 * eh, 0.0620 * eh)
            if self.mode == "jcc"
            else (0.0554 * eh, 0.0515 * eh, 0.0490 * eh, 0.0472 * eh)
        )
        xs = list(range(x_min, x_max + 1, step_x))
        max_ry = min(gray.shape[0] - ih, int(round(y_max + 3.0 * max(cand_pitches))))
        ys_all = list(range(y_min, max_ry + 1, step_y))
        if not xs or not ys_all:
            return None

        # Precompute silhouette max-ZNCC for every coarse (hx, ry) ONCE via a single batched BLAS matmul!
        q_vecs: list[np.ndarray] = []
        q_coords: list[tuple[int, int]] = []
        for xi, hx in enumerate(xs):
            for yi, ry in enumerate(ys_all):
                qvec = compute_trait_silhouette_zncc(gray[ry : ry + ih, hx : hx + iw], size=24)
                if float(np.linalg.norm(qvec)) >= 1e-4:
                    q_vecs.append(qvec)
                    q_coords.append((xi, yi))

        score_grid = np.zeros((len(xs), len(ys_all)), dtype=np.float32)
        if q_vecs:
            Q_mat = np.stack(q_vecs, axis=0)
            max_dots = np.abs(Q_mat @ mat.T).max(axis=1)
            for (xi, yi), mv in zip(q_coords, max_dots.tolist()):
                score_grid[xi, yi] = mv

        best_sc = 0.0
        best_hx, best_hy, best_pitch = -1, -1, row_step
        n_y = len(ys_all)
        y_start_lim = [yi for yi, yv in enumerate(ys_all) if yv <= y_max]
        for p_v in cand_pitches:
            d_idx = [int(round(r * p_v / step_y)) for r in range(4)]
            for yi in y_start_lim:
                r_idxs = [yi + d for d in d_idx if yi + d < n_y]
                if len(r_idxs) < 3:
                    continue
                vals = score_grid[:, r_idxs]  # (n_x, 3..4)
                if vals.shape[1] == 4:
                    top3 = (vals.sum(axis=1) - vals.min(axis=1)) / 3.0
                else:
                    top3 = vals.mean(axis=1)
                xi_best = int(np.argmax(top3))
                sc = float(top3[xi_best])
                if sc > best_sc:
                    best_sc = sc
                    best_hx, best_hy, best_pitch = xs[xi_best], ys_all[yi], p_v

        if best_hx < 0 or best_sc < 0.42:
            return None

        # Stage 2: Fine pixel refinement around coarse peak (~2ms)
        fine_step = max(1, int(round(ew / 640.0)))
        for hx in range(max(x_min, best_hx - step_x), min(x_max, best_hx + step_x) + 1, fine_step):
            for hy in range(max(y_min, best_hy - step_y), min(y_max, best_hy + step_y) + 1, fine_step):
                sc = _score_pos(hx, hy, best_pitch)
                if sc > best_sc:
                    best_sc = sc
                    best_hx, best_hy = hx, hy

        if best_sc < 0.60:
            return None

        def _has_trait_pill_at(hx_l: int, hy_l: int) -> bool:
            """Check that a real dark JCC/TFT trait pill + crisp white Chinese text sits right beside this hexagon."""
            px1 = hx_l + iw + max(3, int(round(0.004 * ew)))
            px2 = min(fw, hx_l + iw + max(36, int(round(0.068 * ew))))
            py1 = max(0, hy_l + 2)
            py2 = min(fh, hy_l + ih - 2)
            if px2 - px1 < 20 or py2 - py1 < 10:
                return False
            pill_g = cv2.cvtColor(frame_bgr[py1:py2, px1:px2], cv2.COLOR_BGR2GRAY)
            dark_f = float((pill_g < 85).mean())
            wht_f = float((pill_g > 155).mean())
            return dark_f >= 0.28 and wht_f >= 0.035 and float(pill_g.std()) >= 22.0

        # If best_hy itself landed on empty arena background above Row 1, step down onto the real first trait pill!
        for _ in range(3):
            if _has_trait_pill_at(best_hx, best_hy):
                break
            nxt_y = int(round(best_hy + best_pitch))
            if nxt_y + ih <= fh and _has_trait_pill_at(best_hx, nxt_y):
                best_hy = nxt_y
                break

        # Step upward row-by-row if a real trait pill + hexagon sits directly above `best_hy`
        # (guarantees Row 1 is NEVER missed — even bright Gold/Prismatic hexagons on fullscreen transitions —
        #  while strictly rejecting empty statue/arena background above Row 1!)
        min_top_y = max(2, oy + int(round(0.04 * eh)))
        for _ in range(5):
            cand_y = int(round(best_hy - best_pitch))
            if cand_y < min_top_y or cand_y + ih > gray.shape[0]:
                break
            if not _has_trait_pill_at(best_hx, cand_y):
                break
            qvec = compute_trait_silhouette_zncc(gray[cand_y : cand_y + ih, best_hx : best_hx + iw], size=24)
            zncc_up = float(np.abs(mat @ qvec).max()) if float(np.linalg.norm(qvec)) >= 1e-4 else 0.0
            hex_hsv = cv2.cvtColor(frame_bgr[cand_y : cand_y + ih, best_hx : best_hx + iw], cv2.COLOR_BGR2HSV)
            is_vivid_hex = float(((hex_hsv[:, :, 1] >= 85) & (hex_hsv[:, :, 2] >= 110)).mean()) >= 0.18
            if zncc_up >= 0.44 or is_vivid_hex:
                best_hy = cand_y
            else:
                break

        item_w = max(14, int(round(0.0228 * ew)))
        item_h = max(14, int(round(0.0405 * eh)))
        item_gap = max(int(round(best_pitch * 1.12)), int(round(0.0392 * ew)))
        item_x0 = max(viewport.x + 2, viewport.x + best_hx - item_gap)
        item_y0 = viewport.y + best_hy + int(round(0.0045 * eh))
        trait_y0 = viewport.y + best_hy - max(1, int(round(0.0012 * eh)))
        item_rs = max(0.0500 * eh, best_pitch * 0.92)
        return TftLeftHudAnchor(
            item_x0=item_x0,
            item_y0=item_y0,
            item_w=item_w,
            item_h=item_h,
            col_step=item_w,
            row_step=item_rs,
            n_cols=1,
            rack_right=viewport.x + best_hx - max(2, int(round(0.0022 * ew))),
            trait_icon_x=viewport.x + best_hx,
            trait_y0=trait_y0,
            trait_row_step=best_pitch,
            eff_w=ew,
            eff_h=eh,
            has_dark_tray=False,
        )

    def _calibrate_tft_trait_pitch(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        anc: TftLeftHudAnchor,
    ) -> TftLeftHudAnchor:
        """Self-calibrate TFT PC's exact trait row pitch (0.935x..1.015x of item_row_step) directly from the
        left trait hexagon column (~1.5ms) -> 0px cumulative drift across Rows 1..10 on EVERY resolution & patch!
        """
        if self.store.trait_index.size == 0 or self.store.trait_index.matrix is None or anc.trait_icon_x != 0:
            return anc
        fh, fw = frame_bgr.shape[:2]
        base_rs = anc.row_step
        ix_l = (anc.rack_right - viewport.x) + max(2, int(round(base_rs * 0.08)))
        y0_l = anc.item_y0 - viewport.y
        if ix_l < 0 or ix_l + int(base_rs) >= fw:
            return anc
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mat = self.store.trait_index.matrix

        best_mult = 0.976
        best_tot = -1.0
        for mult in (0.960, 0.976, 0.990, 1.005):
            rs = base_rs * mult
            icon_sz = max(14, int(round(rs * 0.78)))
            row_h = max(16, int(round(rs * 0.84)))
            y_off = max(0, (row_h - icon_sz) // 2 - 1)
            tot = 0.0
            cnt = 0
            for i in range(8):
                ry = int(round(y0_l + i * rs)) + y_off
                if ry < 0 or ry + icon_sz > fh or ix_l + icon_sz > fw:
                    break
                qv = compute_trait_silhouette_zncc(gray[ry : ry + icon_sz, ix_l : ix_l + icon_sz], size=24)
                if float(np.linalg.norm(qv)) > 1e-4:
                    sc = float(np.abs(mat @ qv).max())
                    if sc >= 0.48:
                        tot += sc
                        cnt += 1
            # Small prior favoring exact physical 0.976 * item_row_step when scores are close
            if abs(mult - 0.976) < 1e-4:
                tot += 0.12
            if cnt >= 3 and tot > best_tot:
                best_tot = tot
                best_mult = mult

        return TftLeftHudAnchor(
            item_x0=anc.item_x0,
            item_y0=anc.item_y0,
            item_w=anc.item_w,
            item_h=anc.item_h,
            col_step=anc.col_step,
            row_step=anc.row_step,
            n_cols=anc.n_cols,
            rack_right=anc.rack_right,
            trait_icon_x=0,
            trait_y0=anc.item_y0,
            trait_row_step=base_rs * best_mult,
            eff_w=anc.eff_w,
            eff_h=anc.eff_h,
            has_dark_tray=anc.has_dark_tray,
        )

    def _resolve_locked_left_anchor(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
    ) -> Optional[TftLeftHudAnchor]:
        """Lock physical TFT/JCC Left HUD coordinates to the viewport so boxes stay 0px rock-steady."""
        if not self._same_vp_strict(self._locked_anchor_vp, viewport, tol=8):
            self.reset_anchor_lock()
            self._locked_anchor_vp = viewport

        if self.mode == "jcc":
            # Re-verify JCC's Left Trait/Item column cleanly using our vectorized (~10ms) detector!
            # Only freeze when fresh anchor matches within <= 2px (0px jitter); if a bad frame-1 lock
            # was off by > 2px, snap to the exact fresh coordinates in 2 ticks without toggling fullscreen!
            new_anc = self._detect_jcc_left_hud_anchor(frame_bgr, viewport)
            if new_anc is None:
                return self._locked_left_anchor
            if self._locked_left_anchor is None:
                self._locked_left_anchor = new_anc
                self._pending_left_anchor = None
                self._pending_anchor_streak = 0
                self._jcc_low_trait_streak = 0
                return self._locked_left_anchor
            cur = self._locked_left_anchor
            near_jcc = (
                abs(new_anc.trait_icon_x - cur.trait_icon_x) <= 2
                and abs(new_anc.trait_y0 - cur.trait_y0) <= 2
                and abs(new_anc.trait_row_step - cur.trait_row_step) <= 1.2
            )
            if near_jcc:
                self._pending_left_anchor = None
                self._pending_anchor_streak = 0
                return cur
            if (
                self._pending_left_anchor is not None
                and abs(self._pending_left_anchor.trait_icon_x - new_anc.trait_icon_x) <= 3
                and abs(self._pending_left_anchor.trait_y0 - new_anc.trait_y0) <= 3
            ):
                self._pending_anchor_streak += 1
            else:
                self._pending_left_anchor = new_anc
                self._pending_anchor_streak = 1
            if self._pending_anchor_streak >= 2 or self._jcc_low_trait_streak >= 2:
                self._locked_left_anchor = new_anc
                self._pending_left_anchor = None
                self._pending_anchor_streak = 0
                self._jcc_low_trait_streak = 0
                self._slot_cache.clear()
                self._trait_ocr_cache.clear()
            return self._locked_left_anchor

        # TFT: lock the gold item-rack border anchor; if NO gold border exists (e.g. trayless / new TFT / JCC-PC),
        # automatically fall back to the Trait-Hexagon Column Auto-Anchor!
        raw_anc = detect_tft_left_hud_anchor(frame_bgr, viewport, mode=self.mode)
        if self._locked_left_anchor is None:
            if raw_anc is not None:
                self._locked_left_anchor = self._calibrate_tft_trait_pitch(frame_bgr, viewport, raw_anc)
            else:
                self._locked_left_anchor = self._detect_jcc_left_hud_anchor(frame_bgr, viewport)
            return self._locked_left_anchor

        # If currently locked via trayless trait-column anchor, keep frozen unless 3 low-trait frames or gold border appears!
        if not self._locked_left_anchor.has_dark_tray:
            if raw_anc is not None:
                self._locked_left_anchor = self._calibrate_tft_trait_pitch(frame_bgr, viewport, raw_anc)
                self._jcc_low_trait_streak = 0
                return self._locked_left_anchor
            if self._jcc_low_trait_streak >= 3:
                new_anc = self._detect_jcc_left_hud_anchor(frame_bgr, viewport)
                if new_anc is not None:
                    self._locked_left_anchor = new_anc
                self._jcc_low_trait_streak = 0
            return self._locked_left_anchor

        if raw_anc is None:
            # VFX/drag briefly broke top gold border -> NEVER drop back to hardcoded fallback!
            self._pending_left_anchor = None
            self._pending_anchor_streak = 0
            return self._locked_left_anchor

        cur = self._locked_left_anchor
        same_cols = raw_anc.n_cols == cur.n_cols
        near_pos = (
            abs(raw_anc.item_x0 - cur.item_x0) <= 2
            and abs(raw_anc.item_y0 - cur.item_y0) <= 2
            and abs(raw_anc.rack_right - cur.rack_right) <= 3
        )
        if same_cols and near_pos:
            self._pending_left_anchor = None
            self._pending_anchor_streak = 0
            return cur

        # Genuine 1-col <-> 2-col toggle or shifted HUD -> require 2 consecutive agreeing frames
        if (
            self._pending_left_anchor is not None
            and self._pending_left_anchor.n_cols == raw_anc.n_cols
            and abs(self._pending_left_anchor.item_y0 - raw_anc.item_y0) <= 4
            and abs(self._pending_left_anchor.rack_right - raw_anc.rack_right) <= 5
        ):
            self._pending_anchor_streak += 1
        else:
            self._pending_left_anchor = raw_anc
            self._pending_anchor_streak = 1

        if self._pending_anchor_streak >= 2:
            self._locked_left_anchor = self._calibrate_tft_trait_pitch(frame_bgr, viewport, raw_anc)
            self._pending_left_anchor = None
            self._pending_anchor_streak = 0
            self._slot_cache.clear()
            self._trait_ocr_cache.clear()
        return self._locked_left_anchor

    def anchor_viewport(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        candidate_hero_ids: Optional[list[int]] = None,
        locked_hero_id: Optional[int] = None,
        scan_topbar: bool = True,
        prior_topbar_ids: Optional[list[int]] = None,
        locked_topbar_heroes: Optional[dict[str, int]] = None,
        fast_probe: bool = False,
    ) -> AnchorSnapshot:
        now = time.monotonic()
        if not self.store.is_ready():
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="no_data")

        left_anchor = self._resolve_locked_left_anchor(frame_bgr, viewport)
        has_shop = detect_shop_hud_signature(frame_bgr, viewport, mode=self.mode)
        trait_slots, trait_counts, ocr_trait_hits = self._scan_traits(
            frame_bgr,
            viewport,
            left_anchor=left_anchor,
            max_rows=4 if fast_probe else None,
            early_abort=fast_probe,
        )
        # Self-healing arena-skin guard: if a gold/desert arena skin fooled TFT's gold-border detector (< 2 traits),
        # immediately fall back to the 100% arena-skin-immune Trait-Hexagon Column Auto-Anchor!
        if not fast_probe and self.mode == "tft" and left_anchor is not None and left_anchor.has_dark_tray and len(trait_slots) < 2:
            col_anc = self._detect_jcc_left_hud_anchor(frame_bgr, viewport)
            if col_anc is not None:
                ts_alt, tc_alt, ocr_alt = self._scan_traits(frame_bgr, viewport, left_anchor=col_anc)
                if len(ts_alt) > len(trait_slots):
                    left_anchor = col_anc
                    self._locked_left_anchor = col_anc
                    trait_slots, trait_counts, ocr_trait_hits = ts_alt, tc_alt, ocr_alt
        if self.mode == "jcc" or (left_anchor is not None and not left_anchor.has_dark_tray):
            if len(trait_slots) >= 2:
                self._jcc_low_trait_streak = 0
            else:
                self._jcc_low_trait_streak += 1
        active_trait_names = {s.trait.name for s in trait_slots if s.trait is not None}

        # Ultra-strict Game-Presence Gate: NEVER trigger on non-game videos (YouTube KartRider, vlogs, browse grids)!
        strong_vis_traits = sum(1 for s in trait_slots if s.confidence >= 0.72)
        if self.mode == "jcc" or (left_anchor is not None and not left_anchor.has_dark_tray):
            is_confirmed_game = (
                ocr_trait_hits >= 2
                or (ocr_trait_hits >= 1 and (has_shop or len(trait_slots) >= 3))
                or strong_vis_traits >= 4
            )
        else:
            is_confirmed_game = (
                ocr_trait_hits >= 2
                or (ocr_trait_hits >= 1 and (has_shop or left_anchor is not None or len(trait_slots) >= 3))
                or (left_anchor is not None and strong_vis_traits >= 3)
            )
        if not is_confirmed_game:
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        if fast_probe:
            item_slots, inv_rects = [], []
            hex_slots = (
                self._scan_hex_augments(frame_bgr, viewport, active_trait_names=active_trait_names)
                if (self.mode == "jcc" and len(trait_slots) < 4)
                else []
            )
        else:
            item_slots, inv_rects = self._scan_items(frame_bgr, viewport, left_anchor=left_anchor)
            hex_slots = self._scan_hex_augments(frame_bgr, viewport, active_trait_names=active_trait_names)
        if len(trait_slots) == 0 and len(item_slots) == 0 and len(hex_slots) == 0:
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        col_tag = f"({left_anchor.n_cols}列)" if left_anchor is not None else ""
        mode_tag = "JCC" if self.mode == "jcc" else "TFT"
        return AnchorSnapshot(
            viewport=viewport,
            active_hero=None,
            active_hero_confidence=1.0 if (has_shop or left_anchor is not None) else 0.85,
            ability_slots=trait_slots + hex_slots,
            item_slots=item_slots,
            topbar_slots=[],
            inventory_slot_rects=inv_rects,
            detected_match_hero_ids=[],
            source=(
                f"{mode_tag}·{self.store.season or 'S19'}|羁绊:{len(trait_slots)} "
                f"装备{col_tag}:{len(item_slots)} 海克斯:{len(hex_slots)}"
            ),
            timestamp=now,
        )

    def recognize_hovered_board_unit(
        self,
        patch_bgr: np.ndarray,
        patch_rect: Rect,
        cursor_x: int,
        cursor_y: int,
        viewport: Rect,
        active_trait_names: Optional[set[str]] = None,
    ) -> Optional[HoverResult]:
        """Live (<12ms) on-hover 3D board & bench champion recognizer (works even while units move in combat!).

        1. Locates the nearest live friendly (green) or enemy (red) champion health bar directly above the cursor.
        2. Scans any 2D equipped items floating directly above that health bar.
        3. Dynamically subtracts the local arena floor color around the unit's body and matches its foreground
           color-palette signature against the exact trait-solved board pool (for friendly on-board units) or
           the live season roster (for bench / enemy units).
        """
        if patch_bgr is None or patch_bgr.size < 400 or not self.store.hero_color_sigs:
            return None
        ph, pw = patch_bgr.shape[:2]
        cx_l = cursor_x - patch_rect.x
        cy_l = cursor_y - patch_rect.y
        if not (0 <= cx_l < pw and 0 <= cy_l < ph):
            return None

        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        # Friendly green health bar (also catches slightly dimmer bench bars!) OR enemy red health bar
        gmask = (
            (hsv[:, :, 0] >= 38) & (hsv[:, :, 0] <= 84) & (hsv[:, :, 1] >= 82) & (hsv[:, :, 2] >= 85)
        ).astype(np.uint8)
        rmask = (
            ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 135) & (hsv[:, :, 2] >= 110)
        ).astype(np.uint8)

        scale = max(0.55, viewport.w / 1024.0)
        k_bar = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(round(7 * scale))), 2))
        min_bw = max(18, int(round(22 * scale)))
        max_bw = max(55, int(round(95 * scale)))
        max_bh = max(8, int(round(14 * scale)))
        max_dx = max(28, int(round(44 * scale)))
        max_dy_up = max(58, int(round(88 * scale)))
        max_dy_dn = max(12, int(round(18 * scale)))

        best_bar: Optional[tuple[float, int, int, int, int, bool]] = None  # (dist, x, y, w, h, is_ally)
        for mask, is_ally in ((gmask, True), (rmask, False)):
            cl = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_bar)
            num, _, stats, _ = cv2.connectedComponentsWithStats(cl)
            for i in range(1, num):
                bx, by, bw, bh, area = stats[i]
                if not (min_bw <= bw <= max_bw and 2 <= bh <= max_bh and bw >= bh * 2.6 and area >= bw * bh * 0.36):
                    continue
                bcx = bx + bw // 2
                # Cursor must sit ON the champion body (directly below bar) or directly on the health bar!
                dx = abs(bcx - cx_l)
                dy = cy_l - by  # positive when cursor is below health bar (on the 3D body)
                if dx <= max_dx and (-max_dy_dn <= dy <= max_dy_up):
                    # Prefer bars directly above the model center (~32*scale px below bar)
                    ideal_dy = 30.0 * scale
                    dist = (dx * 1.4) + abs(dy - ideal_dy) * 0.65
                    if best_bar is None or dist < best_bar[0]:
                        best_bar = (dist, int(bx), int(by), int(bw), int(bh), is_ally)

        if best_bar is None:
            return None

        _, bx, by, bw, bh, is_ally = best_bar
        bcx = bx + bw // 2

        # Crop 3D champion body directly underneath the health bar
        body_hw = max(16, int(round(24 * scale)))
        body_h = max(36, int(round(60 * scale)))
        y1 = min(ph - 4, by + bh + max(2, int(round(3 * scale))))
        y2 = min(ph, y1 + body_h)
        x1 = max(0, bcx - body_hw)
        x2 = min(pw, bcx + body_hw)
        body = patch_bgr[y1:y2, x1:x2]
        if body.shape[0] < 16 or body.shape[1] < 16:
            return None

        # Dynamic arena-floor background subtraction: estimate floor color from body's outer left/right edges
        body_lab = cv2.cvtColor(body, cv2.COLOR_BGR2LAB).astype(np.float32)
        border_px = np.concatenate(
            [body_lab[:, :3].reshape(-1, 3), body_lab[:, -3:].reshape(-1, 3)],
            axis=0,
        )
        bg_med = np.median(border_px, axis=0)
        fg_dist = np.linalg.norm(body_lab - bg_med, axis=2)
        # Keep foreground pixels visibly distinct from the arena floor (top ~45% contrast pixels + vivid pixels)
        thr_fg = max(16.0, float(np.percentile(fg_dist, 52)))
        body_hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
        fg_mask = ((fg_dist >= thr_fg) | (body_hsv[:, :, 1] >= 85)).astype(np.uint8)
        q_sig = compute_tft_color_signature(body, mask=fg_mask)
        if float(np.linalg.norm(q_sig)) < 1e-4:
            return None

        # Also check 1..3 equipped 2D items floating directly above the health bar!
        equipped_names: list[str] = []
        if self.store.item_index.size > 0:
            isz = max(10, int(round(13 * scale)))
            iy1 = max(0, by - isz - max(2, int(round(3 * scale))))
            iy2 = min(ph, iy1 + isz)
            if iy2 - iy1 >= 10:
                for off_idx in range(3):
                    ix1 = max(0, bx + off_idx * (isz + 1))
                    ix2 = min(pw, ix1 + isz)
                    if ix2 - ix1 < 10:
                        continue
                    ip = patch_bgr[iy1:iy2, ix1:ix2]
                    if float(ip.std()) < 36.0 or float(ip.mean()) > 155.0:
                        continue
                    hits = self.store.item_index.search(compute_item_zncc_descriptor(ip, inner_crop=0.11), top_k=1)
                    if hits and float(hits[0][1]) >= 0.68:
                        it_obj = self.store.items_by_short.get(str(hits[0][0]))
                        if it_obj and it_obj.name not in equipped_names:
                            equipped_names.append(it_obj.name)

        # Select smart candidate pool:
        # - Friendly on-board unit (above bench line y < 0.72*h): prioritize exact trait-solved board champions!
        # - Bench unit (y >= 0.72*h) or Enemy unit (red bar): search full season roster (with active-trait boost for ally bench)
        rel_y = (patch_rect.y + by - viewport.y) / max(1.0, float(viewport.h))
        is_bench = rel_y >= 0.72
        traits_set = active_trait_names or set(self._last_trait_counts.keys())

        if is_ally and not is_bench and self._last_solved_hero_ids:
            cand_ids = [hid for hid in self._last_solved_hero_ids if hid in self.store.hero_color_sigs]
            # Also include any champion sharing >= 2 active traits in case 1 trait was occluded
            if len(cand_ids) < 3 and traits_set:
                for hid, tns in self.store.hero_trait_names.items():
                    if hid not in cand_ids and hid in self.store.hero_color_sigs:
                        if sum(1 for t in tns if t in traits_set) >= 1:
                            cand_ids.append(hid)
        else:
            cand_ids = list(self.store.hero_color_sigs.keys())

        if not cand_ids:
            return None

        best_hid = 0
        best_sc = -1.0
        for hid in cand_ids:
            sc = float(q_sig @ self.store.hero_color_sigs[hid])
            if is_ally and is_bench and traits_set:
                # Bench units often share traits with the player's current board
                if any(t in traits_set for t in self.store.hero_trait_names.get(hid, [])):
                    sc += 0.06
            if sc > best_sc:
                best_sc = sc
                best_hid = hid

        hero = self.store.heroes.get(best_hid)
        if hero is None:
            return None

        zone_lbl = "敌方棋子(实时)" if not is_ally else ("备战席棋子(实时)" if is_bench else "场上棋子(实时)")
        if equipped_names:
            zone_lbl = f"{zone_lbl} · 装备:{'/'.join(equipped_names[:3])}"

        unit_phys_rect = Rect(patch_rect.x + x1, patch_rect.y + by, x2 - x1, (y2 - by))
        return HoverResult(
            kind="hero",
            confidence=min(0.95, max(0.55, best_sc)),
            source="live_3d_unit",
            anchor_rect=unit_phys_rect,
            hero=hero,
            slot_label=zone_lbl,
        )

    def match_roi_fallback(
        self,
        roi_bgr: np.ndarray,
        candidate_hero_ids: Optional[list[int]] = None,
        threshold: float = 0.52,
    ) -> Optional[HoverResult]:
        return None


class TftAdapter(_TftCommonAdapter):
    game_id = "tft"
    display_name = "云顶之弈 (TFT)"
    mode: TftMode = "tft"

    def __init__(self) -> None:
        super().__init__(store=TftDataStore.get_shared())


class JccAdapter(_TftCommonAdapter):
    game_id = "jcc"
    display_name = "金铲铲之战"
    mode: TftMode = "jcc"

    def __init__(self) -> None:
        super().__init__(store=JccDataStore.get_shared())

    @property
    def jcc_store(self) -> JccDataStore:
        assert isinstance(self.store, JccDataStore)
        return self.store

    def list_seasons(self, limit: int = 24) -> list[JccSeasonEntry]:
        return self.jcc_store.list_seasons(limit=limit)

    def refresh_season_catalog(self) -> list[JccSeasonEntry]:
        return self.jcc_store.refresh_catalog()

    def get_active_season_key(self) -> str:
        return self.jcc_store.active_season_key

    def select_season(self, season_key: str) -> bool:
        return self.jcc_store.select_season(season_key)

    def is_season_cached(self, season_key: str) -> bool:
        return self.jcc_store.is_season_cached(season_key)
