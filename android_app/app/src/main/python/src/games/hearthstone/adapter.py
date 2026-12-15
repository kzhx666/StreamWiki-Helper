"""Hearthstone (炉石传说 — 酒馆战棋 & 传统对战/竞技场) Hybrid Vision Adapter.

- Automatically distinguishes Battlegrounds vs Constructed/Arena mode on every frame
- Detects 1..7 dynamically centered board minions & tavern spells using Contiguous-Symmetric
  Parity Selection (ZERO floating false boxes on empty board!) + Oval-Art Masked RGB+Sobel ZNCC
- Identifies Hero Portraits & Hero Powers (including Battlegrounds Hero + Hero Power + Triple text)
- Strict Game-Presence Gate + Anti-Jitter Anchor Lock
"""

from __future__ import annotations

import time
from typing import Callable, Optional

import cv2
import numpy as np

from src.core.models import (
    AbilityInfo,
    AnchoredSlot,
    AnchorSnapshot,
    HeroInfo,
    HoverResult,
    ItemInfo,
    Rect,
)
from src.core.vision import SlotDeltaCache
from src.games.base import GameAdapter
from src.games.hearthstone.data_sync import (
    HearthstoneDataStore,
    compute_hs_gray_sobel_oval_descriptor,
    compute_hs_hand_wedge_descriptor,
    compute_hs_lb_portrait_descriptor,
    compute_hs_oval_art_descriptor,
    enhance_hs_small_patch,
)
from src.games.hearthstone.hud_layout import (
    HearthstoneHudAnchor,
    detect_bg_dual_bot_hero_power,
    detect_hearthstone_hud_anchor,
    get_hearthstone_bg_leaderboard_rects,
    get_hearthstone_hero_rects,
    get_hearthstone_row_candidate_rects,
    inspect_bg_leaderboard_tile_border,
    refine_bg_leaderboard_offset,
)


def _is_empty_hs_board_spot(patch_bgr: np.ndarray) -> bool:
    """Reject smooth empty wood/sand/stone board patches quickly before card matching."""
    if patch_bgr is None or patch_bgr.size == 0:
        return True
    h, w = patch_bgr.shape[:2]
    if h < 20 or w < 16:
        return True
    # Real Hearthstone minion ovals have strong internal contrast & dark oval frame edges
    inner = patch_bgr[int(h * 0.14) : int(h * 0.80), int(w * 0.14) : int(w * 0.86)]
    if inner.size == 0:
        return True
    if float(inner.std()) < 26.0:
        return True
    g = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    edge_mean = float(np.sqrt(gx * gx + gy * gy).mean())
    if edge_mean < 24.0:
        return True
    return False


class HearthstoneAdapter(GameAdapter):
    game_id = "hearthstone"
    display_name = "炉石传说"

    def __init__(self) -> None:
        self.store = HearthstoneDataStore()
        self._last_anchor: Optional[HearthstoneHudAnchor] = None
        self._last_vp: Optional[Rect] = None
        self._last_bg_hero: Optional[HeroInfo] = None
        self._last_bg_hero_vp: Optional[Rect] = None
        # Per-match Hero Power latches (survive face-down flips after using Hero Power or during BG Combat!)
        self._latched_bot_hp: Optional[AbilityInfo] = None
        self._latched_bot_hp2: Optional[AbilityInfo] = None
        self._latched_is_dual_hp: bool = False
        self._latched_bot_hp_mode: Optional[bool] = None
        self._latched_bot_hp_hero_cid: str = ""
        self._latched_top_hp: Optional[AbilityInfo] = None
        self._latched_top_hp_mode: Optional[bool] = None
        self._latched_top_hp_hero_cid: str = ""
        self._latched_cons_bot_hero: Optional[HeroInfo] = None
        self._latched_cons_top_hero: Optional[HeroInfo] = None
        # Per-match BG left 8-player leaderboard roster memory & physical frame-anchor offset lock
        self._bg_lb_roster_memory: dict[str, tuple[HeroInfo, np.ndarray]] = {}
        self._lb_offset_lock: Optional[tuple[int, int]] = None
        self._lb_tile_cache: dict[int, tuple[np.ndarray, list[tuple[float, float, float, str]]]] = {}
        self._slot_cache = SlotDeltaCache(fp_size=16, inner_crop=0.10, max_hits=40)

    def reset_anchor_lock(self) -> None:
        self._last_anchor = None
        self._last_vp = None
        self._last_bg_hero = None
        self._last_bg_hero_vp = None
        self._latched_bot_hp = None
        self._latched_bot_hp2 = None
        self._latched_is_dual_hp = False
        self._latched_bot_hp_mode = None
        self._latched_bot_hp_hero_cid = ""
        self._latched_top_hp = None
        self._latched_top_hp_mode = None
        self._latched_top_hp_hero_cid = ""
        self._latched_cons_bot_hero = None
        self._latched_cons_top_hero = None
        self._bg_lb_roster_memory.clear()
        self._lb_offset_lock = None
        self._lb_tile_cache.clear()
        self._slot_cache.clear()

    @staticmethod
    def _same_viewport(a: Optional[Rect], b: Optional[Rect], tol: int = 24) -> bool:
        if a is None or b is None:
            return False
        return (
            abs(a.x - b.x) <= tol
            and abs(a.y - b.y) <= tol
            and abs(a.w - b.w) <= tol
            and abs(a.h - b.h) <= tol
        )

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

    def get_data_version(self) -> str:
        return self.store.get_data_version()

    def list_heroes(self) -> list[HeroInfo]:
        return sorted(self.store.heroes.values(), key=lambda h: h.name)

    def list_items(self) -> list[ItemInfo]:
        # Battlegrounds cards first (by tavern tier), then Constructed cards (by cost)
        bg = sorted(self.store.bg_cards_by_cid.values(), key=lambda i: (i.neutral_tier if i.neutral_tier > 0 else 9, i.name))
        cons = sorted(self.store.cons_cards_by_cid.values(), key=lambda i: (i.cost, i.name))
        return bg + cons

    def get_hero(self, hero_id: int) -> Optional[HeroInfo]:
        return self.store.heroes.get(hero_id)

    def _crop_local(self, frame_bgr: np.ndarray, viewport: Rect, rect: Rect) -> Optional[np.ndarray]:
        fh, fw = frame_bgr.shape[:2]
        x1 = max(0, rect.x - viewport.x)
        y1 = max(0, rect.y - viewport.y)
        x2 = min(fw, rect.x2 - viewport.x)
        y2 = min(fh, rect.y2 - viewport.y)
        if x2 - x1 < 12 or y2 - y1 < 12:
            return None
        return frame_bgr[y1:y2, x1:x2]

    def _match_oval_card(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        rect: Rect,
        is_bg: bool,
        step: int,
        allow_tavern_spell: bool = False,
    ) -> tuple[Optional[ItemInfo], float, Rect, float]:
        """Match a board minion/tavern spell oval. Returns `(card, score, snapped_rect, margin_over_second)`."""
        idx = self.store.bg_board_index if is_bg else self.store.cons_board_index
        card_map = self.store.bg_cards_by_cid if is_bg else self.store.cons_cards_by_cid
        if idx.size == 0 or idx.matrix is None:
            return None, 0.0, rect, 0.0

        center = self._crop_local(frame_bgr, viewport, rect)
        if _is_empty_hs_board_spot(center):
            return None, 0.0, rect, 0.0

        # 5-point cross shift (2x faster than 3x3 while absorbing +-step alignment jitter!)
        q_vecs: list[np.ndarray] = []
        q_shifts: list[tuple[int, int]] = []
        for dx, dy in ((0, 0), (-step, 0), (step, 0), (0, -step), (0, step)):
            p = self._crop_local(frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h))
            if p is not None:
                q_vecs.append(compute_hs_oval_art_descriptor(p))
                q_shifts.append((dx, dy))
        if not q_vecs:
            return None, 0.0, rect, 0.0

        q_mat = np.stack(q_vecs, axis=0)
        scores = q_mat @ idx.matrix.T  # (n_shifts, N_rows)
        best_sh_per_row = np.argmax(scores, axis=0)
        best_sc_per_row = scores[best_sh_per_row, np.arange(scores.shape[1])]

        # Aggregate best score per unique cid (so 2 crops of the same card don't deflate margin!)
        top_k = min(24, len(best_sc_per_row))
        top_i = np.argpartition(best_sc_per_row, -top_k)[-top_k:]
        cid_best: dict[str, tuple[float, float, tuple[int, int]]] = {}
        for ri in top_i:
            cid = idx.keys[int(ri)]
            it_cand = card_map.get(cid)
            # Bottom player board can ONLY hold Minions (never Tavern Spells like 慎重投资/点金之触!)
            if is_bg and (not allow_tavern_spell) and (it_cand is None or not any("身材" in st_t for st_t in it_cand.stats)):
                continue
            raw = float(best_sc_per_row[int(ri)])
            eff = raw + (0.04 if (is_bg and cid in self.store.bg_active_pool_cids) else 0.0)
            sh = q_shifts[int(best_sh_per_row[int(ri)])]
            prev_c = cid_best.get(cid)
            if prev_c is None or eff > prev_c[0]:
                cid_best[cid] = (eff, raw, sh)

        ranked_cids = sorted(cid_best.items(), key=lambda kv: -kv[1][0])
        if not ranked_cids:
            return None, 0.0, rect, 0.0
        best_cid, (_, best_raw, best_sh) = ranked_cids[0]
        second_raw = ranked_cids[1][1][1] if len(ranked_cids) > 1 else 0.0
        margin = max(0.0, best_raw - second_raw)

        # Detect bright Golden Divine Shield bubble (V>=185! Never matches warm tan wooden board!) or Cyan Reborn VFX!
        ch_h, ch_w = center.shape[:2]
        in_hsv = cv2.cvtColor(
            center[int(ch_h * 0.14) : int(ch_h * 0.78), int(ch_w * 0.14) : int(ch_w * 0.86)],
            cv2.COLOR_BGR2HSV,
        )
        gold_frac = float(
            ((in_hsv[:, :, 0] >= 16) & (in_hsv[:, :, 0] <= 36) & (in_hsv[:, :, 1] >= 70) & (in_hsv[:, :, 2] >= 165)).mean()
        )
        cyan_frac = float(
            ((in_hsv[:, :, 0] >= 84) & (in_hsv[:, :, 0] <= 114) & (in_hsv[:, :, 1] >= 110) & (in_hsv[:, :, 2] >= 90)).mean()
        )

        # Color-immune Grayscale+Sobel rescue whenever RGB score is weak (recovers Golden Divine Shield,
        # Stealth smoke haze, Taunt glow, and Cyan Reborn minions without ever false-matching empty wood!)
        low_sat_stealth = float(in_hsv[:, :, 1].mean()) < 62.0
        if is_bg and best_raw < 0.56 and (gold_frac >= 0.20 or cyan_frac >= 0.24 or low_sat_stealth):
            g_idx = self.store.bg_board_gray_index
            if g_idx.size > 0 and g_idx.matrix is not None:
                gq_vecs = []
                for dx, dy in ((0, 0), (-step, 0), (step, 0), (0, -step), (0, step)):
                    p = self._crop_local(frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h))
                    if p is not None:
                        gq_vecs.append(compute_hs_gray_sobel_oval_descriptor(p))
                if gq_vecs:
                    g_sc = (np.stack(gq_vecs, axis=0) @ g_idx.matrix.T).max(axis=0)
                    g_top = np.argpartition(g_sc, -min(16, len(g_sc)))[-min(16, len(g_sc)) :]
                    g_ranked = []
                    for ri in g_top:
                        cid_g = g_idx.keys[int(ri)]
                        it_g = card_map.get(cid_g)
                        if (not allow_tavern_spell) and (it_g is None or not any("身材" in st_t for st_t in it_g.stats)):
                            continue
                        raw_g = float(g_sc[int(ri)])
                        eff_g = raw_g + (0.05 if cid_g in self.store.bg_active_pool_cids else 0.0)
                        g_ranked.append((eff_g, raw_g, cid_g))
                    g_ranked.sort(reverse=True)
                    if g_ranked:
                        _, g_best_raw, g_best_cid = g_ranked[0]
                        g_sec_raw = g_ranked[1][1] if len(g_ranked) > 1 else 0.0
                        g_margin = max(0.0, g_best_raw - g_sec_raw)
                        is_active_vfx = (gold_frac >= 0.20 or low_sat_stealth) and g_best_cid in self.store.bg_active_pool_cids
                        if (g_best_raw >= 0.42 and (g_margin >= 0.045 or g_best_raw >= 0.49)) or (
                            is_active_vfx and g_best_raw >= 0.35
                        ):
                            best_cid = g_best_cid
                            best_raw = max(best_raw, g_best_raw + (0.12 if is_active_vfx else 0.06))
                            margin = max(margin, g_margin, 0.09 if is_active_vfx else 0.0)

        # Reborn cyan-wash retired-card guard
        if is_bg and best_cid and (best_cid not in self.store.bg_active_pool_cids) and best_raw < 0.58 and cyan_frac >= 0.30:
            best_raw *= 0.85

        card = card_map.get(best_cid)
        snapped = Rect(rect.x + best_sh[0], rect.y + best_sh[1], rect.w, rect.h)

        # In Battlegrounds top tavern row, also check rectangular Tavern Spell upper-art framing!
        if is_bg and allow_tavern_spell and best_raw < 0.56:
            sp_x1 = rect.x + int(round(rect.w * 0.10))
            sp_w = max(16, int(round(rect.w * 0.80)))
            sp_y1 = rect.y + int(round(rect.h * 0.14))
            sp_h = max(16, int(round(rect.h * 0.56)))
            sp_vecs: list[np.ndarray] = []
            for dx, dy in ((0, 0), (-step, 0), (step, 0), (0, -step), (0, step)):
                p = self._crop_local(frame_bgr, viewport, Rect(sp_x1 + dx, sp_y1 + dy, sp_w, sp_h))
                if p is not None:
                    sp_vecs.append(compute_hs_oval_art_descriptor(p))
            if sp_vecs:
                sp_scores = np.stack(sp_vecs, axis=0) @ idx.matrix.T
                sp_best_per_row = sp_scores.max(axis=0)
                top_s = np.argpartition(sp_best_per_row, -min(16, len(sp_best_per_row)))[-min(16, len(sp_best_per_row)) :]
                for ri in top_s:
                    cid_s = idx.keys[int(ri)]
                    it_s = card_map.get(cid_s)
                    if it_s is None or any("身材" in st_t for st_t in it_s.stats) or not any("铸币" in st_t for st_t in it_s.stats):
                        continue
                    sc_s = float(sp_best_per_row[int(ri)])
                    if sc_s > best_raw and sc_s >= 0.54:
                        best_raw = sc_s
                        card = it_s
                        snapped = rect
                        margin = max(margin, 0.10)

        return card, min(0.99, best_raw), snapped, margin

    def _scan_board_row(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        anchor: HearthstoneHudAnchor,
        row: str,
        threshold: float = 0.52,
    ) -> list[AnchoredSlot]:
        """Scan 1..7 dynamically centered minions/tavern spells on a board row using strict contiguous symmetry!"""
        step = max(2, int(round(anchor.game_w / 340.0)))
        label_prefix = "敌方/酒馆" if row == "top" else "己方随从"

        def _eval_parity(parity: str) -> tuple[float, list[AnchoredSlot]]:
            cands = get_hearthstone_row_candidate_rects(anchor, row, parity)
            n_total = len(cands)  # 7 for odd, 6 for even
            per_slot: list[tuple[Optional[ItemInfo], float, Rect, bool, float]] = []
            for slot_i, r in cands:
                center_p = self._crop_local(frame_bgr, viewport, r)
                occupied = not _is_empty_hs_board_spot(center_p)
                ckey = f"brd:{'bg' if anchor.is_bg else 'cs'}:{row}:{parity}:{slot_i}"
                if not occupied:
                    self._slot_cache.invalidate(ckey)
                    per_slot.append((None, 0.0, r, False, 0.0))
                else:
                    b_hit, b_cached = self._slot_cache.get(
                        ckey, center_p, r, mad_thr=6.5, cos_thr=0.965, min_lock_conf=0.0, allow_none_lock=True
                    )
                    if b_hit and isinstance(b_cached, tuple) and len(b_cached) == 4:
                        it, sc, sr, mg = b_cached
                        per_slot.append((it, sc, sr, True, mg))
                    else:
                        it, sc, sr, mg = self._match_oval_card(
                            frame_bgr, viewport, r, anchor.is_bg, step, allow_tavern_spell=(row == "top")
                        )
                        self._slot_cache.put(ckey, center_p, (it, sc, sr, mg), 1.0, r)
                        per_slot.append((it, sc, sr, True, mg))

            # Evaluate ONLY legal centered contiguous counts N:
            # odd -> N in (1, 3, 5, 7); even -> N in (2, 4, 6)
            valid_counts = (1, 3, 5, 7) if parity == "odd" else (2, 4, 6)
            best_n_sc = 0.0
            best_slots: list[AnchoredSlot] = []
            for n_cnt in valid_counts:
                s_i = (n_total - n_cnt) // 2
                e_i = s_i + n_cnt
                slice_res = per_slot[s_i:e_i]
                occ_cnt = sum(1 for _, _, _, occ, _ in slice_res if occ)
                solid_cnt = sum(1 for it, sc, _, _, _ in slice_res if it is not None and sc >= threshold)
                # When >=2 siblings in this confirmed contiguous span already passed solid threshold,
                # allow an occupied sibling with strong margin (>=0.08) to pass at 0.44 (rescues Divine Shield / Tier-star occluded cards!)
                hits = [
                    (i_rel, it, sc, sr)
                    for i_rel, (it, sc, sr, occ, mg) in enumerate(slice_res)
                    if it is not None
                    and (sc >= threshold or (solid_cnt >= 2 and occ and sc >= 0.44 and mg >= 0.08))
                ]
                if n_cnt == 1:
                    min_hits = 1
                elif n_cnt == 2:
                    min_hits = 1 if (occ_cnt == 2 and any(sc >= 0.58 for _, _, sc, _ in hits)) else 2
                elif n_cnt in (3, 4):
                    min_hits = 2
                elif n_cnt == 5:
                    min_hits = 3
                else:
                    min_hits = 3 if occ_cnt >= n_cnt - 1 else 4
                if len(hits) < min_hits:
                    continue
                unmatched = n_cnt - len(hits)
                tot_sc = sum(sc for _, _, sc, _ in hits) - unmatched * 0.28
                if tot_sc > best_n_sc:
                    best_n_sc = tot_sc
                    best_slots = [
                        AnchoredSlot(
                            kind="item",
                            rect=sr,
                            label=f"{label_prefix}{i_rel + 1}",
                            confidence=sc,
                            item=it,
                        )
                        for i_rel, it, sc, sr in hits
                    ]
            return best_n_sc, best_slots

        odd_sc, odd_slots = _eval_parity("odd")
        even_sc, even_slots = _eval_parity("even")
        return odd_slots if odd_sc >= even_sc else even_slots

    def _scan_hand_cards(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        anchor: HearthstoneHudAnchor,
    ) -> list[AnchoredSlot]:
        """Landmark-anchored bottom hand scanner (1..10 cards, immune to multi-card fan overlap & zero empty-hand FP!).

        - Battlegrounds: locks onto physical Top-Left Purple Tavern-Tier Shields & Gold Coin Gems in y=0.84..0.95*eh
        - Constructed/Arena: locks onto physical Top-Left Blue Mana Crystals in y=0.86..0.97*eh, de-rotates fanned
          cards upright, and dynamically trims/masks right-side overlap when hand has 6-10 crowded cards!
        """
        h_idx = self.store.bg_hand_index if anchor.is_bg else self.store.cons_hand_index
        card_map = self.store.bg_cards_by_cid if anchor.is_bg else self.store.cons_cards_by_cid
        name_map = self.store.bg_cards_by_name if anchor.is_bg else self.store.cons_cards_by_name
        if h_idx.size == 0 or h_idx.matrix is None:
            return []

        from src.core.ocr import is_ocr_available, ocr_text_bgr

        x0, y0, ew, eh = anchor.game_x0, anchor.game_y0, anchor.game_w, anchor.game_h
        fh, fw = frame_bgr.shape[:2]

        # 1. Detect physical top-left card corner gems (ZERO false boxes on empty hands!)
        rx1 = max(0, x0 + int(round(0.30 * ew)) - viewport.x)
        rx2 = min(fw, x0 + int(round(0.64 * ew)) - viewport.x)
        ry1 = max(0, y0 + int(round((0.840 if anchor.is_bg else 0.855) * eh)) - viewport.y)
        ry2 = min(fh, y0 + int(round((0.945 if anchor.is_bg else 0.968) * eh)) - viewport.y)
        if rx2 - rx1 < 40 or ry2 - ry1 < 20:
            return []

        roi = frame_bgr[ry1:ry2, rx1:rx2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        if anchor.is_bg:
            # BG Hand top-left markers: Purple Tavern-Tier Shield (H=132..168, S>=60, V>=45)
            gem_mask = (
                (hsv[:, :, 0] >= 132) & (hsv[:, :, 0] <= 168) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 45)
            ).astype(np.uint8) * 255
        else:
            # Constructed/Arena Hand top-left markers: Royal-Blue Mana Crystal (H=100..125, S>=110, V>=95)
            gem_mask = (
                (hsv[:, :, 0] >= 100) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 95)
            ).astype(np.uint8) * 255

        k_sz = max(5, int(round(ew / 150.0)) | 1)
        closed = cv2.morphologyEx(gem_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))
        n_lbl, _, stats, cents = cv2.connectedComponentsWithStats(closed, connectivity=8)

        min_a = max(40, int(ew * eh * 0.00011))
        max_a = int(ew * eh * 0.0014)
        raw_gems: list[tuple[int, int, int]] = []  # (screen_x, screen_y, area)
        for i in range(1, n_lbl):
            area = int(stats[i, cv2.CC_STAT_AREA])
            wc = int(stats[i, cv2.CC_STAT_WIDTH])
            hc = int(stats[i, cv2.CC_STAT_HEIGHT])
            if min_a <= area <= max_a and 0.45 <= (wc / max(1, hc)) <= 1.85 and wc <= int(0.036 * ew):
                gx = viewport.x + rx1 + int(round(cents[i][0]))
                gy = viewport.y + ry1 + int(round(cents[i][1]))
                raw_gems.append((gx, gy, area))

        if not raw_gems:
            return []

        # Horizontal NMS (min_dx = 0.024*ew) merges split fragments of the same gem while separating 10-card fans!
        raw_gems.sort(key=lambda t: -t[2])
        min_dx = max(16, int(round(0.024 * ew)))
        gems: list[tuple[int, int]] = []
        for gx, gy, _ in raw_gems:
            if any(abs(gx - ogx) < min_dx for ogx, _ in gems):
                continue
            gems.append((gx, gy))
            if len(gems) >= 10:
                break
        gems.sort(key=lambda t: t[0])

        art_w = max(22, int(round(0.047 * ew)))
        art_h = max(22, int(round(0.076 * eh)))
        step = max(2, int(round(ew / 360.0)))
        out: list[AnchoredSlot] = []

        for i_g, (gx, gy) in enumerate(gems):
            # Exact calibrated art box right beside the top-left gem!
            ax = gx + int(round(0.004 * ew))
            ay = gy - int(round(0.008 * eh))
            # Dynamic occlusion awareness: if next hand card overlaps the right side, clamp visible width cleanly!
            vis_w = art_w
            if i_g + 1 < len(gems):
                gap_next = gems[i_g + 1][0] - ax
                if 16 <= gap_next < art_w:
                    vis_w = max(int(art_w * 0.62), gap_next)

            hand_rect = Rect(ax, ay, vis_w, art_h)
            hand_center = self._crop_local(frame_bgr, viewport, hand_rect)
            h_ckey = f"hand:{'bg' if anchor.is_bg else 'cs'}:{i_g}"
            h_hit, h_cached = self._slot_cache.get(
                h_ckey, hand_center, hand_rect, mad_thr=6.5, cos_thr=0.965, min_lock_conf=0.0, allow_none_lock=True
            )
            if h_hit:
                if isinstance(h_cached, tuple) and len(h_cached) == 2 and h_cached[0] is not None:
                    out.append(
                        AnchoredSlot(
                            kind="item",
                            rect=hand_rect,
                            label=f"手牌{len(out) + 1}",
                            confidence=min(0.99, float(h_cached[1])),
                            item=h_cached[0],
                        )
                    )
                continue

            best_it: Optional[ItemInfo] = None
            best_sc = 0.0
            second_sc = 0.0

            # De-rotate fanned Constructed hand cards upright based on horizontal fan position
            rel_fan = ((gx - (x0 + ew * 0.475)) / max(1.0, ew * 0.14))
            fan_ang = 0.0 if anchor.is_bg else float(np.clip(rel_fan * 12.0, -15.0, 15.0))

            for dx, dy in ((0, 0), (-step, 0), (step, 0), (0, -step), (0, step)):
                p_raw = self._crop_local(frame_bgr, viewport, Rect(ax + dx, ay + dy, vis_w, art_h))
                if p_raw is None or float(p_raw.std()) < 22.0:
                    continue
                if abs(fan_ang) >= 3.0:
                    ch_p, cw_p = p_raw.shape[:2]
                    M = cv2.getRotationMatrix2D((cw_p * 0.5, ch_p * 0.5), fan_ang, 1.0)
                    p_eval = cv2.warpAffine(p_raw, M, (cw_p, ch_p), borderMode=cv2.BORDER_REPLICATE)
                else:
                    p_eval = p_raw
                q = compute_hs_oval_art_descriptor(p_eval)
                hits = h_idx.search(q, top_k=3)
                if hits:
                    sc0 = float(hits[0][1])
                    sc1 = float(hits[1][1]) if len(hits) > 1 else 0.0
                    # Small active-pool boost in BG
                    cid0 = hits[0][0]
                    eff0 = sc0 + (0.04 if (anchor.is_bg and cid0 in self.store.bg_active_pool_cids) else 0.0)
                    if eff0 > best_sc:
                        best_sc = sc0
                        second_sc = sc1
                        best_it = card_map.get(cid0)

            # Fast Chinese title banner OCR rescue (just below the card art!)
            if (best_it is None or best_sc < 0.48) and is_ocr_available():
                ban_r = Rect(ax - 4, ay + art_h - 2, art_w + 8, max(16, int(round(eh * 0.036))))
                ban_p = self._crop_local(frame_bgr, viewport, ban_r)
                if ban_p is not None and float(ban_p.std()) >= 26.0:
                    ocr_s = ocr_text_bgr(ban_p)
                    if ocr_s and len(ocr_s) >= 2:
                        for nm_c, obj_c in name_map.items():
                            if len(nm_c) >= 3 and (nm_c in ocr_s or (len(ocr_s) >= 3 and ocr_s in nm_c)):
                                best_it = obj_c
                                best_sc = 0.85
                                second_sc = 0.0
                                break

            min_thr = 0.46 if anchor.is_bg else 0.54
            if best_it is not None and best_sc >= min_thr and (best_sc - second_sc >= 0.03 or best_sc >= 0.58):
                self._slot_cache.put(h_ckey, hand_center, (best_it, best_sc), 1.0, hand_rect)
                out.append(
                    AnchoredSlot(
                        kind="item",
                        rect=hand_rect,
                        label=f"手牌{len(out) + 1}",
                        confidence=min(0.99, best_sc),
                        item=best_it,
                    )
                )
            else:
                self._slot_cache.put(h_ckey, hand_center, None, 1.0, hand_rect)
        return out

    def _match_hero_power(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        rect: Rect,
        is_bg: bool,
        label: str,
        step: int,
        threshold: float = 0.56,
    ) -> Optional[AnchoredSlot]:
        idx = self.store.bg_hp_index if is_bg else self.store.cons_hp_index
        hp_map = self.store.bg_hp_by_cid if is_bg else self.store.cons_hp_by_cid
        if idx.size == 0 or idx.matrix is None:
            return None
        center = self._crop_local(frame_bgr, viewport, rect)
        if _is_empty_hs_board_spot(center):
            return None
        hp_ckey = f"hp:{'bg' if is_bg else 'cs'}:{label}"
        hp_hit, hp_cached = self._slot_cache.get(
            hp_ckey, center, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.58, allow_none_lock=True
        )
        if hp_hit:
            return hp_cached if isinstance(hp_cached, AnchoredSlot) else None

        best_cid = ""
        best_sc = 0.0
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                p = self._crop_local(frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h))
                if p is None:
                    continue
                hits = idx.search(compute_hs_oval_art_descriptor(p), top_k=1)
                if hits and hits[0][1] > best_sc:
                    best_cid, best_sc = hits[0][0], float(hits[0][1])
        if best_sc < threshold or best_cid not in hp_map:
            self._slot_cache.put(hp_ckey, center, None, 1.0, rect)
            return None
        sl_hp = AnchoredSlot(
            kind="ability",
            rect=rect,
            label=label,
            confidence=min(0.99, best_sc),
            ability=hp_map[best_cid],
        )
        self._slot_cache.put(hp_ckey, center, sl_hp, best_sc, rect)
        return sl_hp

    def _match_bg_hero(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        rect: Rect,
        step: int,
        threshold: float = 0.54,
    ) -> tuple[Optional[HeroInfo], float]:
        idx = self.store.bg_hero_index
        if idx.size == 0 or idx.matrix is None:
            return None, 0.0
        h_c = self._crop_local(frame_bgr, viewport, rect)
        h_ckey = f"bgh:{rect.y // 200}"
        h_hit, h_cached = self._slot_cache.get(
            h_ckey, h_c, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.58, allow_none_lock=False
        )
        if h_hit and isinstance(h_cached, tuple) and len(h_cached) == 2:
            return h_cached[0], float(h_cached[1])
        best_cid = ""
        best_sc = 0.0
        for dx, dy in ((0, 0), (-step, 0), (step, 0), (0, -step), (0, step)):
            p = self._crop_local(frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h))
            if p is None:
                continue
            hits = idx.search(compute_hs_oval_art_descriptor(p), top_k=1)
            if hits and hits[0][1] > best_sc:
                best_cid, best_sc = hits[0][0], float(hits[0][1])
        if best_sc < threshold:
            return None, 0.0
        res_h = self.store.bg_heroes_by_cid.get(best_cid)
        conf_h = min(0.99, best_sc)
        if res_h is not None and conf_h >= 0.58:
            self._slot_cache.put(h_ckey, h_c, (res_h, conf_h), conf_h, rect)
        return res_h, conf_h

    def _match_cons_hero(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        rect: Rect,
        step: int,
        threshold: float = 0.54,
    ) -> tuple[Optional[HeroInfo], float]:
        idx = self.store.cons_hero_index
        if idx.size == 0 or idx.matrix is None:
            return None, 0.0
        h_c = self._crop_local(frame_bgr, viewport, rect)
        h_ckey = f"csh:{rect.y // 200}"
        h_hit, h_cached = self._slot_cache.get(
            h_ckey, h_c, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.58, allow_none_lock=False
        )
        if h_hit and isinstance(h_cached, tuple) and len(h_cached) == 2:
            return h_cached[0], float(h_cached[1])
        best_cid = ""
        best_sc = 0.0
        for dx, dy in ((0, 0), (-step, 0), (step, 0), (0, -step), (0, step)):
            p = self._crop_local(frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h))
            if p is None:
                continue
            hits = idx.search(compute_hs_oval_art_descriptor(p), top_k=1)
            if hits and hits[0][1] > best_sc:
                best_cid, best_sc = hits[0][0], float(hits[0][1])
        if best_sc < threshold:
            return None, 0.0
        res_h = self.store.cons_heroes_by_cid.get(best_cid)
        conf_h = min(0.99, best_sc)
        if res_h is not None and conf_h >= 0.58:
            self._slot_cache.put(h_ckey, h_c, (res_h, conf_h), conf_h, rect)
        return res_h, conf_h

    def _scan_bg_leaderboard(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        anchor: HearthstoneHudAnchor,
        step: int,
        threshold: float = 0.46,
    ) -> tuple[list[AnchoredSlot], Optional[HeroInfo], float, Optional[HeroInfo], float, Optional[tuple[int, Rect]], Optional[tuple[int, Rect]]]:
        """Scan all 8 left-column Battlegrounds player hero portraits with Physical Frame Anchoring + 2-Stage Sharpened Matching.

        Pipeline:
        - Stage 0: Physically locks the 8-tile column onto its 8 red/blue square frames via `refine_bg_leaderboard_offset`
          (immune to top/bottom livestream player bars & crop offsets, locked with anti-jitter hysteresis!)
        - Stage 1: Super-resolves & sharpens each small blurry portrait (`enhance_hs_small_patch`) and runs vectorized
          14-window multi-zoom search to recall the Top-18 candidate hero/skin artworks in ~15ms
        - Stage 2: Runs exact 5-scale sharpened `cv2.matchTemplate` against those Top-18 64x52 artwork thumbnails
          (100% immune to ultra-tight Blizzard face zooms like Lich King / Brann / Cyber-Finley / Holli'dae!)
        - Pass 2 & 3: Confidence-first global assignment across all 8 tiles + Per-match 8-hero roster memory!
        """
        idx = self.store.bg_lb_hero_index
        if idx.size == 0 or idx.matrix is None:
            return [], None, 0.0, None, 0.0, None, None

        blue_meta: Optional[tuple[int, Rect]] = None
        pop_meta: Optional[tuple[int, Rect]] = None
        lb_step = max(1, step // 2)

        # Stage 0: Physical 8-tile frame anchor lock (anti-jitter: keep locked offset if within +-4px!)
        raw_dx, raw_dy = refine_bg_leaderboard_offset(frame_bgr, viewport, anchor)
        if self._lb_offset_lock is None:
            self._lb_offset_lock = (raw_dx, raw_dy)
        else:
            prev_dx, prev_dy = self._lb_offset_lock
            if abs(raw_dx - prev_dx) > 4 or abs(raw_dy - prev_dy) > 4:
                self._lb_offset_lock = (raw_dx, raw_dy)
                self._lb_tile_cache.clear()
        lb_dx, lb_dy = self._lb_offset_lock

        lb_rects = get_hearthstone_bg_leaderboard_rects(anchor, dx=lb_dx, dy=lb_dy)
        border_info = [inspect_bg_leaderboard_tile_border(frame_bgr, viewport, nr, pr) for _, nr, pr in lb_rects]
        # At most ONE tile on the BG leaderboard is popped out as the glowing red opponent!
        best_pop_idx = -1
        best_pop_red = 0.22
        for bi, (p_red, is_b) in enumerate(border_info):
            if (not is_b) and p_red > best_pop_red:
                best_pop_red = p_red
                best_pop_idx = bi

        thumbs = self.store.bg_lb_thumbs
        art_to_hero = self.store.bg_art_to_hero_cid
        use_stage2 = len(thumbs) >= 100

        # Pass 1: Collect Stage-1 + Stage-2 verified ranked hero candidates per tile
        tile_evals: list[dict] = []
        for idx_row, (rank_i, norm_r, pop_r) in enumerate(lb_rects):
            _p_red, is_blue = border_info[idx_row]
            is_pop_border = idx_row == best_pop_idx
            cand_r = pop_r if is_pop_border else norm_r
            if is_blue:
                blue_meta = (rank_i, norm_r)
            elif is_pop_border:
                pop_meta = (rank_i, pop_r)

            full_p = self._crop_local(frame_bgr, viewport, cand_r)
            is_dead_tile = False
            if full_p is not None and full_p.shape[0] >= 16 and full_p.shape[1] >= 16:
                fh_p, fw_p = full_p.shape[:2]
                up_hsv = cv2.cvtColor(full_p[: int(fh_p * 0.60), :], cv2.COLOR_BGR2HSV)
                bot_hsv = cv2.cvtColor(full_p[int(fh_p * 0.68) :, int(fw_p * 0.24) : int(fw_p * 0.76)], cv2.COLOR_BGR2HSV)
                white_skull_frac = float(((bot_hsv[:, :, 1] <= 65) & (bot_hsv[:, :, 2] >= 120)).mean())
                is_dead_tile = float(up_hsv[:, :, 2].mean()) < 96.0 and white_skull_frac >= 0.16

            art_h = max(12, int(round(cand_r.h * (0.60 if is_dead_tile else 0.66))))
            center_raw = self._crop_local(frame_bgr, viewport, Rect(cand_r.x, cand_r.y, cand_r.w, art_h))
            center_desc: Optional[np.ndarray] = None
            ranked_entries: list[tuple[float, float, float, str]] = []  # (comb, s2, margin_or_s1, hero_cid)

            if center_raw is not None and float(center_raw.std()) >= 14.0:
                center_desc = compute_hs_lb_portrait_descriptor(center_raw)
                cached = self._lb_tile_cache.get(rank_i)
                if cached is not None and float(np.dot(center_desc, cached[0])) >= 0.94:
                    ranked_entries = cached[1]
                else:
                    enh_center = enhance_hs_small_patch(center_raw, target_min_w=88)
                    q_vecs: list[np.ndarray] = [
                        center_desc,
                        compute_hs_lb_portrait_descriptor(enh_center),
                    ]
                    for dx_s in (-lb_step, lb_step):
                        ps = self._crop_local(frame_bgr, viewport, Rect(cand_r.x + dx_s, cand_r.y, cand_r.w, art_h))
                        if ps is not None and float(ps.std()) >= 14.0:
                            q_vecs.append(compute_hs_lb_portrait_descriptor(ps))
                    if is_dead_tile:
                        pg = cv2.cvtColor(enh_center, cv2.COLOR_BGR2GRAY)
                        q_vecs.append(compute_hs_lb_portrait_descriptor(cv2.cvtColor(pg, cv2.COLOR_GRAY2BGR)))

                    sc_mat = np.stack(q_vecs, axis=0) @ idx.matrix.T
                    best_per_row = sc_mat.max(axis=0)
                    top_k = min(140, len(best_per_row))
                    top_rows = np.argpartition(best_per_row, -top_k)[-top_k:]

                    # Deduplicate Stage-1 scores per unique artwork ID (base hero or specific skin)
                    art_best: dict[str, float] = {}
                    for ri in top_rows:
                        ac = idx.keys[int(ri)]
                        sv = float(best_per_row[int(ri)])
                        if sv > art_best.get(ac, -1.0):
                            art_best[ac] = sv

                    if use_stage2:
                        top_arts = sorted(art_best.items(), key=lambda kv: -kv[1])[:36]
                        ch_q, cw_q = center_raw.shape[:2]
                        aspect = float(ch_q) / max(1.0, float(cw_q))
                        tmpl_src = (
                            cv2.cvtColor(cv2.cvtColor(enh_center, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                            if is_dead_tile
                            else enh_center
                        )
                        tmpls = [
                            cv2.resize(tmpl_src, (tw, max(10, int(round(tw * aspect)))), interpolation=cv2.INTER_AREA)
                            for tw in (22, 29, 38, 48, 56)
                        ]
                        hero_best: dict[str, tuple[float, float, float]] = {}  # hero_cid -> (comb, s2, s1)
                        evaluated_arts: set[str] = set()
                        for ac, s1 in top_arts:
                            evaluated_arts.add(ac)
                            h_cid = art_to_hero.get(ac, ac)
                            if h_cid not in self.store.bg_heroes_by_cid:
                                continue
                            th_img = thumbs.get(ac)
                            if th_img is None:
                                s2 = s1
                            else:
                                th_eval = (
                                    cv2.cvtColor(cv2.cvtColor(th_img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                                    if is_dead_tile
                                    else th_img
                                )
                                s2 = -1.0
                                for tmpl in tmpls:
                                    if tmpl.shape[0] <= th_eval.shape[0] and tmpl.shape[1] <= th_eval.shape[1]:
                                        tv = float(cv2.matchTemplate(th_eval, tmpl, cv2.TM_CCOEFF_NORMED).max())
                                        if tv > s2:
                                            s2 = tv
                                if s2 < 0.0:
                                    s2 = s1
                            comb = 0.65 * s2 + 0.35 * s1
                            prev_hb = hero_best.get(h_cid)
                            if prev_hb is None or comb > prev_hb[0]:
                                hero_best[h_cid] = (comb, s2, s1)

                        # Lightweight rescue ONLY when top-36 completely missed (<0.44): fast 2-scale scan on
                        # next top-80 Stage-1 candidates (~15ms, cached afterwards in _lb_tile_cache!)
                        cur_top_comb = max((v[0] for v in hero_best.values()), default=0.0)
                        if cur_top_comb < 0.44:
                            extra_arts = sorted(art_best.items(), key=lambda kv: -kv[1])[36:116]
                            rescue_tmpls = [
                                cv2.resize(tmpl_src, (tw, max(10, int(round(tw * aspect)))), interpolation=cv2.INTER_AREA)
                                for tw in (28, 42)
                            ]
                            for ac, s1 in extra_arts:
                                if ac in evaluated_arts:
                                    continue
                                h_cid = art_to_hero.get(ac, ac)
                                if h_cid not in self.store.bg_heroes_by_cid:
                                    continue
                                th_img = thumbs.get(ac)
                                if th_img is None:
                                    continue
                                th_eval = (
                                    cv2.cvtColor(cv2.cvtColor(th_img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                                    if is_dead_tile
                                    else th_img
                                )
                                s2 = -1.0
                                for tmpl in rescue_tmpls:
                                    if tmpl.shape[0] <= th_eval.shape[0] and tmpl.shape[1] <= th_eval.shape[1]:
                                        tv = float(cv2.matchTemplate(th_eval, tmpl, cv2.TM_CCOEFF_NORMED).max())
                                        if tv > s2:
                                            s2 = tv
                                if s2 >= 0.48:
                                    comb = 0.72 * s2 + 0.28 * s1
                                    prev_hb = hero_best.get(h_cid)
                                    if prev_hb is None or comb > prev_hb[0]:
                                        hero_best[h_cid] = (comb, s2, s1)
                        ranked_raw = sorted(
                            ((v[0], v[1], v[2], hk) for hk, v in hero_best.items()),
                            reverse=True,
                        )
                        # Store margin over next distinct hero in the 3rd tuple slot
                        for ri_e, (comb_v, s2_v, _s1_v, hk) in enumerate(ranked_raw):
                            next_comb = ranked_raw[ri_e + 1][0] if ri_e + 1 < len(ranked_raw) else 0.0
                            ranked_entries.append((comb_v, s2_v, max(0.0, comb_v - next_comb), hk))
                    else:
                        hero_best_s1: dict[str, float] = {}
                        for ac, s1 in art_best.items():
                            h_cid = art_to_hero.get(ac, ac)
                            if h_cid in self.store.bg_heroes_by_cid and s1 > hero_best_s1.get(h_cid, -1.0):
                                hero_best_s1[h_cid] = s1
                        ranked_raw = sorted(((sv, hk) for hk, sv in hero_best_s1.items()), reverse=True)
                        for ri_e, (sv, hk) in enumerate(ranked_raw):
                            nxt = ranked_raw[ri_e + 1][0] if ri_e + 1 < len(ranked_raw) else 0.0
                            ranked_entries.append((sv, sv, max(0.0, sv - nxt), hk))

                    if ranked_entries:
                        self._lb_tile_cache[rank_i] = (center_desc, ranked_entries)

            tile_evals.append(
                {
                    "rank": rank_i,
                    "rect": cand_r,
                    "is_blue": is_blue,
                    "is_pop": is_pop_border,
                    "is_dead": is_dead_tile,
                    "desc": center_desc,
                    "ranked": ranked_entries,
                }
            )

        # Pass 2: Confidence-first global best assignment across all 8 tiles!
        order = sorted(
            range(len(tile_evals)),
            key=lambda i_t: tile_evals[i_t]["ranked"][0][0] if tile_evals[i_t]["ranked"] else -1.0,
            reverse=True,
        )
        assigned: dict[int, tuple[str, float]] = {}
        used_cids: set[str] = set()
        for i_t in order:
            te = tile_evals[i_t]
            is_dead = bool(te["is_dead"])
            for comb_v, s2_v, margin_v, cid_h in te["ranked"]:
                if cid_h in used_cids:
                    continue
                if cid_h not in self.store.bg_heroes_by_cid:
                    continue
                if use_stage2:
                    if is_dead:
                        # Grayscale matchTemplate has higher random baseline -> require crisp separation margin!
                        passed = (comb_v >= 0.55 and margin_v >= 0.06) or (s2_v >= 0.58 and comb_v >= 0.48 and margin_v >= 0.08)
                    else:
                        passed = (
                            comb_v >= 0.48
                            or (s2_v >= 0.48 and comb_v >= 0.42 and margin_v >= 0.055)
                        )
                    disp_conf = max(comb_v, s2_v)
                else:
                    passed = comb_v >= ((threshold - 0.04) if is_dead else threshold)
                    disp_conf = comb_v
                if passed:
                    assigned[i_t] = (cid_h, disp_conf)
                    used_cids.add(cid_h)
                    if disp_conf >= 0.54 and te["desc"] is not None and not is_dead:
                        if len(self._bg_lb_roster_memory) < 8 or cid_h in self._bg_lb_roster_memory:
                            self._bg_lb_roster_memory[cid_h] = (self.store.bg_heroes_by_cid[cid_h], te["desc"])
                break

        # Pass 3: Per-match 8-hero roster memory rescue for any tile temporarily occluded by flying coins or death skull!
        if self._bg_lb_roster_memory:
            for i_t, te in enumerate(tile_evals):
                if i_t in assigned or te["desc"] is None:
                    continue
                best_mem_sc = 0.0
                best_mem_cid = ""
                for m_cid, (_, m_desc) in self._bg_lb_roster_memory.items():
                    if m_cid in used_cids:
                        continue
                    sim = float(np.dot(te["desc"], m_desc))
                    if sim > best_mem_sc:
                        best_mem_sc = sim
                        best_mem_cid = m_cid
                if best_mem_cid and best_mem_sc >= 0.54:
                    assigned[i_t] = (best_mem_cid, best_mem_sc)
                    used_cids.add(best_mem_cid)

        slots: list[AnchoredSlot] = []
        own_hero: Optional[HeroInfo] = None
        own_conf = 0.0
        opp_hero: Optional[HeroInfo] = None
        opp_conf = 0.0
        for i_t, te in enumerate(tile_evals):
            if i_t not in assigned:
                continue
            cid_h, sc_h = assigned[i_t]
            h_obj = self.store.bg_heroes_by_cid[cid_h]
            conf = min(0.99, sc_h)
            rank_i = te["rank"]
            if te["is_blue"]:
                lbl = f"排行{rank_i}(己方)"
                own_hero, own_conf = h_obj, conf
            elif te["is_pop"]:
                lbl = f"排行{rank_i}(对手)"
                opp_hero, opp_conf = h_obj, conf
            else:
                lbl = f"排行{rank_i}"
            slots.append(
                AnchoredSlot(
                    kind="hero",
                    rect=te["rect"],
                    label=lbl,
                    confidence=conf,
                    hero=h_obj,
                )
            )
        return slots, own_hero, own_conf, opp_hero, opp_conf, blue_meta, pop_meta

    def anchor_viewport(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        candidate_hero_ids: Optional[list[int]] = None,
        locked_hero_id: Optional[int] = None,
        scan_topbar: bool = True,
        fast_probe: bool = False,
    ) -> AnchorSnapshot:
        now = time.monotonic()
        if not self.store.bg_cards_by_cid:
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="no_data")

        detected = detect_hearthstone_hud_anchor(frame_bgr, viewport)
        anchor = detected
        if anchor is None:
            self.reset_anchor_lock()
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        if self._last_anchor is not None and self._same_viewport(self._last_vp, viewport):
            pa = self._last_anchor
            if (
                abs(anchor.game_x0 - pa.game_x0) <= 2
                and abs(anchor.game_y0 - pa.game_y0) <= 2
                and abs(anchor.game_w - pa.game_w) <= 3
                and anchor.is_bg == pa.is_bg
            ):
                # Keep locked canvas coords while preserving live recruit/combat phase flag!
                anchor = HearthstoneHudAnchor(
                    game_x0=pa.game_x0,
                    game_y0=pa.game_y0,
                    game_w=pa.game_w,
                    game_h=pa.game_h,
                    is_bg=pa.is_bg,
                    is_bg_recruit=anchor.is_bg_recruit,
                )
            elif anchor.is_bg == pa.is_bg:
                # Canvas geometry shifted > 2px -> flush stale leaderboard offset/tile caches!
                self._lb_offset_lock = None
                self._lb_tile_cache.clear()
                self._slot_cache.clear()
        else:
            # Viewport or mode changed -> flush stale per-match Hero Power & leaderboard latches
            self._latched_bot_hp = None
            self._latched_bot_hp2 = None
            self._latched_is_dual_hp = False
            self._latched_top_hp = None
            self._latched_cons_bot_hero = None
            self._latched_cons_top_hero = None
            self._bg_lb_roster_memory.clear()
            self._lb_offset_lock = None
            self._lb_tile_cache.clear()
            self._slot_cache.clear()

        if self._latched_bot_hp_mode is not None and self._latched_bot_hp_mode != anchor.is_bg:
            self._latched_bot_hp = None
            self._latched_bot_hp2 = None
            self._latched_is_dual_hp = False
            self._latched_top_hp = None
            self._latched_cons_bot_hero = None
            self._latched_cons_top_hero = None
            self._bg_lb_roster_memory.clear()
            self._lb_offset_lock = None
            self._lb_tile_cache.clear()
            self._slot_cache.clear()

        step = max(2, int(round(anchor.game_w / 340.0)))
        hrects = get_hearthstone_hero_rects(anchor)

        # 1. Scan Top & Bottom Board Minion/Spell Rows (1..7 centered symmetric slots!) + Bottom Hand Cards (1..10!)
        if fast_probe:
            item_slots = []
        else:
            top_items = self._scan_board_row(frame_bgr, viewport, anchor, "top", threshold=0.52)
            bot_items = self._scan_board_row(frame_bgr, viewport, anchor, "bot", threshold=0.52)
            hand_items = self._scan_hand_cards(frame_bgr, viewport, anchor)
            item_slots = top_items + bot_items + hand_items

        # 2. Scan Heroes (BG: left 8-player leaderboard + top/bottom main portraits; Constructed: top/bottom portraits)
        ab_slots: list[AnchoredSlot] = []
        hero_slots: list[AnchoredSlot] = []
        active_hero: Optional[HeroInfo] = None
        hero_conf = 0.0
        top_hero_obj: Optional[HeroInfo] = None
        top_hero_conf = 0.0

        if anchor.is_bg:
            lb_slots, lb_own, lb_own_c, lb_opp, lb_opp_c, blue_meta, pop_meta = self._scan_bg_leaderboard(
                frame_bgr, viewport, anchor, step, threshold=0.46
            )
            hero_slots.extend(lb_slots)

            bh, bsc = self._match_bg_hero(frame_bgr, viewport, hrects["bot_hero"], step, threshold=0.54)
            if bh is None and lb_own is not None:
                bh, bsc = lb_own, lb_own_c
            if bh is not None:
                # If own hero changed (new BG match!), reset Hero Power latches & 8-hero roster memory!
                if self._latched_bot_hp_hero_cid and self._latched_bot_hp_hero_cid != bh.short_name:
                    self._latched_bot_hp = None
                    self._latched_bot_hp2 = None
                    self._latched_is_dual_hp = False
                    self._bg_lb_roster_memory.clear()
                    self._lb_tile_cache.clear()
                active_hero = bh
                hero_conf = bsc
                self._last_bg_hero = bh
                self._last_bg_hero_vp = viewport
            elif self._last_bg_hero is not None and self._same_viewport(self._last_bg_hero_vp, viewport):
                active_hero = self._last_bg_hero
                hero_conf = 0.72
            if active_hero is not None:
                hero_slots.append(
                    AnchoredSlot(
                        kind="hero",
                        rect=hrects["bot_hero"],
                        label="己方英雄",
                        confidence=hero_conf,
                        hero=active_hero,
                    )
                )
                # Cross-link blue-border own-hero tile on left leaderboard if occluded by combat crossed-swords!
                if blue_meta is not None and not any(s.label.startswith(f"排行{blue_meta[0]}") for s in hero_slots):
                    hero_slots.append(
                        AnchoredSlot(
                            kind="hero",
                            rect=blue_meta[1],
                            label=f"排行{blue_meta[0]}(己方)",
                            confidence=hero_conf,
                            hero=active_hero,
                        )
                    )

            # Opponent top portrait (only during Combat, NOT when Bartender Bob is at the top during Recruit!)
            if not anchor.is_bg_recruit:
                th, tsc = self._match_bg_hero(frame_bgr, viewport, hrects["top_hero"], step, threshold=0.54)
                if th is None and lb_opp is not None:
                    th, tsc = lb_opp, lb_opp_c
                if th is not None:
                    if self._latched_top_hp_hero_cid and self._latched_top_hp_hero_cid != th.short_name:
                        self._latched_top_hp = None
                    top_hero_obj, top_hero_conf = th, tsc
                    hero_slots.append(
                        AnchoredSlot(
                            kind="hero",
                            rect=hrects["top_hero"],
                            label="对手英雄",
                            confidence=tsc,
                            hero=th,
                        )
                    )
                    if pop_meta is not None and not any(s.label.startswith(f"排行{pop_meta[0]}") for s in hero_slots):
                        hero_slots.append(
                            AnchoredSlot(
                                kind="hero",
                                rect=pop_meta[1],
                                label=f"排行{pop_meta[0]}(对手)",
                                confidence=tsc,
                                hero=th,
                            )
                        )
        else:
            # Constructed / Arena Hero Portraits (with ALL 840 skins -> enables frame-1 flipped HP deduction!)
            bh, bsc = self._match_cons_hero(frame_bgr, viewport, hrects["bot_hero"], step, threshold=0.54)
            if bh is not None:
                if self._latched_bot_hp_hero_cid and self._latched_bot_hp_hero_cid != bh.short_name:
                    self._latched_bot_hp = None
                active_hero, hero_conf = bh, bsc
                self._latched_cons_bot_hero = bh
            elif self._latched_cons_bot_hero is not None:
                active_hero, hero_conf = self._latched_cons_bot_hero, 0.70
            if active_hero is not None:
                hero_slots.append(
                    AnchoredSlot(
                        kind="hero",
                        rect=hrects["bot_hero"],
                        label="己方英雄",
                        confidence=hero_conf,
                        hero=active_hero,
                    )
                )

            th, tsc = self._match_cons_hero(frame_bgr, viewport, hrects["top_hero"], step, threshold=0.54)
            if th is not None:
                if self._latched_top_hp_hero_cid and self._latched_top_hp_hero_cid != th.short_name:
                    self._latched_top_hp = None
                top_hero_obj, top_hero_conf = th, tsc
                self._latched_cons_top_hero = th
            elif self._latched_cons_top_hero is not None:
                top_hero_obj, top_hero_conf = self._latched_cons_top_hero, 0.70
            if top_hero_obj is not None:
                hero_slots.append(
                    AnchoredSlot(
                        kind="hero",
                        rect=hrects["top_hero"],
                        label="对手英雄",
                        confidence=top_hero_conf,
                        hero=top_hero_obj,
                    )
                )

        # 3. Scan Hero Powers with Dual Hero Power Auto-Detection + 2-Layer Flip-Back Immunity:
        #    - Auto-detects Battlegrounds Dual Hero Power (lower-left `bot_hp_dual1` + upper-right `bot_hp_dual2`)
        #    - Layer 1: Live face-up visual match -> updates per-match latch!
        #    - Layer 2: When flipped face-down (used / BG combat), keep latched HP OR deduce directly from Hero!
        is_dual_hp = False
        if anchor.is_bg:
            is_dual_hp = detect_bg_dual_bot_hero_power(frame_bgr, viewport, hrects)
            if not is_dual_hp and self._latched_is_dual_hp:
                # Keep latched Dual-HP mode unless single HP matches strongly on its own!
                single_probe = self._match_hero_power(
                    frame_bgr, viewport, hrects["bot_hp"], True, "己方技能", step, threshold=0.62
                )
                if single_probe is None:
                    is_dual_hp = True

        if anchor.is_bg and is_dual_hp:
            self._latched_is_dual_hp = True
            # Dual Hero Power #1 (lower-left primary circle)
            hp1 = self._match_hero_power(frame_bgr, viewport, hrects["bot_hp_dual1"], True, "己方技能", step, threshold=0.56)
            if hp1 is not None and hp1.ability is not None:
                self._latched_bot_hp = hp1.ability
                self._latched_bot_hp_mode = True
                self._latched_bot_hp_hero_cid = active_hero.short_name if active_hero else ""
                ab_slots.append(hp1)
            else:
                fb1 = self._latched_bot_hp
                if fb1 is None and active_hero is not None and active_hero.abilities:
                    fb1 = active_hero.abilities[0]
                if fb1 is not None:
                    ab_slots.append(
                        AnchoredSlot(
                            kind="ability",
                            rect=hrects["bot_hp_dual1"],
                            label="己方技能(已用)",
                            confidence=max(0.72, hero_conf),
                            ability=fb1,
                            hero=active_hero,
                        )
                    )
            # Dual Hero Power #2 (upper-right secondary circle, independent flip-back latch!)
            hp2 = self._match_hero_power(frame_bgr, viewport, hrects["bot_hp_dual2"], True, "己方副技能", step, threshold=0.56)
            if hp2 is not None and hp2.ability is not None:
                self._latched_bot_hp2 = hp2.ability
                self._latched_bot_hp_mode = True
                ab_slots.append(hp2)
            elif self._latched_bot_hp2 is not None:
                ab_slots.append(
                    AnchoredSlot(
                        kind="ability",
                        rect=hrects["bot_hp_dual2"],
                        label="己方副技能(已用)",
                        confidence=0.76,
                        ability=self._latched_bot_hp2,
                        hero=active_hero,
                    )
                )
        else:
            bot_hp = self._match_hero_power(frame_bgr, viewport, hrects["bot_hp"], anchor.is_bg, "己方技能", step, threshold=0.58)
            # Secondary safety trigger: if single BG box missed, probe dual1/dual2 for a live face-up Hero Power!
            if anchor.is_bg and bot_hp is None:
                hp1_probe = self._match_hero_power(frame_bgr, viewport, hrects["bot_hp_dual1"], True, "己方技能", step, threshold=0.62)
                hp2_probe = self._match_hero_power(frame_bgr, viewport, hrects["bot_hp_dual2"], True, "己方副技能", step, threshold=0.62)
                if hp1_probe is not None or hp2_probe is not None:
                    self._latched_is_dual_hp = True
                    if hp1_probe is not None and hp1_probe.ability is not None:
                        self._latched_bot_hp = hp1_probe.ability
                        self._latched_bot_hp_mode = True
                        self._latched_bot_hp_hero_cid = active_hero.short_name if active_hero else ""
                        ab_slots.append(hp1_probe)
                    elif self._latched_bot_hp is not None or (active_hero is not None and active_hero.abilities):
                        fb1 = self._latched_bot_hp or active_hero.abilities[0]
                        ab_slots.append(
                            AnchoredSlot(
                                kind="ability",
                                rect=hrects["bot_hp_dual1"],
                                label="己方技能(已用)",
                                confidence=max(0.72, hero_conf),
                                ability=fb1,
                                hero=active_hero,
                            )
                        )
                    if hp2_probe is not None and hp2_probe.ability is not None:
                        self._latched_bot_hp2 = hp2_probe.ability
                        self._latched_bot_hp_mode = True
                        ab_slots.append(hp2_probe)
                    elif self._latched_bot_hp2 is not None:
                        ab_slots.append(
                            AnchoredSlot(
                                kind="ability",
                                rect=hrects["bot_hp_dual2"],
                                label="己方副技能(已用)",
                                confidence=0.76,
                                ability=self._latched_bot_hp2,
                                hero=active_hero,
                            )
                        )
                    bot_hp = hp1_probe  # mark handled below
                    handled_dual_probe = True
                else:
                    handled_dual_probe = False
            else:
                handled_dual_probe = False

            if not handled_dual_probe:
                if bot_hp is not None and bot_hp.ability is not None:
                    self._latched_is_dual_hp = False
                    self._latched_bot_hp = bot_hp.ability
                    self._latched_bot_hp_mode = anchor.is_bg
                    self._latched_bot_hp_hero_cid = active_hero.short_name if active_hero else ""
                    ab_slots.append(bot_hp)
                else:
                    # Flipped face-down after use / during BG Combat -> use latch first, else deduce from Hero Portrait!
                    fallback_bot_ab = self._latched_bot_hp
                    if fallback_bot_ab is None and active_hero is not None and active_hero.abilities:
                        fallback_bot_ab = active_hero.abilities[0]
                    if fallback_bot_ab is not None:
                        ab_slots.append(
                            AnchoredSlot(
                                kind="ability",
                                rect=hrects["bot_hp"],
                                label="己方技能(已用)",
                                confidence=max(0.72, hero_conf),
                                ability=fallback_bot_ab,
                                hero=active_hero,
                            )
                        )

        # Top Hero Power (skip during BG Recruit because that slot is the Tavern Reroll button!)
        if not anchor.is_bg_recruit:
            top_hp = self._match_hero_power(frame_bgr, viewport, hrects["top_hp"], anchor.is_bg, "敌方技能", step, threshold=0.58)
            if top_hp is not None and top_hp.ability is not None:
                self._latched_top_hp = top_hp.ability
                self._latched_top_hp_mode = anchor.is_bg
                self._latched_top_hp_hero_cid = top_hero_obj.short_name if top_hero_obj else ""
                ab_slots.append(top_hp)
            else:
                fallback_top_ab: Optional[AbilityInfo] = None
                if (
                    self._latched_top_hp is not None
                    and (not anchor.is_bg or (top_hero_obj is not None and self._latched_top_hp_hero_cid == top_hero_obj.short_name))
                ):
                    fallback_top_ab = self._latched_top_hp
                elif top_hero_obj is not None and top_hero_obj.abilities:
                    fallback_top_ab = top_hero_obj.abilities[0]
                if fallback_top_ab is not None:
                    ab_slots.append(
                        AnchoredSlot(
                            kind="ability",
                            rect=hrects["top_hp"],
                            label="敌方技能(已用)",
                            confidence=max(0.72, top_hero_conf),
                            ability=fallback_top_ab,
                            hero=top_hero_obj,
                        )
                    )

        # Strict Game-Presence Gate: require real card/hero/HP matches so non-HS frames NEVER trigger!
        if not item_slots and not ab_slots and not hero_slots:
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        self._last_anchor = anchor
        self._last_vp = viewport
        mode_tag = "酒馆战棋" if anchor.is_bg else "传统对战"
        top_conf = max(
            [hero_conf] + [s.confidence for s in item_slots] + [s.confidence for s in ab_slots] + [s.confidence for s in hero_slots],
            default=0.0,
        )
        return AnchorSnapshot(
            viewport=viewport,
            active_hero=active_hero,
            active_hero_confidence=round(min(0.99, top_conf), 3),
            ability_slots=ab_slots,
            item_slots=item_slots,
            topbar_slots=hero_slots,
            source=f"炉石·{mode_tag}|随从:{len(item_slots)} 技能:{len(ab_slots)}",
            timestamp=now,
        )

    def match_roi_fallback(
        self,
        roi_bgr: np.ndarray,
        roi_rect: Rect,
        cursor_x: int,
        cursor_y: int,
        candidate_hero_ids: Optional[list[int]] = None,
        active_hero_id: Optional[int] = None,
        threshold: float = 0.62,
    ) -> Optional[HoverResult]:
        return None
