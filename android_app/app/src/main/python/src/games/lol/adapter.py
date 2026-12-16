"""League of Legends (英雄联盟) Hybrid GameAdapter.

- Scale-adaptive HP-bar auto-anchoring (handles ANY streamer's custom LoL HUD Scale 0~100%!)
- Circular Champion Portrait + 1-to-1 Ordered [Passive, Q, W, E, R] Skill Bar matching
- Summoner Spells (D, F) + Live single-slot Item & Trinket recognition (with cooldown-immune Sobel+Hue!)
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
    AugmentInfo,
    HeroInfo,
    HoverResult,
    ItemInfo,
    Rect,
)
from src.core.vision import (
    MaskedCooldownBank,
    SlotDeltaCache,
    compute_ability_zncc_descriptor,
    load_image_unicode,
    upscale_sharpen_icon,
)
from src.games.base import GameAdapter
from src.games.lol.data_sync import LoLDataStore, compute_lol_augment_descriptor
from src.games.lol.hud_layout import (
    LoLBottomHudAnchor,
    LoLProSpectatorAnchor,
    _detect_lol_teammates_via_minimap_border,
    detect_lol_augment_panel_corner,
    detect_lol_bottom_hud_anchor,
    detect_lol_pro_spectator_anchor,
    detect_lol_teammate_rects,
    get_lol_ability_slot_rects,
    get_lol_augment_slot_rects,
    get_lol_inventory_slot_rects,
    get_lol_passive_rect,
    get_lol_portrait_rect,
    get_lol_pro_focused_rects,
    get_lol_pro_scoreboard_champion_rects,
    get_lol_pro_scoreboard_item_rects,
    get_lol_status_bar_rects,
    get_lol_summoner_slot_rects,
    is_lol_buff_slot_present,
    is_lol_debuff_slot_present,
)
from src.games.lol.status_catalog import (
    compute_lol_status_color_desc,
    compute_lol_status_gray_desc,
)


def _neutralize_circle_corners(patch_bgr: np.ndarray, radius_frac: float = 0.88) -> np.ndarray:
    """Replace bright map/VFX pixels in the 4 outer corners outside LoL's circular portrait frame with
    the inner portrait's mean color (zeroes out bright-background interference during ZNCC!).
    """
    if patch_bgr is None or patch_bgr.size < 64:
        return patch_bgr
    h, w = patch_bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    in_circ = (((xx - cx) / max(1.0, w * 0.5)) ** 2 + ((yy - cy) / max(1.0, h * 0.5)) ** 2) <= (radius_frac ** 2)
    if not in_circ.any():
        return patch_bgr
    out = patch_bgr.copy()
    mean_bgr = out[in_circ].mean(axis=0).astype(np.uint8)
    out[~in_circ] = mean_bgr
    return out


def _is_empty_lol_item_slot(patch_bgr: np.ndarray) -> bool:
    """Strictly reject pitch-black empty LoL item slots even with border/'B'/danmaku edge bleed."""
    if patch_bgr is None or patch_bgr.size == 0:
        return True
    h, w = patch_bgr.shape[:2]
    if h < 10 or w < 10:
        return True
    # Core interior [0.22..0.78] stays immune to 2-4px HUD border or adjacent 'B' Recall bleed
    core = patch_bgr[int(h * 0.22) : int(h * 0.78), int(w * 0.22) : int(w * 0.78)]
    if core.size == 0:
        return True
    if float(core.std()) < 14.5:
        return True
    v = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)[:, :, 2]
    if float(v.mean()) < 22.0:
        return True
    if float(np.percentile(v, 75)) < 32.0:
        return True
    if float((v > 34).mean()) < 0.24:
        return True
    return False


def _is_cd_lol_patch(patch_bgr: np.ndarray) -> bool:
    if patch_bgr is None or patch_bgr.size == 0:
        return False
    h, w = patch_bgr.shape[:2]
    if h < 12 or w < 12:
        return False
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    body = hsv[int(h * 0.14) : int(h * 0.72), int(w * 0.14) : int(w * 0.72)]
    if body.size == 0:
        return False
    mean_sat = float(body[:, :, 1].mean())
    mean_val = float(body[:, :, 2].mean())
    if mean_sat < 55.0 and mean_val < 125.0:
        return True
    # Detect LoL cyan-blue radial clock-sweep sector + white countdown digits (e.g. '95', '133')
    center = hsv[int(h * 0.16) : int(h * 0.84), int(w * 0.14) : int(w * 0.86)]
    if center.size > 0:
        wf = float(((center[:, :, 2] > 148) & (center[:, :, 1] < 60)).mean())
        bf = float(((center[:, :, 0] >= 94) & (center[:, :, 0] <= 118) & (center[:, :, 1] >= 95) & (center[:, :, 2] >= 55)).mean())
        if bf >= 0.10 and (wf >= 0.025 or bf <= 0.78):
            return True
        if wf >= 0.035 and mean_val < 125.0 and mean_sat < 115.0:
            return True
    return False


def _split_lol_abilities(hero: HeroInfo) -> tuple[Optional[AbilityInfo], list[AbilityInfo]]:
    passive: Optional[AbilityInfo] = None
    qwer: list[AbilityInfo] = []
    for ab in hero.abilities:
        if ab.is_innate and passive is None:
            passive = ab
        else:
            qwer.append(ab)
    return passive, qwer[:4]


class LoLAdapter(GameAdapter):
    game_id = "lol"
    display_name = "英雄联盟"

    def __init__(self) -> None:
        self.store = LoLDataStore()
        self._last_hud_anchor: Optional[LoLBottomHudAnchor] = None
        self._last_vp: Optional[Rect] = None
        self._last_aug_panel_corner: Optional[tuple[int, int]] = None
        self._last_aug_vp: Optional[Rect] = None
        self._last_aug_slots: dict[str, AnchoredSlot] = {}
        self._last_aug_hero_id: Optional[int] = None
        self._last_aug_seen_ts: float = 0.0
        self._last_summoner_slots: dict[str, AnchoredSlot] = {}
        self._last_summoner_hero_id: Optional[int] = None
        self._last_summoner_vp: Optional[Rect] = None
        self._last_item_by_slot: dict[str, str] = {}
        self._last_item_hero_id: Optional[int] = None
        self._last_item_vp: Optional[Rect] = None
        self._summoner_cd_bank: Optional[MaskedCooldownBank] = None
        self._item_cd_bank: Optional[MaskedCooldownBank] = None
        self._tm_hids: list[int] = []
        self._tm_bgr: Optional[np.ndarray] = None
        self._tm_gray: Optional[np.ndarray] = None
        self._last_teammate_slots: dict[str, AnchoredSlot] = {}
        self._last_teammate_hero_id: Optional[int] = None
        self._last_teammate_vp: Optional[Rect] = None
        self._slot_cache = SlotDeltaCache(fp_size=16, inner_crop=0.10, max_hits=40)
        # Active champion ability descriptors cached once per hero for fast Buff Bar matching!
        self._status_hero_id: int = 0
        self._status_hero_descs: list[tuple[AbilityInfo, np.ndarray, np.ndarray]] = []
        # 3-tick anti-flicker temporal memory for LoL status icons (label -> (AnchoredSlot, miss_streak))
        self._last_status_slots: dict[str, tuple[AnchoredSlot, int]] = {}
        self._last_status_vp: Optional[Rect] = None
        self._last_status_hero_id: Optional[int] = None
        # Pro Esports spectator mode (LPL / LCK / Worlds) locked 10-champion memory
        self._last_pro_anchor: Optional[LoLProSpectatorAnchor] = None
        self._last_pro_vp: Optional[Rect] = None
        self._pro_locked_champs: dict[str, AnchoredSlot] = {}

    def _get_teammate_tensors(self) -> tuple[list[int], Optional[np.ndarray], Optional[np.ndarray]]:
        if self._tm_bgr is None and self.store.heroes:
            hids: list[int] = []
            bgrs: list[np.ndarray] = []
            grays: list[np.ndarray] = []
            for hid, hero in self.store.heroes.items():
                if not hero.icon_path:
                    continue
                ic = load_image_unicode(hero.icon_path)
                if ic is None:
                    continue
                tr = cv2.resize(ic, (32, 32), interpolation=cv2.INTER_AREA)
                hids.append(hid)
                bgrs.append(tr.astype(np.float32))
                grays.append(cv2.cvtColor(tr, cv2.COLOR_BGR2GRAY).astype(np.float32))
            self._tm_hids = hids
            if bgrs:
                self._tm_bgr = np.stack(bgrs, axis=0)
                self._tm_gray = np.stack(grays, axis=0)
        return self._tm_hids, self._tm_bgr, self._tm_gray

    def _get_summoner_cd_bank(self) -> MaskedCooldownBank:
        if self._summoner_cd_bank is None:
            bank = MaskedCooldownBank(32, 32)
            bank.build_from_paths([(sid, ab.icon_path) for sid, ab in self.store.summoners_by_id.items() if ab.icon_path])
            self._summoner_cd_bank = bank
        return self._summoner_cd_bank

    def _get_item_cd_bank(self) -> MaskedCooldownBank:
        if self._item_cd_bank is None:
            bank = MaskedCooldownBank(32, 32)
            bank.build_from_paths([(k, it.icon_path) for k, it in self.store.items_by_short.items() if it.icon_path])
            self._item_cd_bank = bank
        return self._item_cd_bank

    def _reset_augment_only(self) -> None:
        self._last_aug_panel_corner = None
        self._last_aug_vp = None
        self._last_aug_slots.clear()
        self._last_aug_hero_id = None
        self._last_aug_seen_ts = 0.0

    def _reset_augment_cache(self) -> None:
        self._reset_augment_only()
        self._last_summoner_slots.clear()
        self._last_summoner_hero_id = None
        self._last_summoner_vp = None
        self._last_item_by_slot.clear()
        self._last_item_hero_id = None
        self._last_item_vp = None
        self._last_teammate_slots.clear()
        self._last_teammate_hero_id = None
        self._last_teammate_vp = None
        self._last_status_slots.clear()
        self._last_status_vp = None
        self._last_status_hero_id = None
        self._slot_cache.clear()

    def reset_anchor_lock(self) -> None:
        self._last_hud_anchor = None
        self._last_vp = None
        self._reset_augment_cache()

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
        return sorted(self.store.heroes.values(), key=lambda h: (h.name, h.id))

    def list_items(self) -> list[ItemInfo]:
        return sorted(self.store.items_by_short.values(), key=lambda i: (-i.cost, i.name))

    def list_augments(self) -> list[AugmentInfo]:
        tier_ord = {"棱彩": 0, "黄金": 1, "白银": 2}
        return sorted(
            self.store.augments_by_id.values(),
            key=lambda a: (tier_ord.get(a.tier, 9), a.name),
        )

    def _scan_augments(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        hud_anchor: Optional[LoLBottomHudAnchor],
        active_hero_id: Optional[int] = None,
        threshold: float = 0.56,
    ) -> list[AnchoredSlot]:
        """Recognize ARAM: Mayhem / Arena Hex Augments via bronze panel-corner lock + 64x64 SR ZNCC + zero-flicker hysteresis."""
        if (
            hud_anchor is None
            or self.store.augment_index.size == 0
            or self.store.augment_index.matrix is None
        ):
            return []

        now = time.monotonic()
        # Reset ONLY augment cache whenever viewport or active champion changes (NEVER wipe items/summoners/statuses!)
        if (self._last_aug_vp is not None and not self._same_viewport(self._last_aug_vp, viewport)) or (
            active_hero_id is not None
            and self._last_aug_hero_id is not None
            and active_hero_id != self._last_aug_hero_id
        ):
            self._reset_augment_only()

        panel_corner = detect_lol_augment_panel_corner(frame_bgr, viewport, hud_anchor)
        if panel_corner is None:
            # Brief VFX explosion / tooltip covering panel border: hold locked augments up to 6s to prevent flicker!
            if self._last_aug_slots and (now - self._last_aug_seen_ts) <= 6.0:
                return list(self._last_aug_slots.values())
            self._reset_augment_only()
            return []

        # Anti-jitter pin on the panel's bronze top-left corner (±6px on same viewport)
        if self._last_aug_panel_corner is not None:
            px0, py0 = self._last_aug_panel_corner
            if abs(panel_corner[0] - px0) <= 6 and abs(panel_corner[1] - py0) <= 6:
                panel_corner = self._last_aug_panel_corner
        self._last_aug_panel_corner = panel_corner
        self._last_aug_vp = viewport
        self._last_aug_seen_ts = now
        if active_hero_id is not None:
            self._last_aug_hero_id = active_hero_id

        t_mat = self.store.augment_index.matrix
        t_keys = self.store.augment_index.keys

        # Precompute per-row ARAM priority & tier array for vectorized scoring across all 25 shifts
        n_rows = len(t_keys)
        aram_bonus = np.array([0.05 if k.startswith("ARAM_") else 0.0 for k in t_keys], dtype=np.float32)
        row_tiers = [
            self.store.augments_by_id[k].tier if k in self.store.augments_by_id else ""
            for k in t_keys
        ]

        fresh_by_label: dict[str, AnchoredSlot] = {}
        used_names: set[str] = set()
        step = max(1, int(round(hud_anchor.u * 1.5)))
        offsets = (-2 * step, -step, 0, step, 2 * step)

        for label, rect in get_lol_augment_slot_rects(viewport, hud_anchor=hud_anchor, panel_corner=panel_corner):
            # Fast-path: once a slot is locked with high confidence on this champion/viewport, skip re-running
            # 25 SR shifts on it every frame (empty slots still scan live so newly picked augments appear instantly!)
            prev_locked = self._last_aug_slots.get(label)
            if prev_locked is not None and prev_locked.confidence >= 0.70:
                fresh_by_label[label] = prev_locked
                if prev_locked.augment is not None:
                    used_names.add(prev_locked.augment.name)
                continue

            # Inspect slightly padded nominal box first so a small border shift never skips a real augment
            chk_pad = max(2, int(round(hud_anchor.u * 2.0)))
            chk = self._crop_local(
                frame_bgr,
                viewport,
                Rect(rect.x - chk_pad, rect.y - chk_pad, rect.w + 2 * chk_pad, rect.h + 2 * chk_pad),
            )
            if chk is None:
                continue
            ch, cw = chk.shape[:2]
            inner = chk[int(ch * 0.14) : int(ch * 0.86), int(cw * 0.14) : int(cw * 0.86)]
            if inner.size == 0:
                continue
            # Empty dark Hex slot is pitch black (mean ~3-14, std ~1-15); real glyph has bright strokes!
            gray_in = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
            if float(gray_in.mean()) < 19.0 or float(gray_in.std()) < 16.0:
                continue

            # Batch 5x5 micro-shifted 64x64 SR descriptors in a single matrix multiply for ±1px auto-snap!
            q_vecs: list[np.ndarray] = []
            q_shifts: list[tuple[int, int]] = []
            for dy in offsets:
                for dx in offsets:
                    sr = Rect(rect.x + dx, rect.y + dy, rect.w, rect.h)
                    patch = self._crop_local(frame_bgr, viewport, sr)
                    if patch is None:
                        continue
                    q_vecs.append(compute_lol_augment_descriptor(patch, size=28, border_trim=0.04))
                    q_shifts.append((dx, dy))
            if not q_vecs:
                continue

            q_mat = np.stack(q_vecs, axis=0)
            raw_scores = q_mat @ t_mat.T  # shape: (n_shifts, n_rows)

            # Classify rarity tint on the cleanest centered crop (at the raw visual peak shift!)
            peak_flat = int(np.argmax(raw_scores))
            peak_s_idx = peak_flat // n_rows
            pdx, pdy = q_shifts[peak_s_idx]
            peak_patch = self._crop_local(frame_bgr, viewport, Rect(rect.x + pdx, rect.y + pdy, rect.w, rect.h))
            tint_src = peak_patch if peak_patch is not None else inner
            th, tw = tint_src.shape[:2]
            tint_in = tint_src[int(th * 0.12) : int(th * 0.88), int(tw * 0.12) : int(tw * 0.88)]
            hsv_in = cv2.cvtColor(tint_in, cv2.COLOR_BGR2HSV)
            bright_m = hsv_in[:, :, 2] >= 80
            slot_tier_hint = ""
            if int(bright_m.sum()) >= 12:
                bh = hsv_in[:, :, 0][bright_m]
                bs = hsv_in[:, :, 1][bright_m]
                med_s = float(np.median(bs))
                prism_frac = float(((bs >= 35) & ((bh >= 110) | (bh <= 10))).mean())
                gold_frac = float(((bs >= 26) & (bh >= 12) & (bh <= 34)).mean())
                if prism_frac >= 0.25:
                    slot_tier_hint = "棱彩"
                elif gold_frac >= 0.45:
                    slot_tier_hint = "黄金"
                elif med_s <= 26.0:
                    slot_tier_hint = "白银"

            tier_adj = np.zeros(n_rows, dtype=np.float32)
            if slot_tier_hint:
                for i_r, rt in enumerate(row_tiers):
                    if rt == slot_tier_hint:
                        tier_adj[i_r] = 0.07
                    elif rt:
                        tier_adj[i_r] = -0.06

            eff_scores = raw_scores + aram_bonus[None, :] + tier_adj[None, :]
            best_shift_per_row = np.argmax(eff_scores, axis=0)
            best_eff_per_row = eff_scores[best_shift_per_row, np.arange(n_rows)]
            best_raw_per_row = raw_scores[best_shift_per_row, np.arange(n_rows)]

            best_by_aid: dict[str, tuple[float, float, tuple[int, int]]] = {}
            top_idx = np.argpartition(best_eff_per_row, -min(24, n_rows))[-min(24, n_rows) :]
            for r_i in top_idx:
                eff = float(best_eff_per_row[r_i])
                raw = float(best_raw_per_row[r_i])
                aid = t_keys[int(r_i)]
                sh = q_shifts[int(best_shift_per_row[r_i])]
                prev = best_by_aid.get(aid)
                if prev is None or eff > prev[0]:
                    best_by_aid[aid] = (eff, raw, sh)

            for aid, (eff, raw, (bdx, bdy)) in sorted(best_by_aid.items(), key=lambda kv: -kv[1][0]):
                if raw < threshold or eff < threshold:
                    continue
                aug = self.store.augments_by_id.get(aid)
                if aug is None or aug.name in used_names:
                    continue
                used_names.add(aug.name)
                snapped = Rect(rect.x + bdx, rect.y + bdy, rect.w, rect.h)
                fresh_by_label[label] = AnchoredSlot(
                    kind="augment",
                    rect=snapped,
                    label=label,
                    confidence=min(0.99, raw),
                    augment=aug,
                )
                break

            # Dynamic Q/W/E ability-icon augments (e.g. ARAM_BreadAndButter / BreadAndJam / BreadAndCheese):
            # In-game Riot replaces the monochrome bread icon with the champion's own colored Q / W / E icon!
            if (
                label not in fresh_by_label
                and active_hero_id is not None
                and self.store.ability_index.matrix is not None
            ):
                hero_obj = self.store.heroes.get(active_hero_id)
                if hero_obj is not None:
                    _, qwer_abs = _split_lol_abilities(hero_obj)
                    bread_map = [
                        (0, "ARAM_BreadAndButter"),
                        (1, "ARAM_BreadAndJam"),
                        (2, "ARAM_BreadAndCheese"),
                    ]
                    ab_mat = self.store.ability_index.matrix
                    ab_keys = self.store.ability_index.keys
                    qwe_rows: list[tuple[str, list[int]]] = []
                    for ab_idx, bread_aid in bread_map:
                        if ab_idx < len(qwer_abs) and bread_aid in self.store.augments_by_id:
                            target_key = f"{active_hero_id}:{qwer_abs[ab_idx].internal_name}"
                            r_list = [i_k for i_k, kk in enumerate(ab_keys) if kk == target_key]
                            if r_list:
                                qwe_rows.append((bread_aid, r_list))
                    if qwe_rows:
                        best_b_sc = 0.0
                        best_b_aid = ""
                        best_b_sh = (0, 0)
                        for dy in (-step, 0, step):
                            for dx in (-step, 0, step):
                                bp = self._crop_local(
                                    frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h)
                                )
                                if bp is None:
                                    continue
                                bvec = compute_ability_zncc_descriptor(bp)
                                for bread_aid, r_list in qwe_rows:
                                    sc = max(float(ab_mat[r_i] @ bvec) for r_i in r_list)
                                    if sc > best_b_sc:
                                        best_b_sc = sc
                                        best_b_aid = bread_aid
                                        best_b_sh = (dx, dy)
                        if best_b_sc >= 0.62 and best_b_aid:
                            b_aug = self.store.augments_by_id.get(best_b_aid)
                            if b_aug is not None and b_aug.name not in used_names:
                                used_names.add(b_aug.name)
                                fresh_by_label[label] = AnchoredSlot(
                                    kind="augment",
                                    rect=Rect(rect.x + best_b_sh[0], rect.y + best_b_sh[1], rect.w, rect.h),
                                    label=label,
                                    confidence=min(0.99, best_b_sc),
                                    augment=b_aug,
                                )

        # Zero-flicker monotonic persistence: chosen ARAM augments stay permanently for the match!
        merged: dict[str, AnchoredSlot] = {}
        all_labels = [f"海克斯{i}" for i in range(1, 7)]
        for lbl in all_labels:
            prev_s = self._last_aug_slots.get(lbl)
            new_s = fresh_by_label.get(lbl)
            if prev_s is None and new_s is not None:
                merged[lbl] = new_s
            elif prev_s is not None and new_s is None:
                # Keep previously locked augment through brief blur / VFX / hover dips
                merged[lbl] = prev_s
            elif prev_s is not None and new_s is not None:
                same_aug = (
                    prev_s.augment is not None
                    and new_s.augment is not None
                    and prev_s.augment.id == new_s.augment.id
                )
                if same_aug:
                    # Pin rect if within ±4px so boxes never micro-jitter
                    use_rect = (
                        prev_s.rect
                        if (abs(new_s.rect.x - prev_s.rect.x) <= 4 and abs(new_s.rect.y - prev_s.rect.y) <= 4)
                        else new_s.rect
                    )
                    merged[lbl] = AnchoredSlot(
                        kind="augment",
                        rect=use_rect,
                        label=lbl,
                        confidence=max(prev_s.confidence, new_s.confidence),
                        augment=prev_s.augment,
                    )
                elif new_s.confidence >= prev_s.confidence + 0.08:
                    # Only replace a locked augment if the fresh match is clearly stronger
                    merged[lbl] = new_s
                else:
                    merged[lbl] = prev_s

        self._last_aug_slots = merged
        return list(merged.values())

    def list_rune_trees(self) -> list[dict]:
        return list(self.store.rune_trees)

    def get_hero(self, hero_id: int) -> Optional[HeroInfo]:
        return self.store.heroes.get(hero_id)

    def get_inventory_slots_for_viewport(self, viewport: Rect) -> list[tuple[str, Rect]]:
        return get_lol_inventory_slot_rects(viewport)

    def _crop_local(self, frame_bgr: np.ndarray, viewport: Rect, rect: Rect) -> Optional[np.ndarray]:
        fh, fw = frame_bgr.shape[:2]
        x1 = max(0, rect.x - viewport.x)
        y1 = max(0, rect.y - viewport.y)
        x2 = min(fw, rect.x2 - viewport.x)
        y2 = min(fh, rect.y2 - viewport.y)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return frame_bgr[y1:y2, x1:x2]

    def _get_allowed_item_keys(self, slot_label: str, active_hero_id: Optional[int] = None) -> Optional[set[str]]:
        trinket_ids = {"2052", "220013", "3330", "3340", "3348", "3363", "3364"}
        if slot_label == "饰品":
            if self._last_aug_panel_corner is not None:
                # In ARAM / ARAM: Mayhem, the trinket slot only holds Poro-Snax (2052/220013) or Arcane Sweeper (3348)
                aram_trinkets = {k for k in ("2052", "220013", "3348") if k in self.store.items_by_short}
                return aram_trinkets or None
            trinkets = {
                k
                for k, it in self.store.items_by_short.items()
                if (k in trinket_ids or it.neutral_tier >= 0) and k not in ("2055", "2052", "220013", "3348")
            }
            # 3330 (Scarecrow Effigy) is Fiddlesticks-only (hero_id=9)
            if active_hero_id is not None and active_hero_id != 9:
                trinkets.discard("3330")
            return trinkets or None
        # Exclude trinket-only items from main slots; in ARAM also exclude SR Jungle Pet eggs (1101/1102/1103)
        # so glowing red/cyan pet icons never hijack stacked Heartsteel / Tear icons!
        exclude = set(trinket_ids)
        if self._last_aug_panel_corner is not None:
            exclude.update({"1101", "1102", "1103"})
        main_items = {k for k in self.store.items_by_short.keys() if k not in exclude}
        return main_items or None

    def _match_cd_item(
        self,
        padded_patch_bgr: np.ndarray,
        pad_px: int,
        allowed_keys: Optional[set[str]] = None,
        preferred_short: Optional[str] = None,
    ) -> tuple[str, float]:
        if (
            self.store.item_cd_gx is None
            or self.store.item_cd_gy is None
            or self.store.item_cd_chr is None
            or not self.store.item_cd_keys
        ):
            return "", 0.0

        ph, pw = padded_patch_bgr.shape[:2]
        bw = pw - 2 * pad_px
        bh = ph - 2 * pad_px
        if bw < 10 or bh < 10:
            return "", 0.0

        if allowed_keys is not None:
            row_idx = [i for i, k in enumerate(self.store.item_cd_keys) if k in allowed_keys]
            if not row_idx:
                return "", 0.0
            sel = np.array(row_idx, dtype=np.int32)
            T_GX = self.store.item_cd_gx[sel]
            T_GY = self.store.item_cd_gy[sel]
            T_CHR = self.store.item_cd_chr[sel]
            sub_keys = [self.store.item_cd_keys[i] for i in row_idx]
        else:
            T_GX = self.store.item_cd_gx
            T_GY = self.store.item_cd_gy
            T_CHR = self.store.item_cd_chr
            sub_keys = self.store.item_cd_keys

        best_by_row = np.full(len(sub_keys), -1.0, dtype=np.float32)
        if pad_px >= 2:
            s1 = max(1, pad_px // 2)
            shift_pairs = [(0, 0), (-s1, 0), (s1, 0), (0, -s1), (0, s1), (-pad_px, 0), (pad_px, 0), (0, -pad_px), (0, pad_px)]
        elif pad_px == 1:
            shift_pairs = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        else:
            shift_pairs = [(0, 0)]
        k3 = np.ones((3, 3), dtype=np.uint8)

        for dy, dx in shift_pairs:
            y1, x1 = pad_px + dy, pad_px + dx
            if y1 < 0 or x1 < 0 or y1 + bh > ph or x1 + bw > pw:
                continue
            sub = padded_patch_bgr[y1 : y1 + bh, x1 : x1 + bw]
            qr = cv2.resize(sub, (32, 32), interpolation=cv2.INTER_AREA)
            qg = cv2.cvtColor(qr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            qgx = cv2.Sobel(qg, cv2.CV_32F, 1, 0, ksize=3)
            qgy = cv2.Sobel(qg, cv2.CV_32F, 0, 1, ksize=3)
            qhsv = cv2.cvtColor(qr, cv2.COLOR_BGR2HSV)

            bad = (qhsv[:, :, 2] > 145) & (qhsv[:, :, 1] < 55)
            bad = cv2.dilate(bad.astype(np.uint8), k3) > 0
            bad[20:, 19:] = True  # stack/charge number corner
            bad[0:2, :] = True
            bad[-2:, :] = True
            bad[:, 0:2] = True
            bad[:, -2:] = True
            vm = (~bad).ravel()
            if int(vm.sum()) < 160:
                continue

            qa = np.concatenate([qgx.ravel()[vm], qgy.ravel()[vm]])
            qa_n = float(np.linalg.norm(qa))
            # Reject flat near-empty dark patches whose tiny JPEG noise gets amplified by unit normalization!
            if qa_n < 160.0:
                continue
            qa /= qa_n

            TB = np.concatenate([T_GX[:, vm], T_GY[:, vm]], axis=1)
            tb_n = np.linalg.norm(TB, axis=1) + 1e-6
            s_edge = (TB @ qa) / tb_n

            qf = qr.astype(np.float32)
            vb = (~bad) & (qg > 30)
            s_hue = np.zeros(len(sub_keys), dtype=np.float32)
            if int(vb.sum()) > 16:
                qc = np.array(
                    [
                        float((qf[:, :, 2] - qf[:, :, 1])[vb].mean()),
                        float((qf[:, :, 2] - qf[:, :, 0])[vb].mean()),
                        float((qf[:, :, 1] - qf[:, :, 0])[vb].mean()),
                    ],
                    dtype=np.float32,
                )
                qn = float(np.linalg.norm(qc))
                if qn > 3.0:
                    s_hue = T_CHR @ (qc / qn)

            sc = 0.85 * s_edge + 0.15 * np.maximum(0.0, s_hue)
            best_by_row = np.maximum(best_by_row, sc)

        if preferred_short:
            for idx, k in enumerate(sub_keys):
                if k == preferred_short and best_by_row[idx] >= 0.24:
                    best_by_row[idx] += 0.14

        best_idx = int(np.argmax(best_by_row))
        if best_idx < 0 or best_by_row[best_idx] <= 0.0:
            return "", 0.0
        return sub_keys[best_idx], min(0.99, float(best_by_row[best_idx]))

    def recognize_live_item_patch(
        self,
        padded_patch_bgr: np.ndarray,
        pad_px: int,
        slot_label: str,
        slot_rect: Rect,
        threshold: float = 0.50,
        preferred_short: Optional[str] = None,
        active_hero_id: Optional[int] = None,
    ) -> Optional[HoverResult]:
        if self.store.item_index.size == 0 or padded_patch_bgr is None:
            return None
        ph, pw = padded_patch_bgr.shape[:2]
        bw = pw - 2 * pad_px
        bh = ph - 2 * pad_px
        if bw < 10 or bh < 10:
            return None

        center = padded_patch_bgr[pad_px : pad_px + bh, pad_px : pad_px + bw]
        if _is_empty_lol_item_slot(center):
            return None

        allowed = self._get_allowed_item_keys(slot_label, active_hero_id=active_hero_id)
        is_cd = _is_cd_lol_patch(center)

        best_key = ""
        best_sc = 0.0
        shifts = (-pad_px, 0, pad_px) if pad_px > 0 else (0,)
        # ALWAYS run full RGB+gradient ZNCC first (even on metallic/grey items like Mercury's Treads
        # or Chain Vest that look low-saturation to _is_cd_lol_patch!)
        for dy in shifts:
            for dx in shifts:
                y1, x1 = pad_px + dy, pad_px + dx
                if y1 < 0 or x1 < 0 or y1 + bh > ph or x1 + bw > pw:
                    continue
                sub = padded_patch_bgr[y1 : y1 + bh, x1 : x1 + bw]
                if _is_empty_lol_item_slot(sub):
                    continue
                vec = compute_ability_zncc_descriptor(sub)
                hits = self.store.item_index.search(vec, top_k=1, allowed_keys=allowed)
                if hits and hits[0][1] > best_sc:
                    best_key, best_sc = hits[0][0], float(hits[0][1])

        used_cd = False
        if is_cd or best_sc < 0.72:
            cd_key, cd_sc = self._match_cd_item(
                padded_patch_bgr, pad_px, allowed_keys=allowed, preferred_short=preferred_short
            )
            # Also run Visible-Pixel Masked RGB-ZNCC + Sobel (immune to LoL's bright blue clock-sweep + white CD digits!)
            m_key, m_sc, _ = self._get_item_cd_bank().match_padded(
                padded_patch_bgr,
                pad_px,
                allowed_keys=allowed,
                preferred_key=preferred_short,
                mask_blue_sweep=True,
                mask_dark_sweep=False,
                mask_bottom_right=True,
                min_visible=65,
                min_grad_norm=90.0,
            )
            if m_key and m_sc > cd_sc:
                cd_key, cd_sc = m_key, m_sc
            cd_floor = 0.45 if (preferred_short and cd_key == preferred_short) else 0.48
            if cd_key and cd_sc >= cd_floor:
                # Only let CD matching override a solid RGB ZNCC hit when it clearly wins
                # or the patch is genuinely on CD and RGB ZNCC dropped below threshold
                if best_sc < threshold or (is_cd and cd_sc >= best_sc + 0.04) or cd_sc >= best_sc + 0.08:
                    best_key, best_sc, used_cd = cd_key, cd_sc, True

        min_th = 0.48 if used_cd else (0.44 if slot_label == "饰品" else threshold)
        if best_sc < min_th or not best_key:
            return None
        it = self.store.items_by_short.get(best_key)
        if it is None:
            return None
        return HoverResult(
            kind="item",
            confidence=best_sc,
            source="item_slot_cd" if used_cd else "item_slot",
            anchor_rect=slot_rect,
            item=it,
            slot_label=slot_label,
        )

    def _get_hero_status_descs(self, hero: Optional[HeroInfo]) -> list[tuple[AbilityInfo, np.ndarray, np.ndarray]]:
        if hero is None:
            return []
        if hero.id != self._status_hero_id:
            out: list[tuple[AbilityInfo, np.ndarray, np.ndarray]] = []
            for ab in hero.abilities:
                if not ab.icon_path:
                    continue
                ic = load_image_unicode(ab.icon_path)
                if ic is None or ic.size == 0:
                    continue
                out.append((ab, compute_lol_status_color_desc(ic), compute_lol_status_gray_desc(ic)))
            self._status_hero_id = hero.id
            self._status_hero_descs = out
        return self._status_hero_descs

    def _scan_status_buffs(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        hud_anchor: Optional[LoLBottomHudAnchor],
        active_hero: Optional[HeroInfo] = None,
    ) -> list[AnchoredSlot]:
        """Recognize LoL Buff (left, steel-blue border) & Debuff (right, red border) status icons above QWER.

        Follows the upgraded 250ms architecture:
        - Anchored strictly to `LoLBottomHudAnchor` with physical square-frame / red-border presence gates
        - Per-slot `SlotDeltaCache` skips unchanged buffs/debuffs in <0.04ms while refreshing changes immediately
        - HD Lanczos4 + gentle Unsharp Mask clarity boost on small (<48px) stream icons
        - Stack-digit-masked dual Color/Grayscale matching (automatically handles grayscale cooldown debuffs like 骸骨镀层!)
        """
        if hud_anchor is None or self.store.status_color_index.size == 0:
            return []

        if (self._last_status_vp is not None and not self._same_viewport(self._last_status_vp, viewport)) or (
            active_hero is not None
            and self._last_status_hero_id is not None
            and active_hero.id != self._last_status_hero_id
        ):
            self._last_status_slots.clear()
        self._last_status_vp = viewport
        if active_hero is not None:
            self._last_status_hero_id = active_hero.id

        buff_rects, debuff_rects = get_lol_status_bar_rects(
            hud_anchor, frame_bgr=frame_bgr, viewport=viewport
        )
        if not buff_rects and not debuff_rects:
            return []

        hero_descs = self._get_hero_status_descs(active_hero)
        step = max(1, int(round(hud_anchor.u * 0.9)))
        slots: list[AnchoredSlot] = []
        used_names: set[str] = set()
        seen_labels: set[str] = set()

        def _match_one_status(rect: Rect, is_debuff: bool) -> Optional[tuple[AbilityInfo, float]]:
            center = self._crop_local(frame_bgr, viewport, rect)
            if center is None or center.size == 0:
                return None
            hsv_c = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
            ch_h, ch_w = center.shape[:2]
            inn_s = hsv_c[int(ch_h * 0.14) : int(ch_h * 0.65), int(ch_w * 0.14) : int(ch_w * 0.86), 1]
            is_gray_cd = float(inn_s.mean()) < 38.0 if inn_s.size else False

            idx = self.store.status_gray_index if is_gray_cd else self.store.status_color_index
            if idx.matrix is None or idx.size == 0:
                return None

            need_hd = min(rect.w, rect.h) < 34
            # Strip the 2px outer steel-blue/crimson border so inner artwork aligns 1-to-1 with official icon art!
            ins = max(1, int(round(rect.w * 0.055))) if min(rect.w, rect.h) >= 18 else 1
            in_w = max(8, rect.w - 2 * ins)
            in_h = max(8, rect.h - 2 * ins)
            q_vecs: list[np.ndarray] = []
            for dx, dy in ((0, 0), (-step, 0), (step, 0), (0, -step), (0, step)):
                p = self._crop_local(
                    frame_bgr, viewport, Rect(rect.x + ins + dx, rect.y + ins + dy, in_w, in_h)
                )
                if p is None:
                    continue
                p_eval = upscale_sharpen_icon(p, min_side=56, amount=0.25) if need_hd else p
                q_vecs.append(compute_lol_status_gray_desc(p_eval) if is_gray_cd else compute_lol_status_color_desc(p_eval))
            if not q_vecs:
                return None

            q_mat = np.stack(q_vecs, axis=0)
            sc_vec = (q_mat @ idx.matrix.T).max(axis=0)
            top_k = min(14, len(sc_vec))
            top_i = np.argpartition(sc_vec, -top_k)[-top_k:]

            # Deduplicate by name so margin reflects separation over the 2nd DISTINCT status!
            by_name: dict[str, tuple[float, float, AbilityInfo]] = {}  # name -> (eff, raw, ab)
            for ri in top_i:
                skey = idx.keys[int(ri)]
                ab = self.store.status_info_by_key.get(skey)
                if ab is None:
                    continue
                raw = float(sc_vec[int(ri)])
                bonus = 0.05 if skey.startswith("status:") else (0.04 if skey.startswith("rune:") else 0.0)
                if is_debuff and is_gray_cd and skey.startswith(("rune:", "item:")):
                    bonus += 0.04
                eff = raw + bonus
                prev_e = by_name.get(ab.name)
                if prev_e is None or eff > prev_e[0]:
                    by_name[ab.name] = (eff, raw, ab)

            for ab_h, c_desc, g_desc in hero_descs:
                h_desc = g_desc if is_gray_cd else c_desc
                raw_h = float((q_mat @ h_desc).max())
                eff_h = raw_h + 0.06
                prev_e = by_name.get(ab_h.name)
                if prev_e is None or eff_h > prev_e[0]:
                    by_name[ab_h.name] = (eff_h, raw_h, ab_h)

            if not by_name:
                return None
            ranked = sorted(by_name.values(), key=lambda t: -t[0])
            best_eff, best_raw, best_ab = ranked[0]
            second_eff = ranked[1][0] if len(ranked) > 1 else 0.0
            margin = max(0.0, best_eff - second_eff)

            min_thr = 0.60 if best_ab.internal_name.startswith("item_") else (0.57 if is_gray_cd else 0.56)
            passed = (best_raw >= min_thr) or (
                (not best_ab.internal_name.startswith("item_")) and best_raw >= 0.52 and margin >= 0.08
            )
            if not passed:
                return None

            if is_debuff and is_gray_cd and "冷却" not in best_ab.name and not best_ab.internal_name.startswith("status_"):
                ab_out = AbilityInfo(
                    id=best_ab.id,
                    internal_name=best_ab.internal_name,
                    name=f"{best_ab.name}（冷却中）",
                    hero_id=best_ab.hero_id,
                    hero_name=best_ab.hero_name,
                    description=best_ab.description,
                    cooldowns=best_ab.cooldowns,
                    behavior=f"{best_ab.behavior} · 冷却计时",
                    icon_path=best_ab.icon_path,
                )
            else:
                ab_out = best_ab
            return ab_out, min(0.99, best_raw)

        # 1. Left-aligned Buff row (100% left-packed -> stop immediately on first absent square so zero phantom boxes!)
        n_buff_present = 0
        for i_b, (lbl, rect) in enumerate(buff_rects):
            ckey = f"st_buff:{i_b}"
            present = is_lol_buff_slot_present(frame_bgr, viewport, rect)
            if not present:
                self._slot_cache.invalidate(ckey)
                break
            n_buff_present = i_b + 1
            center_p = self._crop_local(frame_bgr, viewport, rect)
            # NEVER permanently lock None so briefly occluded buffs (e.g. spell VFX / stack animation) recover immediately!
            s_hit, s_cached = self._slot_cache.get(
                ckey, center_p, rect, mad_thr=6.5, cos_thr=0.96, min_lock_conf=0.52, allow_none_lock=False
            )
            if s_hit and isinstance(s_cached, AnchoredSlot) and s_cached.ability is not None:
                if s_cached.ability.name not in used_names:
                    used_names.add(s_cached.ability.name)
                    seen_labels.add(lbl)
                    self._last_status_slots[lbl] = (s_cached, 0)
                    slots.append(s_cached)
                continue
            res = _match_one_status(rect, is_debuff=False)
            if res is not None:
                ab_m, conf_m = res
                if ab_m.name not in used_names:
                    used_names.add(ab_m.name)
                    sl = AnchoredSlot(
                        kind="ability",
                        rect=rect,
                        label=lbl,
                        confidence=conf_m,
                        ability=ab_m,
                    )
                    self._slot_cache.put(ckey, center_p, sl, conf_m, rect)
                    self._last_status_slots[lbl] = (sl, 0)
                    seen_labels.add(lbl)
                    slots.append(sl)
            elif lbl in self._last_status_slots:
                # Icon's physical 4-side square frame IS still present (e.g. mid-duration sweep darkening) -> hold up to 3 ticks!
                prev_sl, ms = self._last_status_slots[lbl]
                if ms < 3 and prev_sl.ability is not None and prev_sl.ability.name not in used_names:
                    held = AnchoredSlot(
                        kind="ability",
                        rect=rect,
                        label=lbl,
                        confidence=prev_sl.confidence,
                        ability=prev_sl.ability,
                    )
                    used_names.add(prev_sl.ability.name)
                    self._last_status_slots[lbl] = (held, ms + 1)
                    seen_labels.add(lbl)
                    slots.append(held)

        # Immediately purge any stale slots BEYOND the physically present buff count (zero ghost boxes on empty space!)
        for k_b in range(n_buff_present, len(buff_rects)):
            self._slot_cache.invalidate(f"st_buff:{k_b}")
            self._last_status_slots.pop(f"增益{k_b + 1}", None)

        # 2. Right-aligned Debuff row (red-bordered, 100% right-packed -> stop immediately on first absent square)
        n_debuff_present = 0
        for j_d, (lbl, rect) in enumerate(debuff_rects):
            ckey = f"st_debuff:{j_d}"
            present = is_lol_debuff_slot_present(frame_bgr, viewport, rect)
            if not present:
                self._slot_cache.invalidate(ckey)
                break
            n_debuff_present = j_d + 1
            center_p = self._crop_local(frame_bgr, viewport, rect)
            s_hit, s_cached = self._slot_cache.get(
                ckey, center_p, rect, mad_thr=6.5, cos_thr=0.96, min_lock_conf=0.52, allow_none_lock=False
            )
            if s_hit and isinstance(s_cached, AnchoredSlot):
                seen_labels.add(lbl)
                self._last_status_slots[lbl] = (s_cached, 0)
                slots.append(s_cached)
                continue
            res = _match_one_status(rect, is_debuff=True)
            if res is not None:
                ab_m, conf_m = res
                sl = AnchoredSlot(
                    kind="ability",
                    rect=rect,
                    label=lbl,
                    confidence=conf_m,
                    ability=ab_m,
                )
                self._slot_cache.put(ckey, center_p, sl, conf_m, rect)
                self._last_status_slots[lbl] = (sl, 0)
                seen_labels.add(lbl)
                slots.append(sl)
            elif lbl in self._last_status_slots:
                prev_sl, ms = self._last_status_slots[lbl]
                if ms < 3 and prev_sl.ability is not None:
                    held = AnchoredSlot(
                        kind="ability",
                        rect=rect,
                        label=lbl,
                        confidence=prev_sl.confidence,
                        ability=prev_sl.ability,
                    )
                    self._last_status_slots[lbl] = (held, ms + 1)
                    seen_labels.add(lbl)
                    slots.append(held)

        for k_d in range(n_debuff_present, len(debuff_rects)):
            self._slot_cache.invalidate(f"st_debuff:{k_d}")
            self._last_status_slots.pop(f"减益{k_d + 1}", None)

        # Clean out any leftover labels not seen on this tick (only physically-present slots above hold during VFX!)
        for prev_lbl in list(self._last_status_slots.keys()):
            if prev_lbl not in seen_labels:
                self._last_status_slots.pop(prev_lbl, None)

        return slots

    def _scan_summoners(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        hud_anchor: Optional[LoLBottomHudAnchor],
        active_hero_id: Optional[int] = None,
    ) -> list[AnchoredSlot]:
        if self.store.summoner_index.size == 0:
            return []
        if (self._last_summoner_vp is not None and not self._same_viewport(self._last_summoner_vp, viewport)) or (
            active_hero_id is not None
            and self._last_summoner_hero_id is not None
            and active_hero_id != self._last_summoner_hero_id
        ):
            self._last_summoner_slots.clear()
        self._last_summoner_vp = viewport
        if active_hero_id is not None:
            self._last_summoner_hero_id = active_hero_id

        slots: list[AnchoredSlot] = []
        pad = max(2, int(round(viewport.w / 640.0)))
        for lbl, rect in get_lol_summoner_slot_rects(viewport, hud_anchor=hud_anchor):
            prev_locked = self._last_summoner_slots.get(lbl)
            center = self._crop_local(frame_bgr, viewport, rect)
            sum_hit, sum_cached = self._slot_cache.get(
                f"sum:{lbl}", center, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.62, allow_none_lock=False
            )
            if sum_hit and isinstance(sum_cached, AnchoredSlot):
                slots.append(sum_cached)
                continue
            is_cd = _is_cd_lol_patch(center) if center is not None else False

            best_k, best_sc = "", 0.0
            for dy in (-pad, 0, pad):
                for dx in (-pad, 0, pad):
                    p = self._crop_local(frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h))
                    if p is None:
                        continue
                    hits = self.store.summoner_index.search(compute_ability_zncc_descriptor(p), top_k=1)
                    if hits and hits[0][1] > best_sc:
                        best_k, best_sc = hits[0][0], float(hits[0][1])

            used_masked = False
            if is_cd or best_sc < 0.68:
                padded_r = Rect(rect.x - pad, rect.y - pad, rect.w + 2 * pad, rect.h + 2 * pad)
                padded_p = self._crop_local(frame_bgr, viewport, padded_r)
                if padded_p is not None:
                    pref_k = prev_locked.ability.internal_name if (prev_locked and prev_locked.ability) else None
                    mk, msc, m2 = self._get_summoner_cd_bank().match_padded(
                        padded_p,
                        pad,
                        preferred_key=pref_k,
                        mask_blue_sweep=True,
                        mask_dark_sweep=False,
                        min_visible=55,
                        min_grad_norm=70.0,
                    )
                    if mk and msc >= 0.46 and (msc - m2 >= 0.06 or msc >= 0.62) and (msc > best_sc or is_cd):
                        best_k, best_sc, used_masked = mk, msc, True

            # Temporal Summoner Spell lock: D/F stay fixed through 300s Flash/Ignite cooldowns,
            # while still allowing clean non-CD swap (e.g. Unsealed Spellbook / ARAM augment swap)!
            if prev_locked is not None and prev_locked.ability is not None:
                if is_cd or not best_k or best_sc < 0.76:
                    held = AnchoredSlot(
                        kind="ability",
                        rect=rect,
                        label=lbl,
                        confidence=prev_locked.confidence,
                        ability=prev_locked.ability,
                    )
                    self._last_summoner_slots[lbl] = held
                    slots.append(held)
                    continue

            min_s = (
                0.46
                if used_masked
                else (0.65 if best_k in ("SummonerSnowball", "SummonerMana") else 0.42)
            )
            if best_k and best_sc >= min_s:
                ab = self.store.summoners_by_id.get(best_k)
                if ab is not None:
                    slot_obj = AnchoredSlot(
                        kind="ability",
                        rect=rect,
                        label=lbl,
                        confidence=best_sc,
                        ability=ab,
                    )
                    if (not is_cd and best_sc >= 0.65) or (used_masked and best_sc >= 0.66):
                        self._last_summoner_slots[lbl] = slot_obj
                        if center is not None:
                            self._slot_cache.put(f"sum:{lbl}", center, slot_obj, best_sc, rect)
                    slots.append(slot_obj)
        return slots

    def _scan_items(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        hud_anchor: Optional[LoLBottomHudAnchor],
        active_hero_id: Optional[int] = None,
    ) -> tuple[list[AnchoredSlot], list[tuple[str, Rect]]]:
        inv_rects = get_lol_inventory_slot_rects(viewport, hud_anchor=hud_anchor)
        if self.store.item_index.size == 0:
            return [], inv_rects
        if (self._last_item_vp is not None and not self._same_viewport(self._last_item_vp, viewport)) or (
            active_hero_id is not None
            and self._last_item_hero_id is not None
            and active_hero_id != self._last_item_hero_id
        ):
            self._last_item_by_slot.clear()
            self._slot_cache.clear()
        self._last_item_vp = viewport
        if active_hero_id is not None:
            self._last_item_hero_id = active_hero_id

        slots: list[AnchoredSlot] = []
        pad = max(2, int(round(viewport.w / 640.0)))
        for lbl, rect in inv_rects:
            padded_rect = Rect(rect.x - pad, rect.y - pad, rect.w + 2 * pad, rect.h + 2 * pad)
            patch = self._crop_local(frame_bgr, viewport, padded_rect)
            if patch is None:
                continue
            center = patch[pad : patch.shape[0] - pad, pad : patch.shape[1] - pad]
            it_hit, it_cached = self._slot_cache.get(
                f"item:{lbl}", center, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.60, allow_none_lock=True
            )
            if it_hit:
                if isinstance(it_cached, AnchoredSlot):
                    slots.append(it_cached)
                continue
            if _is_empty_lol_item_slot(center):
                self._last_item_by_slot.pop(lbl, None)
                self._slot_cache.put(f"item:{lbl}", center, None, 1.0, rect)
                continue
            pref_short = self._last_item_by_slot.get(lbl)
            res = self.recognize_live_item_patch(
                patch, pad, lbl, rect, preferred_short=pref_short, active_hero_id=active_hero_id
            )
            if res is not None and res.item is not None:
                if res.source == "item_slot" and res.confidence >= 0.62:
                    self._last_item_by_slot[lbl] = res.item.short_name
                it_sl = AnchoredSlot(
                    kind="item",
                    rect=rect,
                    label=lbl,
                    confidence=res.confidence,
                    item=res.item,
                )
                if res.confidence >= 0.60:
                    self._slot_cache.put(f"item:{lbl}", center, it_sl, res.confidence, rect)
                slots.append(it_sl)
            elif pref_short and _is_cd_lol_patch(center):
                # Hold confirmed item cleanly when 90%+ obscured by active CD sweep + big countdown digits
                held_it = self.store.items_by_short.get(pref_short)
                if held_it is not None:
                    slots.append(
                        AnchoredSlot(
                            kind="item",
                            rect=rect,
                            label=lbl,
                            confidence=0.60,
                            item=held_it,
                        )
                    )
        return slots, inv_rects

    def _scan_teammates(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        exclude_hero_id: Optional[int] = None,
        threshold: float = 0.52,
    ) -> list[AnchoredSlot]:
        """Auto-detect and recognize the 4 circular teammate champion portraits above the minimap.

        Uses Level-Badge + Ult-Orb + Red-Timer + Right-Edge-Clipped Masked ZNCC so portraits stay accurate
        even when clipped by the right screen edge, overlaid with white level badges ('12'/'10'/'9'), or dead!
        """
        tm_index = (
            self.store.hero_default_index
            if self.store.hero_default_index.size > 0
            else self.store.hero_index
        )
        if tm_index.size == 0:
            return []

        if (self._last_teammate_vp is not None and not self._same_viewport(self._last_teammate_vp, viewport)) or (
            exclude_hero_id is not None
            and self._last_teammate_hero_id is not None
            and exclude_hero_id != self._last_teammate_hero_id
        ):
            self._last_teammate_slots.clear()
        self._last_teammate_vp = viewport
        if exclude_hero_id is not None:
            self._last_teammate_hero_id = exclude_hero_id

        tm_rects = detect_lol_teammate_rects(frame_bgr, viewport)
        if not tm_rects:
            return list(self._last_teammate_slots.values()) if self._last_teammate_slots else []

        tm_hids, T_BGR, T_GRAY = self._get_teammate_tensors()
        yy, xx = np.mgrid[0:32, 0:32]
        in_circ = (((xx - 15.5) / 14.0) ** 2 + ((yy - 15.5) / 14.0) ** 2) <= 1.0
        # Exclude bottom-right white level badge & top-center green/dark ult orb!
        base_clean_mask = in_circ & ~((xx >= 18) & (yy >= 19)) & ~((yy <= 4) & (xx >= 10) & (xx <= 22))
        fh, fw = frame_bgr.shape[:2]

        slots: list[AnchoredSlot] = []
        used_ids: set[int] = set()
        if exclude_hero_id is not None:
            used_ids.add(exclude_hero_id)
        step = max(1, int(round(viewport.w / 640.0)))

        for lbl, rect in tm_rects:
            prev_locked = self._last_teammate_slots.get(lbl)
            p_tm_c = self._crop_local(frame_bgr, viewport, rect)
            tm_hit, tm_cached = self._slot_cache.get(
                f"tm:{lbl}", p_tm_c, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.60, allow_none_lock=False
            )
            if tm_hit and isinstance(tm_cached, AnchoredSlot) and tm_cached.hero is not None:
                if tm_cached.hero.id not in used_ids:
                    used_ids.add(tm_cached.hero.id)
                    slots.append(tm_cached)
                    continue
            best_scores: dict[int, float] = {}
            for dy in (-step, 0, step):
                for dx in (-step, 0, step):
                    lx1 = max(0, (rect.x + dx) - viewport.x)
                    ly1 = max(0, (rect.y + dy) - viewport.y)
                    lx2 = min(fw, (rect.x + dx + rect.w) - viewport.x)
                    ly2 = min(fh, (rect.y + dy + rect.h) - viewport.y)
                    vis_w = lx2 - lx1
                    vis_h = ly2 - ly1
                    if vis_w < max(12, int(rect.w * 0.52)) or vis_h < max(12, int(rect.h * 0.70)):
                        continue
                    raw_p = frame_bgr[ly1:ly2, lx1:lx2]
                    is_clipped = vis_w < rect.w - 2

                    # 1. Masked partial-width + level-badge + red-timer ZNCC (zero distortion on clipped Teammate 4!)
                    if T_BGR is not None and T_GRAY is not None and tm_hids:
                        canvas = np.zeros((rect.h, rect.w, 3), dtype=np.uint8)
                        canvas[:vis_h, :vis_w] = raw_p
                        qr = cv2.resize(canvas, (32, 32), interpolation=cv2.INTER_AREA)
                        vis_cols = max(12, int(round(32.0 * vis_w / max(1, rect.w))) - 1) if is_clipped else 32
                        # Mask red death respawn countdown digits (e.g. '23', '13', '9')
                        r_ch = qr[:, :, 2].astype(np.int16)
                        g_ch = qr[:, :, 1].astype(np.int16)
                        red_timer = (r_ch > 130) & ((r_ch - g_ch) > 45)
                        vm = base_clean_mask & (xx < vis_cols) & (~red_timer)
                        if int(vm.sum()) >= 140:
                            qhsv = cv2.cvtColor(qr, cv2.COLOR_BGR2HSV)
                            mean_sat = float(qhsv[:, :, 1][vm].mean())
                            if mean_sat >= 28.0:
                                q_rgb = qr.astype(np.float32)[vm].ravel()
                                if float(q_rgb.std()) >= 8.0:
                                    q_rgb = q_rgb - float(q_rgb.mean())
                                    q_rgb /= float(np.linalg.norm(q_rgb)) + 1e-6
                                    T_sub = T_BGR[:, vm, :].reshape(len(tm_hids), -1)
                                    T_sub = T_sub - T_sub.mean(axis=1, keepdims=True)
                                    T_sub /= np.linalg.norm(T_sub, axis=1, keepdims=True) + 1e-6
                                    sc_arr = T_sub @ q_rgb
                                    top_i = np.argpartition(sc_arr, -min(4, len(tm_hids)))[-min(4, len(tm_hids)) :]
                                    for i_t in top_i:
                                        hid = tm_hids[int(i_t)]
                                        fsc = float(sc_arr[int(i_t)])
                                        if hid not in best_scores or fsc > best_scores[hid]:
                                            best_scores[hid] = fsc
                            else:
                                # Dead monochrome teammate portrait -> pure luminance ZNCC
                                q_g = cv2.cvtColor(qr, cv2.COLOR_BGR2GRAY).astype(np.float32)[vm]
                                if float(q_g.std()) >= 8.0:
                                    q_g = q_g - float(q_g.mean())
                                    q_g /= float(np.linalg.norm(q_g)) + 1e-6
                                    T_sub = T_GRAY[:, vm]
                                    T_sub = T_sub - T_sub.mean(axis=1, keepdims=True)
                                    T_sub /= np.linalg.norm(T_sub, axis=1, keepdims=True) + 1e-6
                                    sc_arr = (T_sub @ q_g) * 0.94
                                    top_i = np.argpartition(sc_arr, -min(4, len(tm_hids)))[-min(4, len(tm_hids)) :]
                                    for i_t in top_i:
                                        hid = tm_hids[int(i_t)]
                                        fsc = float(sc_arr[int(i_t)])
                                        if hid not in best_scores or fsc > best_scores[hid]:
                                            best_scores[hid] = fsc

                    # 2. Companion full-circle default index for unclipped portraits
                    if not is_clipped:
                        vec = compute_ability_zncc_descriptor(_neutralize_circle_corners(raw_p))
                        for k, sc in tm_index.search(vec, top_k=4):
                            hid = int(k)
                            if hid not in best_scores or sc > best_scores[hid]:
                                best_scores[hid] = float(sc)

            # Clamp display rect to visible screen bounds for clean box drawing
            vis_rect = Rect(
                rect.x,
                rect.y,
                max(14, min(rect.w, viewport.x + fw - rect.x)),
                max(14, min(rect.h, viewport.y + fh - rect.y)),
            )

            picked: Optional[AnchoredSlot] = None
            ranked = sorted(best_scores.items(), key=lambda kv: -kv[1])
            for hid, sc in ranked:
                if sc < threshold:
                    break
                if hid in used_ids:
                    continue
                hero = self.store.heroes.get(hid)
                if hero is not None:
                    picked = AnchoredSlot(
                        kind="hero",
                        rect=vis_rect,
                        label=lbl,
                        confidence=min(0.99, sc),
                        hero=hero,
                    )
                    break

            # Teammate roster lock: teammates never change mid-match (only replace if a clearly stronger match wins!)
            if prev_locked is not None and prev_locked.hero is not None:
                if picked is None or (
                    picked.hero is not None
                    and picked.hero.id != prev_locked.hero.id
                    and picked.confidence < prev_locked.confidence + 0.12
                ):
                    if prev_locked.hero.id not in used_ids:
                        held = AnchoredSlot(
                            kind="hero",
                            rect=vis_rect,
                            label=lbl,
                            confidence=prev_locked.confidence,
                            hero=prev_locked.hero,
                        )
                        used_ids.add(prev_locked.hero.id)
                        self._last_teammate_slots[lbl] = held
                        slots.append(held)
                        continue

            if picked is not None and picked.hero is not None:
                used_ids.add(picked.hero.id)
                if picked.confidence >= 0.60:
                    self._last_teammate_slots[lbl] = picked
                    self._slot_cache.put(f"tm:{lbl}", p_tm_c, picked, picked.confidence, rect)
                slots.append(picked)
        return slots

    def _get_pro_core_hero_index(self) -> tuple[Optional[np.ndarray], list[int]]:
        """Lazily build an inner-core [16%:76%, 8%:92%] default-skin champion ZNCC matrix (~172 base icons).

        Strips top bounty banners ('268G'/'187G') and bottom level/stack badges ('10'/'513')
        for ultra-accurate Pro Broadcast small-portrait recognition (even at 17x17px windowed!).
        """
        src_mat = self.store.hero_default_index.matrix
        if getattr(self, "_pro_core_h_src", None) is src_mat:
            return getattr(self, "_pro_core_h_mat", None), getattr(self, "_pro_core_h_keys", [])
        vecs: list[np.ndarray] = []
        keys: list[int] = []
        for hid, hero in self.store.heroes.items():
            if not hero.icon_path:
                continue
            try:
                raw = np.fromfile(hero.icon_path, dtype=np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            except Exception:
                img = None
            if img is None or img.size == 0:
                continue
            ih, iw = img.shape[:2]
            core = img[int(ih * 0.16) : int(ih * 0.76), int(iw * 0.08) : int(iw * 0.92)]
            if core.size > 0:
                vecs.append(compute_ability_zncc_descriptor(core))
                keys.append(hid)
        mat = np.stack(vecs, axis=0).astype(np.float32) if vecs else None
        self._pro_core_h_src = src_mat
        self._pro_core_h_mat = mat
        self._pro_core_h_keys = keys
        return mat, keys

    def _anchor_pro_spectator(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        pro_anc: LoLProSpectatorAnchor,
        now: float,
        fast_probe: bool = False,
    ) -> AnchorSnapshot:
        """Recognize LPL / LCK / LCC / MSI / Worlds Pro Broadcast HUD:
        - Bottom-center 5v5 scoreboard: all 10 Champions using Base-Skin Default Index + HFlip (LPL/LCC
          mirrors portraits horizontally!) + Inner-Core anti-bounty/level ZNCC!
        - Bottom-left focused player card: active Champion + [被动, Q, W, E, R] + 2 Summoner Spells
        - All 70/80 Item/Trinket slots (auto 6-slot Worlds vs 7-slot LPL/LCC Boots+6!)
        """
        if self._last_pro_vp is not None and not self._same_viewport(self._last_pro_vp, viewport):
            self._pro_locked_champs.clear()
            self._slot_cache.clear()
        self._last_pro_vp = viewport
        self._last_pro_anchor = pro_anc

        # Pro broadcasts ALWAYS display base champion icons on the scoreboard (never skins!) — using
        # hero_default_index (~700 base variants instead of 4700+ skins) eliminates skin false matches!
        use_def = self.store.hero_default_index.size > 0 and self.store.hero_default_index.matrix is not None
        h_mat = self.store.hero_default_index.matrix if use_def else self.store.hero_index.matrix
        h_keys = self.store.hero_default_index.keys if use_def else self.store.hero_index.keys
        core_mat, core_keys = self._get_pro_core_hero_index()
        topbar_slots: list[AnchoredSlot] = []
        used_blue: set[int] = set()
        used_red: set[int] = set()
        step = max(1, int(round(pro_anc.game_w / 1024.0)))
        is_small_win = pro_anc.game_w < 860

        # 1. Scan all 10 scoreboard Champions (Blue 1..5 & Red 1..5) with Normal + HFlip + Inner-Core ZNCC!
        if h_mat is not None:
            raw_picks: list[tuple[str, Rect, Optional[np.ndarray], Optional[AnchoredSlot], dict[int, float]]] = []
            for lbl, rect in get_lol_pro_scoreboard_champion_rects(pro_anc):
                p_c = self._crop_local(frame_bgr, viewport, rect)
                if p_c is None:
                    raw_picks.append((lbl, rect, None, None, {}))
                    continue
                hit_c, cached_c = self._slot_cache.get(
                    f"pro_c:{lbl}", p_c, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.60, allow_none_lock=False
                )
                if hit_c and isinstance(cached_c, AnchoredSlot) and cached_c.hero is not None:
                    raw_picks.append((lbl, rect, p_c, cached_c, {cached_c.hero.id: cached_c.confidence}))
                    continue
                q_vecs: list[np.ndarray] = []
                core_vecs: list[np.ndarray] = []
                sharpen_amt = 0.45 if is_small_win else 0.38
                for dy, dx in ((0, 0), (-step, 0), (step, 0), (0, -step), (0, step)):
                    p = self._crop_local(frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h))
                    if p is not None and float(p.std()) >= 11.0:
                        up = upscale_sharpen_icon(p, 56, sharpen_amt)
                        q_vecs.append(compute_ability_zncc_descriptor(up))
                        q_vecs.append(compute_ability_zncc_descriptor(cv2.flip(up, 1)))
                        ph_p, pw_p = p.shape[:2]
                        pc = p[int(ph_p * 0.16) : int(ph_p * 0.76), int(pw_p * 0.08) : int(pw_p * 0.92)]
                        if pc.size >= 16:
                            upc = upscale_sharpen_icon(pc, 48, sharpen_amt)
                            core_vecs.append(compute_ability_zncc_descriptor(upc))
                            core_vecs.append(compute_ability_zncc_descriptor(cv2.flip(upc, 1)))
                picked: Optional[AnchoredSlot] = None
                cand_scores: dict[int, float] = {}
                if q_vecs:
                    scs = (np.stack(q_vecs, axis=0) @ h_mat.T).max(axis=0)
                    tk = min(6, len(scs))
                    for ti in np.argpartition(scs, -tk)[-tk:]:
                        hid_i = int(h_keys[int(ti)])
                        sc_i = float(scs[int(ti)])
                        if sc_i > cand_scores.get(hid_i, 0.0):
                            cand_scores[hid_i] = sc_i
                if core_vecs and core_mat is not None:
                    cscs = (np.stack(core_vecs, axis=0) @ core_mat.T).max(axis=0)
                    tk = min(6, len(cscs))
                    for ti in np.argpartition(cscs, -tk)[-tk:]:
                        hid_i = int(core_keys[int(ti)])
                        sc_i = float(cscs[int(ti)])
                        if sc_i > cand_scores.get(hid_i, 0.0):
                            cand_scores[hid_i] = sc_i
                min_c_thr = 0.48 if is_small_win else 0.49
                if cand_scores:
                    best_hid, best_sc = max(cand_scores.items(), key=lambda kv: kv[1])
                    if best_sc >= min_c_thr:
                        hero = self.store.heroes.get(best_hid)
                        if hero is not None:
                            picked = AnchoredSlot(
                                kind="hero",
                                rect=rect,
                                label=lbl,
                                confidence=min(0.99, best_sc),
                                hero=hero,
                            )
                raw_picks.append((lbl, rect, p_c, picked, cand_scores))

            # Instant BO5 / video-seek switch: if >=3 confident slots disagree with locked champs, flush cache!
            if self._pro_locked_champs:
                disagree = 0
                for lbl, _, _, picked, _ in raw_picks:
                    prev_lk = self._pro_locked_champs.get(lbl)
                    if (
                        prev_lk is not None
                        and prev_lk.hero is not None
                        and picked is not None
                        and picked.hero is not None
                        and picked.confidence >= 0.58
                        and picked.hero.id != prev_lk.hero.id
                    ):
                        disagree += 1
                if disagree >= 3:
                    self._pro_locked_champs.clear()
                    self._slot_cache.invalidate_prefix("pro_")

            for lbl, rect, p_c, picked, cand_scores in raw_picks:
                used_team = used_blue if lbl.startswith("蓝") else used_red
                prev_locked = self._pro_locked_champs.get(lbl)
                chosen: Optional[AnchoredSlot] = picked
                if chosen is not None and chosen.hero is not None and chosen.hero.id in used_team:
                    chosen = None
                    min_c_thr = 0.48 if is_small_win else 0.49
                    for hid_alt, sc_alt in sorted(cand_scores.items(), key=lambda kv: -kv[1]):
                        if hid_alt in used_team or sc_alt < min_c_thr:
                            continue
                        h_alt = self.store.heroes.get(hid_alt)
                        if h_alt is not None:
                            chosen = AnchoredSlot(
                                kind="hero",
                                rect=rect,
                                label=lbl,
                                confidence=min(0.99, sc_alt),
                                hero=h_alt,
                            )
                            break
                # Hold dead/occluded champion only when fresh observation is missing or weak (< 0.66)
                if (
                    prev_locked is not None
                    and prev_locked.hero is not None
                    and prev_locked.hero.id not in used_team
                    and (
                        chosen is None
                        or (chosen.hero is not None and chosen.hero.id != prev_locked.hero.id and chosen.confidence < 0.66)
                    )
                ):
                    chosen = AnchoredSlot(
                        kind="hero",
                        rect=rect,
                        label=lbl,
                        confidence=prev_locked.confidence,
                        hero=prev_locked.hero,
                    )
                if chosen is not None and chosen.hero is not None:
                    used_team.add(chosen.hero.id)
                    if p_c is not None and chosen.confidence >= 0.68:
                        self._pro_locked_champs[lbl] = chosen
                        self._slot_cache.put(f"pro_c:{lbl}", p_c, chosen, chosen.confidence, rect)
                    topbar_slots.append(chosen)

        # Reject non-LoL coincidence if fewer than 4 of the 10 scoreboard portraits matched real LoL champions
        if len(topbar_slots) < 4:
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        match_pool_ids = {s.hero.id for s in topbar_slots if s.hero is not None}

        # 2. Identify bottom-left focused Champion + emit [被动, Q, W, E, R] & 2 Summoner Spells!
        focused_hero: Optional[HeroInfo] = None
        focused_conf = 0.0
        ability_slots: list[AnchoredSlot] = []
        port_r, ab_rects, sm_rects = get_lol_pro_focused_rects(pro_anc)
        if pro_anc.has_focused_card and h_mat is not None:
            p_bl = self._crop_local(frame_bgr, viewport, port_r)
            if p_bl is not None and float(p_bl.std()) >= 12.0:
                qv = compute_ability_zncc_descriptor(upscale_sharpen_icon(p_bl, 56, 0.35))
                scs = h_mat @ qv
                top_i = np.argpartition(scs, -min(8, len(scs)))[-min(8, len(scs)) :]
                ranked_bl = sorted(((float(scs[int(i)]), int(h_keys[int(i)])) for i in top_i), reverse=True)
                best_tot = 0.0
                for sc, hid in ranked_bl:
                    tot = sc + (0.10 if hid in match_pool_ids else 0.0)
                    if tot > best_tot and sc >= 0.54:
                        best_tot = tot
                        focused_hero = self.store.heroes.get(hid)
                        focused_conf = min(0.99, sc)
            if focused_hero is not None:
                passive, qwer = _split_lol_abilities(focused_hero)
                ab_list: list[Optional[AbilityInfo]] = [passive] + list(qwer) + [None] * max(0, 4 - len(qwer))
                for (lbl, rect), ab in zip(ab_rects, ab_list[:5]):
                    if ab is not None:
                        ability_slots.append(
                            AnchoredSlot(
                                kind="ability",
                                rect=rect,
                                label=lbl,
                                confidence=focused_conf,
                                ability=ab,
                                hero=focused_hero,
                            )
                        )
            # Match the 2 bottom-left Summoner Spells (D, F) with 5-point +-1px micro-shift
            sm_mat = self.store.summoner_index.matrix
            sm_keys = self.store.summoner_index.keys
            if sm_mat is not None:
                for lbl, rect in sm_rects:
                    sm_vecs: list[np.ndarray] = []
                    for dy, dx in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)):
                        p_sm = self._crop_local(frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h))
                        if p_sm is not None and float(p_sm.std()) >= 14.0:
                            sm_vecs.append(compute_ability_zncc_descriptor(upscale_sharpen_icon(p_sm, 48, 0.35)))
                    if not sm_vecs:
                        continue
                    scs = (np.stack(sm_vecs, axis=0) @ sm_mat.T).max(axis=0)
                    bi = int(np.argmax(scs))
                    bsc = float(scs[bi])
                    if bsc >= 0.58:
                        sm_ab = self.store.summoners_by_id.get(sm_keys[bi])
                        if sm_ab is not None:
                            ability_slots.append(
                                AnchoredSlot(
                                    kind="ability",
                                    rect=rect,
                                    label=lbl,
                                    confidence=min(0.99, bsc),
                                    ability=sm_ab,
                                    hero=focused_hero,
                                )
                            )

        # Fallback active_hero to first scoreboard champion if bottom-left card is hidden (e.g. replay/teamfight)
        if focused_hero is None and topbar_slots and topbar_slots[0].hero is not None:
            focused_hero = topbar_slots[0].hero
            focused_conf = topbar_slots[0].confidence

        # 3. Scan all 70 Scoreboard Item / Trinket slots (Summoner's Rift filter + 5-point +-1px batched ZNCC!)
        item_slots: list[AnchoredSlot] = []
        inv_rects = get_lol_pro_scoreboard_item_rects(pro_anc)
        it_mat = self.store.item_index.matrix
        it_keys = self.store.item_index.keys
        if (not fast_probe) and it_mat is not None:
            # Lazily cache Summoner's Rift regular-item & trinket index slices (excludes Arena 6-digit 44xxxx/22xxxx!)
            if not hasattr(self, "_pro_sr_item_mat") or self._pro_sr_item_src is not it_mat:
                _trinket_ids = {"3340", "3363", "3364"}
                sr_reg_idx = [i for i, k in enumerate(it_keys) if len(str(k)) <= 4 and str(k) not in _trinket_ids]
                sr_tr_idx = [i for i, k in enumerate(it_keys) if str(k) in _trinket_ids]
                self._pro_sr_item_src = it_mat
                self._pro_sr_item_mat = it_mat[sr_reg_idx] if sr_reg_idx else it_mat
                self._pro_sr_item_keys = [it_keys[i] for i in sr_reg_idx] if sr_reg_idx else it_keys
                self._pro_tr_item_mat = it_mat[sr_tr_idx] if sr_tr_idx else it_mat
                self._pro_tr_item_keys = [it_keys[i] for i in sr_tr_idx] if sr_tr_idx else it_keys

            reg_meta: list[tuple[str, Rect, np.ndarray]] = []
            reg_vecs: list[np.ndarray] = []
            tr_meta: list[tuple[str, Rect, np.ndarray]] = []
            tr_vecs: list[np.ndarray] = []
            for lbl, rect in inv_rects:
                p_it = self._crop_local(frame_bgr, viewport, rect)
                if p_it is None:
                    continue
                ih_c, ic_c = self._slot_cache.get(
                    f"pro_it:{lbl}", p_it, rect, mad_thr=5.5, cos_thr=0.965, min_lock_conf=0.66, allow_none_lock=True
                )
                if ih_c:
                    if isinstance(ic_c, AnchoredSlot):
                        item_slots.append(ic_c)
                    continue
                # Fast empty dark slot reject (< 0.01ms)
                if float(p_it.std()) < 16.0 or float(p_it.mean()) < 22.0:
                    self._slot_cache.put(f"pro_it:{lbl}", p_it, None, 1.0, rect)
                    continue
                if "饰品" in lbl:
                    tr_meta.append((lbl, rect, p_it))
                    tr_vecs.append(compute_ability_zncc_descriptor(upscale_sharpen_icon(p_it, 48, 0.45)))
                else:
                    reg_meta.append((lbl, rect, p_it))
                    reg_vecs.append(compute_ability_zncc_descriptor(upscale_sharpen_icon(p_it, 48, 0.45)))

            if tr_vecs:
                tr_sc = np.stack(tr_vecs, axis=0) @ self._pro_tr_item_mat.T
                tr_bi = np.argmax(tr_sc, axis=1)
                for row_i, (lbl, rect, p_it) in enumerate(tr_meta):
                    bi = int(tr_bi[row_i])
                    bsc = float(tr_sc[row_i, bi])
                    if bsc >= 0.62:
                        it_obj = self.store.items_by_short.get(self._pro_tr_item_keys[bi])
                        if it_obj is not None:
                            sl = AnchoredSlot(
                                kind="item",
                                rect=rect,
                                label=lbl,
                                confidence=min(0.99, bsc),
                                item=it_obj,
                            )
                            self._slot_cache.put(f"pro_it:{lbl}", p_it, sl, bsc, rect)
                            item_slots.append(sl)
                    else:
                        self._slot_cache.put(f"pro_it:{lbl}", p_it, None, 0.9, rect)

            if reg_vecs:
                # Stage 1: fast 1-point center batch (~8ms for 35 icons); Stage 2: 4-neighbor +-1px ONLY on borderline [0.48..0.72]
                reg_sc = np.stack(reg_vecs, axis=0) @ self._pro_sr_item_mat.T
                reg_bi = np.argmax(reg_sc, axis=1)
                refine_idx: list[int] = []
                refine_vecs: list[np.ndarray] = []
                refine_spans: list[tuple[int, int, int]] = []
                for row_i, (lbl, rect, p_it) in enumerate(reg_meta):
                    bsc = float(reg_sc[row_i, int(reg_bi[row_i])])
                    if 0.44 <= bsc < 0.74:
                        v0 = len(refine_vecs)
                        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            s2 = self._crop_local(frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h))
                            if s2 is not None and s2.size > 0:
                                refine_vecs.append(compute_ability_zncc_descriptor(upscale_sharpen_icon(s2, 48, 0.45)))
                        if len(refine_vecs) > v0:
                            refine_idx.append(row_i)
                            refine_spans.append((row_i, v0, len(refine_vecs)))
                refined_best: dict[int, tuple[int, float]] = {}
                if refine_vecs:
                    ref_sc = np.stack(refine_vecs, axis=0) @ self._pro_sr_item_mat.T
                    for row_i, v0, v1 in refine_spans:
                        mr = ref_sc[v0:v1].max(axis=0)
                        rbi = int(np.argmax(mr))
                        refined_best[row_i] = (rbi, float(mr[rbi]))

                for row_i, (lbl, rect, p_it) in enumerate(reg_meta):
                    bi = int(reg_bi[row_i])
                    bsc = float(reg_sc[row_i, bi])
                    if row_i in refined_best and refined_best[row_i][1] > bsc:
                        bi, bsc = refined_best[row_i]
                    if bsc >= 0.66:
                        it_obj = self.store.items_by_short.get(self._pro_sr_item_keys[bi])
                        if it_obj is not None:
                            sl = AnchoredSlot(
                                kind="item",
                                rect=rect,
                                label=lbl,
                                confidence=min(0.99, bsc),
                                item=it_obj,
                            )
                            self._slot_cache.put(f"pro_it:{lbl}", p_it, sl, bsc, rect)
                            item_slots.append(sl)
                    else:
                        self._slot_cache.put(f"pro_it:{lbl}", p_it, None, 0.9, rect)

        return AnchorSnapshot(
            viewport=viewport,
            active_hero=focused_hero,
            active_hero_confidence=round(focused_conf, 3),
            ability_slots=ability_slots,
            item_slots=item_slots,
            topbar_slots=topbar_slots,
            inventory_slot_rects=inv_rects,
            detected_match_hero_ids=sorted(match_pool_ids),
            source=f"LoL职业赛事·{len(topbar_slots)}英雄+{len(item_slots)}装备",
            timestamp=now,
        )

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
        if not self.store.heroes:
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="no_data")

        # Step 0A: Check Pro Esports Broadcast Spectator HUD (LPL/LCK/MSI/Worlds 5v5 bottom scoreboard) FIRST!
        pro_anc = detect_lol_pro_spectator_anchor(frame_bgr, viewport)
        if pro_anc is not None:
            # Firm anti-jitter lock for Pro Broadcast scoreboard on the same viewport & layout
            prev_pa = self._last_pro_anchor
            if (
                prev_pa is not None
                and self._last_pro_vp is not None
                and self._same_viewport(self._last_pro_vp, viewport)
                and pro_anc.item_cols == prev_pa.item_cols
                and abs(pro_anc.game_x0 - prev_pa.game_x0) <= 8
                and abs(pro_anc.game_y0 - prev_pa.game_y0) <= 8
                and abs(pro_anc.row_hp_ys[0] - prev_pa.row_hp_ys[0]) <= 6
            ):
                pro_anc = LoLProSpectatorAnchor(
                    game_x0=prev_pa.game_x0,
                    game_y0=prev_pa.game_y0,
                    game_w=prev_pa.game_w,
                    game_h=prev_pa.game_h,
                    row_hp_ys=prev_pa.row_hp_ys,
                    row_pitch=prev_pa.row_pitch,
                    has_focused_card=pro_anc.has_focused_card,
                    item_cols=prev_pa.item_cols,
                    item_y_off_frac=prev_pa.item_y_off_frac,
                )
            pro_snap = self._anchor_pro_spectator(frame_bgr, viewport, pro_anc, now, fast_probe=fast_probe)
            if pro_snap.source != "not_target_game":
                return pro_snap

        detected_anchor = detect_lol_bottom_hud_anchor(frame_bgr, viewport)
        hud_anchor = detected_anchor
        if hud_anchor is None and self._last_hud_anchor is not None and self._same_viewport(self._last_vp, viewport):
            # Stay seamlessly locked on death / respawn / HUD tooltips without losing slots!
            hud_anchor = self._last_hud_anchor
        elif (
            hud_anchor is not None
            and self._last_hud_anchor is not None
            and self._same_viewport(self._last_vp, viewport)
        ):
            # Firm anti-jitter position lock on same viewport (eliminates +-1..6px live HP shimmer bounce!)
            pa = self._last_hud_anchor
            if (
                abs(hud_anchor.x_left - pa.x_left) <= 8
                and abs(hud_anchor.y_hp_top - pa.y_hp_top) <= 6
                and abs(hud_anchor.u - pa.u) <= 0.045
            ):
                hud_anchor = pa
            else:
                self._slot_cache.clear()
        elif hud_anchor is None:
            self._last_hud_anchor = None
            self._last_vp = None
            self._reset_augment_cache()

        # Strict Game-Presence Gate: if NO physical LoL HUD was detected (and not manually locked),
        # refuse to run on movies / vlogs / anime / other games!
        if hud_anchor is None and not (locked_hero_id and locked_hero_id in self.store.heroes):
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        # Manual locked champion override
        if locked_hero_id and locked_hero_id in self.store.heroes:
            hero = self.store.heroes[locked_hero_id]
            augment_slots = self._scan_augments(frame_bgr, viewport, hud_anchor, active_hero_id=hero.id)
            item_slots, inv_rects = self._scan_items(frame_bgr, viewport, hud_anchor, active_hero_id=hero.id)
            summoner_slots = self._scan_summoners(frame_bgr, viewport, hud_anchor, active_hero_id=hero.id)
            status_slots = self._scan_status_buffs(frame_bgr, viewport, hud_anchor, active_hero=hero)
            ab_slots = (
                self._build_hero_slots(hero, viewport, hud_anchor, 1.0)
                + summoner_slots
                + augment_slots
                + status_slots
            )
            teammate_slots = self._scan_teammates(frame_bgr, viewport, exclude_hero_id=hero.id) if scan_topbar else []
            return AnchorSnapshot(
                viewport=viewport,
                active_hero=hero,
                active_hero_confidence=1.0,
                ability_slots=ab_slots,
                item_slots=item_slots,
                topbar_slots=teammate_slots,
                inventory_slot_rects=inv_rects,
                source="locked_hero",
                timestamp=now,
            )

        # 1 & 2. Match Bottom Circular Champion Portrait + 1-to-1 Ordered [Passive, Q, W, E, R] Skill Bar
        ab_rows_by_key: dict[str, list[int]] = {}
        for r_idx, k in enumerate(self.store.ability_index.keys):
            ab_rows_by_key.setdefault(k, []).append(r_idx)
        ab_mat = self.store.ability_index.matrix

        def _match_champion(anc: Optional[LoLBottomHudAnchor]) -> tuple[Optional[HeroInfo], float, float, float, float, bool]:
            port_scores: dict[int, float] = {}
            p_rect = get_lol_portrait_rect(viewport, hud_anchor=anc)
            p_step = max(2, int(round((anc.u if anc else 1.0) * 2.5)))
            for dy in (-p_step, 0, p_step):
                for dx in (-p_step, 0, p_step):
                    p_patch = self._crop_local(
                        frame_bgr, viewport, Rect(p_rect.x + dx, p_rect.y + dy, p_rect.w, p_rect.h)
                    )
                    if p_patch is None:
                        continue
                    for k, sc in self.store.hero_index.search(compute_ability_zncc_descriptor(p_patch), top_k=12):
                        hid = int(k)
                        if hid not in port_scores or sc > port_scores[hid]:
                            port_scores[hid] = float(sc)

            pass_rect = get_lol_passive_rect(viewport, hud_anchor=anc)
            qwer_rects = get_lol_ability_slot_rects(viewport, hud_anchor=anc)
            slot_rects_5 = [("被动", pass_rect)] + qwer_rects

            slot_vecs: list[Optional[np.ndarray]] = []
            if ab_mat is not None:
                for _, r in slot_rects_5:
                    patch = self._crop_local(frame_bgr, viewport, r)
                    if patch is not None:
                        slot_vecs.append(ab_mat @ compute_ability_zncc_descriptor(patch))
                    else:
                        slot_vecs.append(None)

            b_hero: Optional[HeroInfo] = None
            b_score = 0.0
            s_score = 0.0
            b_ab_sc = 0.0
            b_p_sc = 0.0
            for hid, hero in self.store.heroes.items():
                passive, qwer = _split_lol_abilities(hero)
                ordered_abs: list[Optional[AbilityInfo]] = [passive] + list(qwer)
                per_slot: list[float] = []
                for idx, ab in enumerate(ordered_abs):
                    if ab is None or idx >= len(slot_vecs) or slot_vecs[idx] is None:
                        continue
                    rows = ab_rows_by_key.get(f"{hid}:{ab.internal_name}")
                    if not rows:
                        continue
                    per_slot.append(max(float(slot_vecs[idx][r]) for r in rows))
                ab_sc = 0.0
                if per_slot:
                    per_slot.sort(reverse=True)
                    # Top-3 mean tolerates 1-2 skills on CD or active card-swap icons!
                    ab_sc = float(np.mean(per_slot[: min(3, len(per_slot))]))

                p_sc = port_scores.get(hid, 0.0)
                total = 1.00 * ab_sc + 0.65 * p_sc
                if total > b_score:
                    s_score = b_score
                    b_score = total
                    b_hero = hero
                    b_ab_sc = ab_sc
                    b_p_sc = p_sc
                elif total > s_score:
                    s_score = total

            mgn = b_score - s_score
            ok = (
                b_hero is not None
                and b_score >= 0.66
                and mgn >= 0.10
                and (
                    b_ab_sc >= 0.40
                    or (b_ab_sc >= 0.28 and b_p_sc >= 0.55)
                    or (b_ab_sc >= 0.24 and b_p_sc >= 0.65)
                )
            )
            return b_hero, b_score, s_score, b_ab_sc, b_p_sc, ok

        best_hero, best_score, second_score, best_ab_sc, best_p_sc, is_genuine_lol = _match_champion(hud_anchor)
        used_cached_rescue = False
        if (
            not is_genuine_lol
            and self._last_hud_anchor is not None
            and self._same_viewport(self._last_vp, viewport)
            and hud_anchor != self._last_hud_anchor
        ):
            # Never let a transient death-VFX/shield anchor miss discard a valid locked HUD anchor!
            c_hero, c_score, c_second, c_ab, c_p, c_ok = _match_champion(self._last_hud_anchor)
            if c_ok:
                hud_anchor = self._last_hud_anchor
                best_hero, best_score, second_score, best_ab_sc, best_p_sc, is_genuine_lol = (
                    c_hero,
                    c_score,
                    c_second,
                    c_ab,
                    c_p,
                    c_ok,
                )
                used_cached_rescue = True

        if not is_genuine_lol:
            # If we already confirmed a live LoL HUD on this viewport and the physical HP bar or minimap
            # bronze frame is STILL present (e.g. streamer opened Shop 'P' or Scoreboard 'Tab' covering QWER!),
            # report temporary occlusion instead of dropping the match & flickering the boxes!
            if self._last_hud_anchor is not None and self._same_viewport(self._last_vp, viewport):
                if detected_anchor is not None or len(_detect_lol_teammates_via_minimap_border(frame_bgr, viewport)) == 4:
                    return AnchorSnapshot(viewport=viewport, timestamp=now, source="lol_hud_occluded")
            if detected_anchor is None:
                self._last_hud_anchor = None
                self._last_vp = None
                self._reset_augment_cache()
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        conf = min(0.99, best_score)
        # Only cache a freshly detected anchor once confirmed by a genuine champion match!
        if detected_anchor is not None and not used_cached_rescue and best_score >= 0.68:
            self._last_hud_anchor = hud_anchor
            self._last_vp = viewport
        if fast_probe:
            augment_slots = []
            item_slots, inv_rects = [], []
            summoner_slots = self._scan_summoners(frame_bgr, viewport, hud_anchor, active_hero_id=best_hero.id)
            status_slots = []
        else:
            augment_slots = self._scan_augments(frame_bgr, viewport, hud_anchor, active_hero_id=best_hero.id)
            item_slots, inv_rects = self._scan_items(frame_bgr, viewport, hud_anchor, active_hero_id=best_hero.id)
            summoner_slots = self._scan_summoners(frame_bgr, viewport, hud_anchor, active_hero_id=best_hero.id)
            status_slots = self._scan_status_buffs(frame_bgr, viewport, hud_anchor, active_hero=best_hero)
        ab_slots = (
            self._build_hero_slots(best_hero, viewport, hud_anchor, conf)
            + summoner_slots
            + augment_slots
            + status_slots
        )
        src = "LOL血条精校+技能栏" if hud_anchor is not None else "LOL坐标+技能栏"
        if augment_slots:
            src = f"{src}+海克斯{len(augment_slots)}"
        if status_slots:
            src = f"{src}+状态{len(status_slots)}"

        teammate_slots = (
            self._scan_teammates(
                frame_bgr,
                viewport,
                exclude_hero_id=best_hero.id if best_hero else None,
            )
            if scan_topbar
            else []
        )

        return AnchorSnapshot(
            viewport=viewport,
            active_hero=best_hero,
            active_hero_confidence=round(min(0.99, best_score), 3),
            ability_slots=ab_slots,
            item_slots=item_slots,
            topbar_slots=teammate_slots,
            inventory_slot_rects=inv_rects,
            source=src,
            timestamp=now,
        )

    def _build_hero_slots(
        self,
        hero: HeroInfo,
        viewport: Rect,
        hud_anchor: Optional[LoLBottomHudAnchor],
        conf: float,
    ) -> list[AnchoredSlot]:
        slots: list[AnchoredSlot] = []
        passive, qwer = _split_lol_abilities(hero)
        # Champion Portrait hover -> Hero Overview card
        slots.append(
            AnchoredSlot(
                kind="hero",
                rect=get_lol_portrait_rect(viewport, hud_anchor=hud_anchor),
                label="英雄",
                confidence=conf,
                hero=hero,
            )
        )
        if passive is not None:
            slots.append(
                AnchoredSlot(
                    kind="ability",
                    rect=get_lol_passive_rect(viewport, hud_anchor=hud_anchor),
                    label="被动",
                    confidence=conf,
                    ability=passive,
                    hero=hero,
                )
            )
        for (lbl, rect), ab in zip(get_lol_ability_slot_rects(viewport, hud_anchor=hud_anchor), qwer):
            slots.append(
                AnchoredSlot(
                    kind="ability",
                    rect=rect,
                    label=lbl,
                    confidence=conf,
                    ability=ab,
                    hero=hero,
                )
            )
        return slots

    def match_roi_fallback(
        self,
        roi_bgr: np.ndarray,
        roi_rect: Rect,
        cursor_x: int,
        cursor_y: int,
        candidate_hero_ids: Optional[list[int]] = None,
        active_hero_id: Optional[int] = None,
        threshold: float = 0.56,
    ) -> Optional[HoverResult]:
        if self.store.ability_index.size == 0 or roi_bgr is None:
            return None
        rh, rw = roi_bgr.shape[:2]
        cx = cursor_x - roi_rect.x
        cy = cursor_y - roi_rect.y
        best_key, best_sc = "", 0.0
        for sz in (28, 36, 48, 60):
            half = sz // 2
            x1, y1 = max(0, cx - half), max(0, cy - half)
            x2, y2 = min(rw, cx + half), min(rh, cy + half)
            if x2 - x1 < 14 or y2 - y1 < 14:
                continue
            patch = roi_bgr[y1:y2, x1:x2]
            hits = self.store.ability_index.search(compute_ability_zncc_descriptor(patch), top_k=1)
            if hits and hits[0][1] > best_sc:
                best_key, best_sc = hits[0][0], float(hits[0][1])
        if best_sc < threshold or not best_key:
            return None
        ab = self.store.abilities_by_key.get(best_key)
        if ab is None:
            return None
        return HoverResult(
            kind="ability",
            confidence=best_sc,
            source="roi_fallback",
            anchor_rect=Rect(cursor_x - 20, cursor_y - 20, 40, 40),
            ability=ab,
            hero=self.store.heroes.get(ab.hero_id),
        )
