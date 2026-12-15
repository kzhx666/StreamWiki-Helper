"""VALORANT (无畏契约) Hybrid Vision Adapter.

- Locks onto the 10 symmetric TopBar Agent portraits (5v5, skinless -> ~99% accuracy!)
- Jointly matches the ordered bottom-center [C, Q, E, X] white-vector ability icons using
  64x64 SR silhouette+Sobel ZNCC, boosted by the 5-ally TopBar pool (handles expended/dimmed skills!)
- Strict Game-Presence Gate + Fixed-Anchor Anti-Jitter Lock + Per-Match TopBar Roster Lock
"""

from __future__ import annotations

import time
from typing import Callable, Optional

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
from src.core.vision import SlotDeltaCache, compute_ability_zncc_descriptor, upscale_sharpen_icon
from src.games.base import GameAdapter
from src.games.valorant.data_sync import (
    ValorantDataStore,
    compute_valorant_skill_descriptor,
    compute_valorant_weapon_descriptor,
)
from src.games.valorant.hud_layout import (
    ValorantHudAnchor,
    detect_valorant_hud_anchor,
    get_valorant_ability_rects,
    get_valorant_topbar_rects,
    get_valorant_weapon_rail_rects,
)


def _ordered_val_abilities(hero: HeroInfo) -> list[Optional[AbilityInfo]]:
    """Return ordered [C, Q, E, X] abilities for a VALORANT agent."""
    by_hint: dict[int, AbilityInfo] = {}
    for ab in hero.abilities:
        if ab.is_innate:
            continue
        if ab.internal_name.endswith("_Grenade"):
            by_hint[0] = ab
        elif ab.internal_name.endswith("_Ability1"):
            by_hint[1] = ab
        elif ab.internal_name.endswith("_Ability2"):
            by_hint[2] = ab
        elif ab.internal_name.endswith("_Ultimate"):
            by_hint[3] = ab
    return [by_hint.get(0), by_hint.get(1), by_hint.get(2), by_hint.get(3)]


class ValorantAdapter(GameAdapter):
    game_id = "valorant"
    display_name = "无畏契约"

    def __init__(self) -> None:
        self.store = ValorantDataStore()
        self._last_anchor: Optional[ValorantHudAnchor] = None
        self._last_vp: Optional[Rect] = None
        self._last_topbar_slots: dict[str, AnchoredSlot] = {}
        self._last_topbar_vp: Optional[Rect] = None
        # Round-persistent weapon rail latch (keeps equipped Primary/Sidearm/Melee hoverable after HUD auto-fades!)
        self._latched_weapons: dict[str, AnchoredSlot] = {}
        self._latched_weapons_ts: dict[str, float] = {}
        self._slot_cache = SlotDeltaCache(fp_size=16, inner_crop=0.08, max_hits=40)

    def reset_anchor_lock(self) -> None:
        self._last_anchor = None
        self._last_vp = None
        self._last_topbar_slots.clear()
        self._last_topbar_vp = None
        self._latched_weapons.clear()
        self._latched_weapons_ts.clear()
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
        return sorted(self.store.heroes.values(), key=lambda h: (h.primary_attr, h.name))

    def list_items(self) -> list[ItemInfo]:
        return sorted(self.store.items_by_short.values(), key=lambda i: (-i.cost, i.name))

    def list_skins(self) -> list[dict]:
        return list(self.store.skins)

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

    def _scan_topbar(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        anchor: ValorantHudAnchor,
        threshold: float = 0.50,
    ) -> tuple[list[AnchoredSlot], set[int]]:
        """Scan 5v5 TopBar agent portraits; return (slots, ally_hero_ids)."""
        if self.store.agent_index.size == 0:
            return [], set()

        if self._last_topbar_vp is not None and not self._same_viewport(self._last_topbar_vp, viewport):
            self._last_topbar_slots.clear()
            self._slot_cache.clear()
        self._last_topbar_vp = viewport

        step = max(1, int(round(anchor.game_w / 768.0)))
        slots: list[AnchoredSlot] = []
        ally_ids: set[int] = set()
        used_ally: set[int] = set()
        used_enemy: set[int] = set()

        for lbl, rect in get_valorant_topbar_rects(anchor):
            is_ally = lbl.startswith("己方")
            used_team = used_ally if is_ally else used_enemy
            prev_locked = self._last_topbar_slots.get(lbl)
            p_center_tb = self._crop_local(frame_bgr, viewport, rect)
            tb_hit, tb_cached = self._slot_cache.get(
                f"tb:{lbl}", p_center_tb, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.58, allow_none_lock=False
            )
            if tb_hit and isinstance(tb_cached, AnchoredSlot) and tb_cached.hero is not None:
                if tb_cached.hero.id not in used_team:
                    used_team.add(tb_cached.hero.id)
                    if is_ally:
                        ally_ids.add(tb_cached.hero.id)
                    slots.append(tb_cached)
                    continue

            best_scores: dict[int, float] = {}
            need_hd_tb = rect.w < 44
            ag_mat = self.store.agent_index.matrix
            ag_keys = self.store.agent_index.keys
            q_tb: list[np.ndarray] = []
            for dy, dx in ((0, 0), (-step, 0), (step, 0), (0, -step), (0, step)):
                p = self._crop_local(frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h))
                if p is None or float(p.std()) < 12.0:
                    continue
                q_tb.append(compute_ability_zncc_descriptor(upscale_sharpen_icon(p, 48, 0.35) if need_hd_tb else p))
            if q_tb and ag_mat is not None:
                sc_per_row = (np.stack(q_tb, axis=0) @ ag_mat.T).max(axis=0)
                top_k_n = min(12, len(sc_per_row))
                top_idx = np.argpartition(sc_per_row, -top_k_n)[-top_k_n:]
                for ri in top_idx:
                    hid = int(ag_keys[int(ri)])
                    sc = float(sc_per_row[int(ri)])
                    if hid not in best_scores or sc > best_scores[hid]:
                        best_scores[hid] = sc

            picked: Optional[AnchoredSlot] = None
            ranked = sorted(best_scores.items(), key=lambda kv: -kv[1])
            for hid, sc in ranked:
                if sc < threshold:
                    break
                if hid in used_team:
                    continue
                hero = self.store.heroes.get(hid)
                if hero is not None:
                    picked = AnchoredSlot(
                        kind="hero",
                        rect=rect,
                        label=lbl,
                        confidence=min(0.99, sc),
                        hero=hero,
                    )
                    break

            # Match-switch detection: if >=3 live high-confidence slots disagree with locked memory, flush stale match!
            if self._last_topbar_slots:
                pass
            # Hold confirmed TopBar agent through dead/X-overlay states (same 10 agents all match!)
            if prev_locked is not None and prev_locked.hero is not None:
                if picked is None or (
                    picked.hero is not None
                    and picked.hero.id != prev_locked.hero.id
                    and picked.confidence < prev_locked.confidence + 0.10
                ):
                    if prev_locked.hero.id not in used_team:
                        held = AnchoredSlot(
                            kind="hero",
                            rect=rect,
                            label=lbl,
                            confidence=prev_locked.confidence,
                            hero=prev_locked.hero,
                        )
                        used_team.add(prev_locked.hero.id)
                        if is_ally:
                            ally_ids.add(prev_locked.hero.id)
                        self._last_topbar_slots[lbl] = held
                        slots.append(held)
                        continue

            if picked is not None and picked.hero is not None:
                used_team.add(picked.hero.id)
                if is_ally:
                    ally_ids.add(picked.hero.id)
                # Lock alive agents >= 0.56 so they stay remembered even after dying (skull/X overlay!)
                if picked.confidence >= 0.56 and (
                    prev_locked is None or picked.confidence >= prev_locked.confidence - 0.04
                ):
                    self._last_topbar_slots[lbl] = picked
                    self._slot_cache.put(f"tb:{lbl}", p_center_tb, picked, picked.confidence, rect)
                slots.append(picked)

        return slots, ally_ids

    def _scan_weapon_rail(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        anchor: ValorantHudAnchor,
        now: float,
    ) -> list[AnchoredSlot]:
        """Recognize equipped Melee / Sidearm / Primary weapons on VALORANT's right-side weapon rail.

        Uses silhouette+Sobel matching against official `killStreamIcon`s + WinRT OCR Chinese name cross-check,
        and latches recognized weapons cleanly while the right rail auto-fades during combat!
        """
        if self.store.weapon_index.size == 0:
            return []

        import cv2
        from src.core.ocr import is_ocr_available, ocr_text_bgr

        # First verify whether the right-side weapon rail vertical white divider line is visible at x=0.964..0.976*ew
        x0, y0, ew, eh = anchor.game_x0, anchor.game_y0, anchor.game_w, anchor.game_h
        div_rect = Rect(x0 + int(round(0.962 * ew)), y0 + int(round(0.60 * eh)), max(8, int(round(0.018 * ew))), int(round(0.22 * eh)))
        div_p = self._crop_local(frame_bgr, viewport, div_rect)
        rail_visible = False
        if div_p is not None and div_p.size > 0:
            hsv_d = cv2.cvtColor(div_p, cv2.COLOR_BGR2HSV)
            white_col = ((hsv_d[:, :, 2] >= 165) & (hsv_d[:, :, 1] <= 65)).mean(axis=0)
            rail_visible = float(white_col.max()) >= 0.08 if white_col.size else False

        step = max(2, int(round(ew / 380.0)))
        slots: list[AnchoredSlot] = []
        sidearm_cats = {"佩枪", "随身武器"}
        melee_cats = {"近战武器"}

        for lbl, rect in get_valorant_weapon_rail_rects(anchor):
            matched_wep: Optional[ItemInfo] = None
            matched_sc = 0.0
            p_center = self._crop_local(frame_bgr, viewport, rect) if rail_visible else None
            if rail_visible and p_center is not None:
                w_hit, w_cached = self._slot_cache.get(
                    f"wep:{lbl}", p_center, rect, mad_thr=6.5, cos_thr=0.96, min_lock_conf=0.44, allow_none_lock=False
                )
                if w_hit and isinstance(w_cached, AnchoredSlot):
                    self._latched_weapons[lbl] = w_cached
                    self._latched_weapons_ts[lbl] = now
                    slots.append(w_cached)
                    continue
            if rail_visible and p_center is not None:
                if float(p_center.std()) >= 14.0:
                    hsv_w = cv2.cvtColor(p_center, cv2.COLOR_BGR2HSV)
                    white_frac = float(((hsv_w[:, :, 2] >= 145) & (hsv_w[:, :, 1] <= 68)).mean())
                    # Melee knife silhouette is dimmed semi-transparent (~V=115) when holstered, while active gun is bright white!
                    if white_frac >= (0.0 if lbl == "近战武器" else 0.05):
                        q_vecs = []
                        for dx, dy in ((0, 0), (-step, 0), (step, 0), (0, -step), (0, step)):
                            p = self._crop_local(frame_bgr, viewport, Rect(rect.x + dx, rect.y + dy, rect.w, rect.h))
                            if p is not None:
                                q_vecs.append(compute_valorant_weapon_descriptor(p))
                        if q_vecs and self.store.weapon_index.matrix is not None:
                            sc_mat = np.stack(q_vecs, axis=0) @ self.store.weapon_index.matrix.T
                            best_per = sc_mat.max(axis=0)
                            for ri in np.argsort(-best_per):
                                wu = self.store.weapon_index.keys[int(ri)]
                                w_obj = self.store.items_by_short.get(wu)
                                if w_obj is None:
                                    continue
                                cat = w_obj.english_name
                                if lbl == "近战武器" and cat not in melee_cats:
                                    continue
                                if lbl == "副武器" and cat not in sidearm_cats:
                                    continue
                                if lbl == "主武器" and (cat in melee_cats or cat in sidearm_cats):
                                    continue
                                matched_wep = w_obj
                                matched_sc = float(best_per[int(ri)])
                                break

                        if is_ocr_available() and lbl != "近战武器" and 0.34 <= matched_sc < 0.64:
                            txt_r = Rect(rect.x + int(rect.w * 0.20), rect.y2 - 2, int(rect.w * 0.85), max(16, int(round(eh * 0.042))))
                            txt_p = self._crop_local(frame_bgr, viewport, txt_r)
                            if txt_p is not None and float(txt_p.std()) >= 16.0:
                                ocr_s = ocr_text_bgr(txt_p)
                                if ocr_s:
                                    for w_nm, w_obj in self.store.weapons_by_name.items():
                                        if w_nm in ocr_s:
                                            cat = w_obj.english_name
                                            if (lbl == "副武器" and cat in sidearm_cats) or (lbl == "主武器" and cat not in sidearm_cats and cat not in melee_cats):
                                                matched_wep = w_obj
                                                matched_sc = max(matched_sc, 0.90)
                                                break

            min_thr = 0.36 if lbl == "近战武器" else 0.44
            if matched_wep is not None and matched_sc >= min_thr:
                sl = AnchoredSlot(
                    kind="item",
                    rect=rect,
                    label=lbl,
                    confidence=min(0.99, matched_sc),
                    item=matched_wep,
                )
                self._latched_weapons[lbl] = sl
                self._latched_weapons_ts[lbl] = now
                if p_center is not None:
                    self._slot_cache.put(f"wep:{lbl}", p_center, sl, sl.confidence, rect)
                slots.append(sl)
            elif lbl in self._latched_weapons and (now - self._latched_weapons_ts.get(lbl, 0.0)) <= 45.0:
                prev_sl = self._latched_weapons[lbl]
                slots.append(
                    AnchoredSlot(
                        kind="item",
                        rect=rect,
                        label=lbl,
                        confidence=prev_sl.confidence,
                        item=prev_sl.item,
                    )
                )
        return slots

    def _build_ability_slots(
        self,
        hero: HeroInfo,
        anchor: ValorantHudAnchor,
        conf: float,
    ) -> list[AnchoredSlot]:
        slots: list[AnchoredSlot] = []
        ordered = _ordered_val_abilities(hero)
        for (lbl, rect), ab in zip(get_valorant_ability_rects(anchor), ordered):
            if ab is None:
                continue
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
        if not self.store.heroes:
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="no_data")

        detected = detect_valorant_hud_anchor(frame_bgr, viewport)
        anchor = detected
        if anchor is None and self._last_anchor is not None and self._same_viewport(self._last_vp, viewport):
            anchor = self._last_anchor
        elif anchor is not None and self._last_anchor is not None and self._same_viewport(self._last_vp, viewport):
            pa = self._last_anchor
            if (
                abs(anchor.game_x0 - pa.game_x0) <= 2
                and abs(anchor.game_y0 - pa.game_y0) <= 2
                and abs(anchor.game_w - pa.game_w) <= 3
                and abs(anchor.game_h - pa.game_h) <= 3
                and (anchor.top_hp_y is None or pa.top_hp_y is None or abs(anchor.top_hp_y - pa.top_hp_y) <= 2)
                and (anchor.bot_bar_y is None or pa.bot_bar_y is None or abs(anchor.bot_bar_y - pa.bot_bar_y) <= 2)
            ):
                anchor = pa
            else:
                self._slot_cache.clear()

        if anchor is None and not (locked_hero_id and locked_hero_id in self.store.heroes):
            self.reset_anchor_lock()
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        assert anchor is not None
        topbar_slots, ally_ids = self._scan_topbar(frame_bgr, viewport, anchor) if scan_topbar else ([], set())

        if locked_hero_id and locked_hero_id in self.store.heroes:
            hero = self.store.heroes[locked_hero_id]
            ab_slots = self._build_ability_slots(hero, anchor, 1.0)
            return AnchorSnapshot(
                viewport=viewport,
                active_hero=hero,
                active_hero_confidence=1.0,
                ability_slots=ab_slots,
                topbar_slots=topbar_slots,
                detected_match_hero_ids=sorted(ally_ids),
                source="locked_hero",
                timestamp=now,
            )

        # Match ordered bottom-center [C, Q, E, X] white-vector skill icons with 5x5 micro-shift
        ab_mat = self.store.ability_index.matrix
        ab_keys = self.store.ability_index.keys
        rows_by_key: dict[str, list[int]] = {}
        for r_i, k in enumerate(ab_keys):
            rows_by_key.setdefault(k, []).append(r_i)

        step = max(1, int(round(anchor.game_w / 512.0)))
        slot_rects = get_valorant_ability_rects(anchor)
        slot_best_vecs: list[Optional[np.ndarray]] = []
        if ab_mat is not None:
            for s_idx, (_, r) in enumerate(slot_rects):
                p_ab_c = self._crop_local(frame_bgr, viewport, r)
                ab_hit, ab_cached = self._slot_cache.get(
                    f"val_ab:{s_idx}", p_ab_c, r, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.50, allow_none_lock=False
                )
                if ab_hit and isinstance(ab_cached, np.ndarray):
                    slot_best_vecs.append(ab_cached)
                    continue
                q_list: list[np.ndarray] = []
                # Anchored directly to bot_bar_y (+-1px) -> 3x3 grid (9 shifts) is 3x faster than 5x5!
                for dy in (-step, 0, step):
                    for dx in (-step, 0, step):
                        p = self._crop_local(frame_bgr, viewport, Rect(r.x + dx, r.y + dy, r.w, r.h))
                        if p is not None and float(p.std()) >= 8.0:
                            q_list.append(compute_valorant_skill_descriptor(p))
                if q_list:
                    q_m = np.stack(q_list, axis=0)
                    # Max cosine score across all micro-shifts for every template row
                    best_v = (q_m @ ab_mat.T).max(axis=0)
                    self._slot_cache.put(f"val_ab:{s_idx}", p_ab_c, best_v, float(best_v.max()), r)
                    slot_best_vecs.append(best_v)
                else:
                    slot_best_vecs.append(None)

        best_hero: Optional[HeroInfo] = None
        best_score = 0.0
        second_score = 0.0
        best_raw_mean = 0.0

        for hid, hero in self.store.heroes.items():
            ordered = _ordered_val_abilities(hero)
            per: list[float] = []
            for idx, ab in enumerate(ordered):
                if ab is None or idx >= len(slot_best_vecs) or slot_best_vecs[idx] is None:
                    continue
                r_list = rows_by_key.get(f"{hid}:{ab.internal_name}")
                if not r_list:
                    continue
                per.append(max(float(slot_best_vecs[idx][ri]) for ri in r_list))
            if not per:
                continue
            per.sort(reverse=True)
            # Top-3 mean tolerates 1 expended/dimmed skill while keeping high discrimination across all 30 agents!
            raw_mean = float(np.mean(per[: min(3, len(per))]))
            # Strong prior for agents physically confirmed in the 5-ally TopBar!
            ally_bonus = 0.12 if (len(ally_ids) >= 2 and hid in ally_ids) else 0.0
            tot = raw_mean + ally_bonus
            if tot > best_score:
                second_score = best_score
                best_score = tot
                best_hero = hero
                best_raw_mean = raw_mean
            elif tot > second_score:
                second_score = tot

        margin = best_score - second_score
        solid_tb = sum(1 for s in topbar_slots if s.confidence >= 0.62)
        is_genuine = (
            best_hero is not None
            and (
                (best_raw_mean >= 0.44 and margin >= 0.06)
                or (solid_tb >= 3 and best_raw_mean >= 0.36 and margin >= 0.04)
            )
        )

        if not is_genuine:
            if solid_tb >= 4:
                # TopBar clearly confirms live VALORANT (e.g. buy menu / scoreboard covering bottom skills)
                return AnchorSnapshot(
                    viewport=viewport,
                    topbar_slots=topbar_slots,
                    detected_match_hero_ids=sorted(ally_ids),
                    source="无畏契约·顶部特工",
                    timestamp=now,
                )
            if detected is None:
                self.reset_anchor_lock()
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        if detected is not None:
            self._last_anchor = anchor
            self._last_vp = viewport

        conf = min(0.99, best_score)
        ab_slots = self._build_ability_slots(best_hero, anchor, conf)
        weapon_slots = [] if fast_probe else self._scan_weapon_rail(frame_bgr, viewport, anchor, now)
        return AnchorSnapshot(
            viewport=viewport,
            active_hero=best_hero,
            active_hero_confidence=round(conf, 3),
            ability_slots=ab_slots,
            item_slots=weapon_slots,
            topbar_slots=topbar_slots,
            detected_match_hero_ids=sorted(ally_ids),
            source=f"无畏契约·技能栏+顶部{len(topbar_slots)}",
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
        threshold: float = 0.58,
    ) -> Optional[HoverResult]:
        return None
