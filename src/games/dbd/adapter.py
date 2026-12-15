"""Dead by Daylight (黎明杀机) Hybrid Vision Adapter.

Recognizes:
1. Bottom-Right 4 Diamond Perks (逃生者 & 杀手 全部 339 个技能):
   Auto-scales to any HUD scale (70%..100%) + 16:9 / 16:10 screens;
   Color- & cooldown-invariant diamond-masked luminance silhouette ZNCC!
2. Bottom-Left Item & 2 Add-on Slots (左侧物品 + 配件):
   Silhouette ZNCC + DBD rarity border/glow color tie-breaker (普通/罕见/稀有/非常稀有/超稀有)!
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
from src.core.ocr import fuzzy_match_name, ocr_text_bgr
from src.core.vision import MaskedCooldownBank, SlotDeltaCache
from src.games.base import GameAdapter
from src.games.dbd.data_sync import (
    DbdDataStore,
    compute_dbd_addon_zncc,
    compute_dbd_item_zncc,
    compute_dbd_perk_zncc,
    compute_dbd_power_zncc,
    compute_dbd_survivor_zncc,
)
from src.games.dbd.hud_layout import (
    detect_dbd_perk_diamonds,
    detect_dbd_secondary_power_rect,
    get_dbd_left_item_rects,
    get_dbd_perk_rects,
    get_dbd_survivor_portrait_rects,
)


def _is_red_border_patch(patch_bgr: Optional[np.ndarray]) -> bool:
    """Detect DBD's unmistakable vivid neon-red Killer Power outer border frame.

    Guarantees a red-bordered Killer Power square is NEVER misidentified as a Survivor Med-Kit / Toolbox!
    """
    if patch_bgr is None or patch_bgr.size < 100:
        return False
    h, w = patch_bgr.shape[:2]
    if h < 18 or w < 18:
        return False
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    red = ((hsv[:, :, 0] <= 9) | (hsv[:, :, 0] >= 171)) & (hsv[:, :, 1] >= 165) & (hsv[:, :, 2] >= 120)
    b = max(3, int(round(min(h, w) * 0.14)))
    top_f = float(red[:b, :].any(axis=0).mean())
    bot_f = float(red[-b:, :].any(axis=0).mean())
    lef_f = float(red[:, :b].any(axis=1).mean())
    rig_f = float(red[:, -b:].any(axis=1).mean())
    sides_red = sum(1 for f in (top_f, bot_f, lef_f, rig_f) if f >= 0.28)
    return sides_red >= 3 and (top_f + bot_f + lef_f + rig_f) >= 1.35


def _classify_dbd_rarity(patch_bgr: np.ndarray) -> str:
    """Estimate DBD item/addon rarity from colored background/border glow.

    Supports BOTH DBD Patch 8.7+ (2025-2026: Common=Brown, Uncommon=GREEN, Rare=BLUE,
    VeryRare=Purple, Iridescent=Red) AND older pre-2025 streams (Uncommon=Yellow, Rare=Green)!
    """
    if patch_bgr is None or patch_bgr.size < 40:
        return ""
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    # Exclude pure white icon strokes (S < 35, V > 150) & pure black background (V < 30)
    col = (hsv[:, :, 1] >= 42) & (hsv[:, :, 2] >= 35)
    if float(col.mean()) < 0.08:
        return "common"
    h_med = float(np.median(hsv[:, :, 0][col]))
    if 120.0 <= h_med <= 165.0:
        return "veryrare"
    if h_med <= 10.0 or h_med >= 166.0:
        return "iridescent"
    if 42.0 <= h_med <= 88.0:
        return "green"  # Patch 8.7+: Uncommon=Green (pre-2025: Rare=Green)
    if 18.0 <= h_med <= 41.0:
        return "uncommon"  # Pre-2025 Yellow Uncommon
    if 90.0 <= h_med <= 119.0:
        return "rare"  # Patch 8.7+ Blue Rare
    return "common"


def _dbd_rarity_bonus(est_rar: str, item_rar: str, strong: bool = False) -> float:
    """Compute rarity compatibility bonus supporting Patch 8.7+ (Green=Uncommon, Blue=Rare) & pre-2025 streams."""
    if not est_rar or not item_rar:
        return 0.0
    if est_rar == "green":
        if item_rar == "uncommon":
            return 0.14 if strong else 0.06
        if item_rar == "rare":
            return 0.0  # Neutral for pre-2025 green-rare videos
        return -0.08 if strong else -0.03
    if item_rar == est_rar:
        return 0.15 if strong else 0.06
    return -0.08 if strong else 0.0


def _is_dbd_hook_or_dead_portrait(patch_bgr: np.ndarray) -> bool:
    """Return True if a Survivor HUD circle shows a Hooked (black+red hook), Dying (crawling), or Dead skull icon."""
    if patch_bgr is None or patch_bgr.size < 64:
        return False
    h, w = patch_bgr.shape[:2]
    inn = patch_bgr[int(h * 0.16) : int(h * 0.84), int(w * 0.16) : int(w * 0.84)]
    if inn.size < 25:
        return False
    hsv = cv2.cvtColor(inn, cv2.COLOR_BGR2HSV)
    dark_frac = float((hsv[:, :, 2] <= 45).mean())
    red_frac = float((((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168)) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 75)).mean())
    white_frac = float(((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 165)).mean())
    # Hooked or Dying icon: heavily black circular disk (>42% pitch black) with vivid red glow/hook/blood (>2.5%)
    # or stark white skull/crawling silhouette on black background!
    return (dark_frac >= 0.42 and red_frac >= 0.025) or (dark_frac >= 0.55 and white_frac >= 0.08)


def _ocr_dbd_survivor_name(tx_patch: np.ndarray) -> str:
    """Morphological Top-Hat wall-removal + 3x contrast-stretched OCR for low-contrast gray DBD Survivor names."""
    if tx_patch is None or tx_patch.size < 64:
        return ""
    hsv = cv2.cvtColor(tx_patch, cv2.COLOR_BGR2HSV)
    # Isolate low-saturation white/light-gray text strokes while rejecting colored background / blue debug text
    w_ch = np.clip(hsv[:, :, 2].astype(np.float32) - 1.2 * hsv[:, :, 1].astype(np.float32), 0.0, 255.0)
    k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bg = cv2.morphologyEx(w_ch.astype(np.uint8), cv2.MORPH_OPEN, k_bg).astype(np.float32)
    tophat = np.clip(w_ch - bg, 0.0, 255.0)
    p99 = max(28.0, float(np.percentile(tophat, 99.2)))
    norm = np.clip(tophat * (255.0 / p99), 0.0, 255.0).astype(np.uint8)
    big = cv2.resize(norm, (norm.shape[1] * 3, norm.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(big, (0, 0), 1.0)
    sharp = cv2.addWeighted(big, 1.5, blur, -0.5, 0)
    inv = 255 - sharp
    txt = ocr_text_bgr(cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR), lang_tag="zh-Hans-CN", upscale=1)
    if txt:
        return txt
    return ocr_text_bgr(tx_patch, lang_tag="zh-Hans-CN", upscale=2)


def _infer_addon_item_type(it: ItemInfo) -> str:
    """Infer compatible DBD Survivor item_type for an add-on from its Chinese/English name & description."""
    hay = f"{it.name} {it.english_name} {it.description}".lower()
    if any(k in hay for k in ("工具箱", "toolbox", "修理", "破坏", "套筒", "线轴", "新零件", "钢锯", "spring clamp", "scraps", "wire spool", "socket", "brand new part", "clean rag", "instructions", "protective gloves")):
        return "toolbox"
    if any(k in hay for k in ("手电筒", "flashlight", "电池", "灯泡", "镜片", "光束", "握把", "battery", "bulb", "lens", "filament", "optic", "grip")):
        return "flashlight"
    if any(k in hay for k in ("医疗", "治疗", "纱布", "绷带", "止血", "针剂", "缝合", "med-kit", "bandage", "gauze", "suture", "styptic", "syringe", "dressings", "sponge", "scissors", "tape", "rubber gloves")):
        return "medkit"
    if any(k in hay for k in ("地图", "map", "印章", "果冻", "玻璃珠", "丝线", "墨水", "stamp", "twine", "jelly", "bead", "cord")):
        return "map"
    if any(k in hay for k in ("钥匙", "key", "念珠", "戒指", "琥珀", "令牌", "beads", "ring", "amber", "token", "chain")):
        return "key"
    if any(k in hay for k in ("雾", "fog", "vial", "药瓶")):
        return "fog-vial"
    return ""


def _is_empty_dbd_slot(patch_bgr: np.ndarray, is_addon: bool = False) -> bool:
    if patch_bgr is None or patch_bgr.size < 36:
        return True
    h, w = patch_bgr.shape[:2]
    inn = patch_bgr[int(h * 0.14) : int(h * 0.86), int(w * 0.14) : int(w * 0.86)]
    if inn.size == 0:
        return True
    v = inn.max(axis=2)
    # DBD items/addons are bright white icons inside a dark square (high contrast + bright strokes > 140)
    hi_frac = float((v >= 135).mean())
    std_v = float(v.std())
    if is_addon:
        return hi_frac < 0.08 or std_v < 28.0
    return hi_frac < 0.06 or std_v < 24.0


class DbdAdapter(GameAdapter):
    """Vision adapter for 黎明杀机 (Dead by Daylight)."""

    game_id = "dbd"
    display_name = "黎明杀机 (DBD)"

    def __init__(self) -> None:
        self.store = DbdDataStore.get_shared()
        # Persistent viewport-scoped 4-diamond HUD anchor lock (0px shake during cooldowns/fog/exhaustion!)
        self._locked_anchor_vp: Optional[Rect] = None
        self._locked_anchor: Optional[DbdHudAnchor] = None
        self._pending_anchor: Optional[DbdHudAnchor] = None
        self._pending_anchor_streak: int = 0
        self._locked_left_rects: Optional[tuple[Rect, list[tuple[str, Rect]]]] = None
        self._locked_left_divider: Optional[tuple[int, int, int]] = None
        self._locked_left_has_divider: bool = False
        self._locked_left_has_red: bool = False
        self._locked_surv_rects: Optional[list[tuple[str, Rect]]] = None
        self._last_detected_role: str = "survivor"
        self._perk_cd_bank: Optional[MaskedCooldownBank] = None
        self._slot_cache = SlotDeltaCache(fp_size=16, inner_crop=0.10, max_hits=40)

    def _get_perk_cd_bank(self) -> MaskedCooldownBank:
        if self._perk_cd_bank is None:
            bank = MaskedCooldownBank(32, 32)
            bank.build_from_paths([(pid, ab.icon_path) for pid, ab in self.store.perks_by_id.items() if ab.icon_path])
            self._perk_cd_bank = bank
        return self._perk_cd_bank

    def reset_anchor_lock(self) -> None:
        self._locked_anchor_vp = None
        self._locked_anchor = None
        self._pending_anchor = None
        self._pending_anchor_streak = 0
        self._locked_left_rects = None
        self._locked_left_divider = None
        self._locked_left_has_divider = False
        self._locked_left_has_red = False
        self._locked_surv_rects = None
        self._last_detected_role = "survivor"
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

    def _resolve_locked_anchor(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
    ) -> tuple[Optional[DbdHudAnchor], Optional[DbdHudAnchor]]:
        """Return (active_locked_anchor, raw_frame_anchor) keeping DBD's 4 diamonds & left items 0px rock-steady."""
        if not self._same_vp_strict(self._locked_anchor_vp, viewport, tol=8):
            self.reset_anchor_lock()
            self._locked_anchor_vp = viewport

        raw_anc = detect_dbd_perk_diamonds(frame_bgr, viewport)
        if self._locked_anchor is None:
            if raw_anc is not None:
                self._locked_anchor = raw_anc
            return self._locked_anchor, raw_anc

        if raw_anc is None:
            # Cooldowns / dark fog / hit flash temporarily darkened diamonds -> KEEP frozen anchor!
            self._pending_anchor = None
            self._pending_anchor_streak = 0
            return self._locked_anchor, None

        cur = self._locked_anchor
        near_pos = (
            abs(raw_anc.top_cx - cur.top_cx) <= 3.0
            and abs(raw_anc.top_cy - cur.top_cy) <= 3.0
            and abs(raw_anc.step - cur.step) <= 1.5
        )
        if near_pos:
            # Upgrade lock ONCE if a cleaner frame sees strictly more physical diamonds (e.g. 3/4 -> 4/4!)
            if raw_anc.matched_diamonds > cur.matched_diamonds:
                self._locked_anchor = raw_anc
            self._pending_anchor = None
            self._pending_anchor_streak = 0
            return self._locked_anchor, raw_anc

        # Genuine HUD scale / position change (or settling after transition) -> 2 consecutive agreeing frames!
        if raw_anc.matched_diamonds >= 3:
            if (
                self._pending_anchor is not None
                and abs(self._pending_anchor.top_cx - raw_anc.top_cx) <= 5.0
                and abs(self._pending_anchor.top_cy - raw_anc.top_cy) <= 5.0
                and abs(self._pending_anchor.step - raw_anc.step) <= 2.0
            ):
                self._pending_anchor_streak += 1
            else:
                self._pending_anchor = raw_anc
                self._pending_anchor_streak = 1
            if self._pending_anchor_streak >= 2:
                self._locked_anchor = raw_anc
                self._pending_anchor = None
                self._pending_anchor_streak = 0
                self._slot_cache.clear()
        return self._locked_anchor, raw_anc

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
        return sorted(self.store.survivors_by_id.values(), key=lambda h: h.name)

    def list_perks(self) -> list[AbilityInfo]:
        return sorted(self.store.perks_by_id.values(), key=lambda a: (a.damage_type, a.name))

    def list_items(self) -> list[ItemInfo]:
        return sorted(self.store.items_by_short.values(), key=lambda i: i.name)

    def list_addons(self) -> list[ItemInfo]:
        return sorted(self.store.addons_by_short.values(), key=lambda i: i.name)

    def get_data_version(self) -> str:
        return self.store.patch

    def get_hero(self, hero_id: int) -> Optional[HeroInfo]:
        return self.store.survivors_by_id.get(hero_id)

    def _crop_local(self, frame_bgr: np.ndarray, viewport: Rect, rect: Rect) -> Optional[np.ndarray]:
        fh, fw = frame_bgr.shape[:2]
        x1 = max(0, rect.x - viewport.x)
        y1 = max(0, rect.y - viewport.y)
        x2 = min(fw, rect.x2 - viewport.x)
        y2 = min(fh, rect.y2 - viewport.y)
        if x2 - x1 < 12 or y2 - y1 < 12:
            return None
        return frame_bgr[y1:y2, x1:x2]

    def _scan_perks(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        perk_rects: list[tuple[str, Rect]],
        has_survivor_item: bool = False,
        has_killer_power: bool = False,
    ) -> list[AnchoredSlot]:
        """Scan all 4 bottom-right DBD Perks with strict Role Consistency (All Survivor OR All Killer!)."""
        if self.store.perk_index.size == 0:
            return []
        step = max(1, int(round(viewport.w / 768.0)))
        # Collect top survivor & killer candidates per slot independently
        slot_cands: list[tuple[str, Rect, dict[str, float]]] = []

        for label, rect in perk_rects:
            # Sample the full outer diamond rect (1.56 * step) 1:1 matching official DBD 96x96 transparent PNG framing!
            center = self._crop_local(frame_bgr, viewport, rect)
            if center is None or float(center.std()) < 16.0:
                slot_cands.append((label, rect, {}))
                continue

            p_hit, p_cached = self._slot_cache.get(
                f"perk:{label}", center, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.52, allow_none_lock=False
            )
            if p_hit and isinstance(p_cached, dict):
                slot_cands.append((label, rect, p_cached))
                continue

            cand: dict[str, float] = {}
            for s_pad in (0, max(2, int(round(rect.w * 0.06)))):
                for dy in (-2 * step, -step, 0, step, 2 * step):
                    for dx in (-2 * step, -step, 0, step, 2 * step):
                        sr = Rect(rect.x + dx - s_pad, rect.y + dy - s_pad, rect.w + 2 * s_pad, rect.h + 2 * s_pad)
                        patch = self._crop_local(frame_bgr, viewport, sr)
                        if patch is None:
                            continue
                        qv = compute_dbd_perk_zncc(patch, size=32)
                        for pid, sc in self.store.perk_index.search(qv, top_k=12):
                            pid_s = str(pid)
                            fsc = float(sc)
                            if pid_s not in cand or fsc > cand[pid_s]:
                                cand[pid_s] = fsc

            # Cooldown / radial dark clock-sweep rescue for Exhaustion / timer-occluded DBD perks!
            top_cur = max(cand.values()) if cand else 0.0
            if top_cur < 0.56:
                p_pad = max(2, step)
                padded_p = self._crop_local(
                    frame_bgr,
                    viewport,
                    Rect(rect.x - p_pad, rect.y - p_pad, rect.w + 2 * p_pad, rect.h + 2 * p_pad),
                )
                if padded_p is not None:
                    mk, msc, m2 = self._get_perk_cd_bank().match_padded(
                        padded_p,
                        p_pad,
                        mask_blue_sweep=False,
                        mask_dark_sweep=True,
                        diamond_mask=True,
                        use_gray_only=True,
                        min_visible=55,
                        min_grad_norm=75.0,
                    )
                    if mk and msc >= 0.46 and (msc - m2 >= 0.04 or msc >= 0.58):
                        if mk not in cand or msc > cand[mk]:
                            cand[mk] = msc
            if cand:
                top_c = max(cand.values())
                if top_c >= 0.52:
                    self._slot_cache.put(f"perk:{label}", center, cand, top_c, rect)
            slot_cands.append((label, rect, cand))

        def _pick_for_role(role: str) -> tuple[float, list[AnchoredSlot]]:
            used_pids: set[str] = set()
            picked: list[AnchoredSlot] = []
            total = 0.0
            for label, rect, cand in slot_cands:
                best_pid = ""
                best_sc = 0.0
                for pid_s, sc in cand.items():
                    if pid_s in used_pids:
                        continue
                    if self.store.perk_role_by_id.get(pid_s, "survivor") != role:
                        continue
                    if sc > best_sc:
                        best_pid, best_sc = pid_s, sc
                if best_pid and best_sc >= 0.42 and best_pid in self.store.perks_by_id:
                    used_pids.add(best_pid)
                    total += best_sc
                    picked.append(
                        AnchoredSlot(
                            kind="ability",
                            rect=rect,
                            label=label,
                            confidence=min(0.99, best_sc),
                            ability=self.store.perks_by_id[best_pid],
                            shape="diamond",
                        )
                    )
            return total, picked

        surv_tot, surv_slots = _pick_for_role("survivor")
        kill_tot, kill_slots = _pick_for_role("killer")
        if has_killer_power:
            # Red-bordered Killer Power on bottom-left HUD is a 100% deterministic Killer indicator!
            return kill_slots, "killer"
        if has_survivor_item:
            surv_tot += 0.18
        if surv_tot >= kill_tot:
            return surv_slots, "survivor"
        return kill_slots, "killer"

    def _match_left_item(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        rect: Rect,
        label: str,
        is_addon: bool = False,
        required_item_type: str = "",
        exclude_keys: Optional[set[str]] = None,
    ) -> Optional[AnchoredSlot]:
        idx = self.store.addon_index if is_addon else self.store.item_index
        obj_map = self.store.addons_by_short if is_addon else self.store.items_by_short
        rar_map = self.store.addon_rarity_by_short if is_addon else self.store.item_rarity_by_short
        if idx.size == 0:
            return None

        center = self._crop_local(frame_bgr, viewport, rect)
        if _is_empty_dbd_slot(center, is_addon=is_addon):
            return None

        est_rar = _classify_dbd_rarity(center)
        step = max(1, int(round(viewport.w / 640.0)))
        sz = 28 if is_addon else 32
        cand: dict[str, float] = {}
        shifts = (-2 * step, -step, 0, step, 2 * step)
        for dy in shifts:
            for dx in shifts:
                sr = Rect(rect.x + dx, rect.y + dy, rect.w, rect.h)
                patch = self._crop_local(frame_bgr, viewport, sr)
                if patch is None:
                    continue
                qv = compute_dbd_addon_zncc(patch, size=sz) if is_addon else compute_dbd_item_zncc(patch, size=sz)
                for key, sc in idx.search(qv, top_k=14 if is_addon else 8):
                    ks = str(key)
                    if exclude_keys and ks in exclude_keys:
                        continue
                    if is_addon and required_item_type:
                        it_c = obj_map.get(ks)
                        if it_c is not None:
                            ad_t = _infer_addon_item_type(it_c)
                            if ad_t and ad_t != required_item_type:
                                continue
                    fsc = float(sc)
                    if ks not in cand or fsc > cand[ks]:
                        cand[ks] = fsc

        if not cand:
            return None

        best_key = ""
        best_adj = 0.0
        for ks, raw_sc in cand.items():
            adj = raw_sc
            item_rar = rar_map.get(ks, "").lower().replace("-", "").replace("_", "")
            if item_rar == "event":
                # Slight tie-break against discontinued event reskins sharing identical base item silhouettes
                adj -= 0.045
            else:
                adj += _dbd_rarity_bonus(est_rar, item_rar, strong=False)
            if adj > best_adj:
                best_key, best_adj = ks, adj

        min_raw = 0.50 if is_addon else 0.44
        if not best_key or cand.get(best_key, 0.0) < min_raw:
            return None
        it = obj_map.get(best_key)
        if it is None:
            return None
        return AnchoredSlot(
            kind="item",
            rect=rect,
            label=label,
            confidence=min(0.99, best_adj),
            item=it,
        )

    def recognize_live_item_patch(
        self,
        padded_patch_bgr: np.ndarray,
        pad_px: int,
        slot_label: str,
        slot_rect: Rect,
        threshold: float = 0.44,
        preferred_short: Optional[str] = None,
    ) -> Optional[HoverResult]:
        if padded_patch_bgr is None:
            return None
        is_addon = slot_label.startswith("配件")
        if is_addon:
            idx = self.store.killer_addon_index if self._last_detected_role == "killer" else self.store.addon_index
        else:
            if self._last_detected_role == "killer":
                return None
            idx = self.store.item_index
        obj_map = self.store.addons_by_short if is_addon else self.store.items_by_short
        rar_map = self.store.addon_rarity_by_short if is_addon else self.store.item_rarity_by_short
        if idx.size == 0:
            return None
        ph, pw = padded_patch_bgr.shape[:2]
        bw, bh = pw - 2 * pad_px, ph - 2 * pad_px
        if bw < 12 or bh < 12:
            return None
        center = padded_patch_bgr[pad_px : pad_px + bh, pad_px : pad_px + bw]
        if (not is_addon) and _is_red_border_patch(padded_patch_bgr):
            # Red-bordered Killer Power square -> NEVER match Survivor Med-Kit / Toolbox!
            return None
        if _is_empty_dbd_slot(center, is_addon=is_addon):
            return None
        est_rar = _classify_dbd_rarity(center)
        sz = 28 if is_addon else 32
        cand: dict[str, float] = {}
        shifts = (-pad_px, 0, pad_px) if pad_px > 0 else (0,)
        for dy in shifts:
            for dx in shifts:
                y1, x1 = pad_px + dy, pad_px + dx
                if y1 < 0 or x1 < 0 or y1 + bh > ph or x1 + bw > pw:
                    continue
                sub = padded_patch_bgr[y1 : y1 + bh, x1 : x1 + bw]
                qv_live = compute_dbd_addon_zncc(sub, size=sz) if is_addon else compute_dbd_item_zncc(sub, size=sz)
                for key, sc in idx.search(qv_live, top_k=6):
                    ks = str(key)
                    if ks not in cand or float(sc) > cand[ks]:
                        cand[ks] = float(sc)
        if not cand:
            return None
        best_key, best_adj = max(
            (
                (ks, sc + _dbd_rarity_bonus(est_rar, rar_map.get(ks, "").lower().replace("-", "").replace("_", ""), strong=False))
                for ks, sc in cand.items()
            ),
            key=lambda kv: kv[1],
        )
        min_raw = 0.50 if is_addon else threshold
        if cand.get(best_key, 0.0) < min_raw:
            return None
        it = obj_map.get(best_key)
        if it is None:
            return None
        return HoverResult(
            kind="item",
            confidence=min(0.99, best_adj),
            source="item_slot",
            anchor_rect=slot_rect,
            item=it,
            slot_label=slot_label,
        )

    def _match_killer_power_scores(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        power_rect: Rect,
    ) -> dict[str, float]:
        """Match the giant red-bordered bottom-left Killer Power square against all 45 Killers' official icons."""
        idx = self.store.killer_power_index
        if idx.size == 0:
            return {}
        step = max(1, int(round(viewport.w / 640.0)))
        shifts = (-2 * step, -step, 0, step, 2 * step)
        scores: dict[str, float] = {}
        for trim in (0.06, 0.10):
            for dy in shifts:
                for dx in shifts:
                    sr = Rect(power_rect.x + dx, power_rect.y + dy, power_rect.w, power_rect.h)
                    patch = self._crop_local(frame_bgr, viewport, sr)
                    if patch is None or float(patch.std()) < 16.0:
                        continue
                    qv = compute_dbd_power_zncc(patch, size=32, border_trim=trim)
                    for kn, sc in idx.search(qv, top_k=10):
                        ks = str(kn)
                        fsc = float(sc)
                        if ks not in scores or fsc > scores[ks]:
                            scores[ks] = fsc
        return scores

    def _match_killer_addons(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        addon_rects: list[tuple[str, Rect]],
        power_rect: Rect,
    ) -> list[AnchoredSlot]:
        """Identify the Killer from the giant red Power icon (45 Killers) + lock the 2 tiny Add-ons to that 1 Killer (20 Add-ons!)."""
        power_scores = self._match_killer_power_scores(frame_bgr, viewport, power_rect)
        idx = self.store.killer_addon_index
        step = max(1, int(round(viewport.w / 640.0)))
        shifts = (-2 * step, -step, 0, step, 2 * step)
        slot_cands: list[tuple[str, Rect, dict[str, float], dict[str, float]]] = []

        if idx.size > 0 and addon_rects:
            for albl, arect in addon_rects:
                center = self._crop_local(frame_bgr, viewport, arect)
                if _is_empty_dbd_slot(center, is_addon=True):
                    slot_cands.append((albl, arect, {}, {}))
                    continue
                est_rar = _classify_dbd_rarity(center)
                raw_cand: dict[str, float] = {}
                for dy in shifts:
                    for dx in shifts:
                        sr = Rect(arect.x + dx, arect.y + dy, arect.w, arect.h)
                        patch = self._crop_local(frame_bgr, viewport, sr)
                        if patch is None:
                            continue
                        qv = compute_dbd_addon_zncc(patch, size=28)
                        # Retrieve deep top_k so even when restricted to the Power-identified Killer's 20 add-ons,
                        # every plausible candidate for that Killer is present!
                        for key, sc in idx.search(qv, top_k=220):
                            ks = str(key)
                            fsc = float(sc)
                            if ks not in raw_cand or fsc > raw_cand[ks]:
                                raw_cand[ks] = fsc
                adj_cand: dict[str, float] = {}
                for ks, raw_sc in raw_cand.items():
                    if raw_sc < 0.34:
                        continue
                    rar = self.store.addon_rarity_by_short.get(ks, "").lower().replace("-", "").replace("_", "")
                    bonus = _dbd_rarity_bonus(est_rar, rar, strong=True)
                    adj_cand[ks] = raw_sc + bonus
                slot_cands.append((albl, arect, adj_cand, raw_cand))

        # Jointly score every candidate Killer combining:
        #   1.85 * Giant Power Icon ZNCC (45 Killers, 3x larger & mouse-badge-masked!)
        # + Add-on 1 + Add-on 2 Same-Killer scores!
        killers_seen: set[str] = set(power_scores.keys())
        for _, _, cmap, _ in slot_cands:
            for ks in cmap:
                kn = self.store.addon_killer_by_short.get(ks, "")
                if kn:
                    killers_seen.add(kn)

        best_tot = 0.0
        best_killer = ""
        best_power_sc = 0.0
        best_picks: list[tuple[str, Rect, str, float]] = []
        for kn in killers_seen:
            p_sc = power_scores.get(kn, 0.0)
            # When the giant Power icon strongly confirms this Killer, allow slightly lower add-on threshold
            # (search space is narrowed 45x from 896 -> 20 add-ons, rescuing tiny 18px blurry stream icons!)
            min_ad_adj = 0.42 if p_sc >= 0.45 else 0.50
            min_ad_raw = 0.35 if p_sc >= 0.45 else 0.42
            used: set[str] = set()
            picks: list[tuple[str, Rect, str, float]] = []
            ad_tot = 0.0
            for albl, arect, cmap, rmap in slot_cands:
                b_ks, b_sc = "", 0.0
                for ks, sc in cmap.items():
                    if ks in used or self.store.addon_killer_by_short.get(ks, "") != kn:
                        continue
                    if rmap.get(ks, 0.0) < min_ad_raw:
                        continue
                    if sc > b_sc:
                        b_ks, b_sc = ks, sc
                if b_ks and b_sc >= min_ad_adj:
                    used.add(b_ks)
                    ad_tot += b_sc
                    picks.append((albl, arect, b_ks, b_sc))
            joint = (1.85 * p_sc) + ad_tot
            if (p_sc >= 0.44 or picks) and joint > best_tot:
                best_tot = joint
                best_killer = kn
                best_power_sc = p_sc
                best_picks = picks

        out: list[AnchoredSlot] = []
        if best_killer and (best_power_sc >= 0.44 or best_picks):
            from src.games.dbd.zh_names import KILLER_NAME_ZH, KILLER_POWER_ZH

            power_name = (
                self.store.power_name_by_killer.get(best_killer, "")
                or (self.store.addon_power_by_short.get(best_picks[0][2], "") if best_picks else "")
            )
            killer_zh = KILLER_NAME_ZH.get(best_killer, best_killer)
            power_zh = KILLER_POWER_ZH.get(power_name, power_name or killer_zh)
            p_title = power_zh
            p_en = f"{power_name} · {best_killer}" if (power_name and best_killer) else (power_name or best_killer)
            addon_names = [
                self.store.addons_by_short[ks].name
                for _, _, ks, _ in best_picks
                if ks in self.store.addons_by_short
            ]
            addon_summary = "、".join(addon_names)
            p_icon = self.store.power_icon_by_killer.get(best_killer, "")
            p_conf = max(best_power_sc, (sum(p[3] for p in best_picks) / len(best_picks)) if best_picks else 0.0)
            official_desc = self.store.power_desc_by_killer.get(best_killer, "").strip()
            if not official_desc:
                official_desc = (
                    f"杀手【{killer_zh}】专属力量：{p_title}"
                    + (f"（{power_name}）" if power_name and power_name != p_title else "")
                    + "。"
                )
            p_ability = AbilityInfo(
                id=499000,
                internal_name=f"killer_power_{best_killer}",
                name=p_title,
                hero_id=0,
                hero_name=f"杀手专属力量 · {killer_zh}" + (f" ({power_name})" if power_name and power_name != p_title else ""),
                description=official_desc,
                behavior=(f"已装配配件：{addon_summary}" if addon_summary else "杀手主动/被动专属力量"),
                damage_type="杀手专属力量",
                icon_path=p_icon,
            )
            out.append(
                AnchoredSlot(
                    kind="ability",
                    rect=power_rect,
                    label="杀手力量",
                    confidence=min(0.99, p_conf),
                    ability=p_ability,
                )
            )
            # Detect optional Killer Secondary Power immediately to the right of Main Power
            # (e.g. Michael Myers Slaughtering Strike, Dracula forms/Hellfire, Lich spells, Freddy snares, etc.)
            sec_slot = self._match_killer_secondary_power(
                frame_bgr=frame_bgr,
                viewport=viewport,
                power_rect=power_rect,
                killer_name=best_killer,
                killer_zh=killer_zh,
                main_power_zh=p_title,
                official_desc=official_desc,
                addon_summary=addon_summary,
            )
            if sec_slot is not None:
                out.append(sec_slot)
            for albl, arect, ks, sc in best_picks:
                it = self.store.addons_by_short.get(ks)
                if it is not None:
                    out.append(
                        AnchoredSlot(
                            kind="item",
                            rect=arect,
                            label=albl,
                            confidence=min(0.99, sc),
                            item=it,
                        )
                    )
        return out

    def _match_killer_secondary_power(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        power_rect: Rect,
        killer_name: str,
        killer_zh: str,
        main_power_zh: str,
        official_desc: str,
        addon_summary: str,
    ) -> Optional[AnchoredSlot]:
        """Detect & recognize an optional Killer Secondary Power box right next to the Main Power icon."""
        from pathlib import Path
        from src.games.dbd.zh_names import KILLER_SUBPOWER_INFO

        det = detect_dbd_secondary_power_rect(frame_bgr, viewport, power_rect)
        if det is None:
            return None
        sec_rect, has_red_border = det
        sec_patch = self._crop_local(frame_bgr, viewport, sec_rect)
        if sec_patch is None or float(sec_patch.std()) < 16.0:
            return None

        # Match the secondary power icon against all official power icons belonging to this Killer
        icon_paths = self.store.killer_power_icons.get(killer_name, [])
        step = max(1, int(round(viewport.w / 640.0)))
        shifts = (-step, 0, step)

        best_stem = ""
        best_icon_path = ""
        best_sc = 0.0
        if icon_paths:
            # Precompute query vectors across slight shifts & border trims
            qvecs: list[np.ndarray] = []
            for trim in (0.06, 0.11):
                for dy in shifts:
                    for dx in shifts:
                        sr = Rect(sec_rect.x + dx, sec_rect.y + dy, sec_rect.w, sec_rect.h)
                        p = self._crop_local(frame_bgr, viewport, sr)
                        if p is not None:
                            qvecs.append(compute_dbd_power_zncc(p, size=32, border_trim=trim))
            if qvecs:
                qmat = np.vstack(qvecs)
                for ip_str in icon_paths:
                    ip = Path(ip_str)
                    if not ip.is_absolute():
                        ip = self.store.icons_dir / "powers" / ip_str
                    if not ip.exists():
                        continue
                    try:
                        raw = cv2.imdecode(np.fromfile(str(ip), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                    except Exception:
                        continue
                    if raw is None or raw.size == 0:
                        continue
                    tv = compute_dbd_power_zncc(raw, size=32, border_trim=0.0)
                    sc = float((qmat @ tv).max())
                    if sc > best_sc:
                        best_sc = sc
                        best_stem = ip.stem
                        best_icon_path = str(ip)

        # Require strong visual match when there is no vivid red border (prevents map grass false positives!)
        if (not has_red_border) and best_sc < 0.50:
            return None
        if has_red_border and best_sc < 0.30 and not icon_paths:
            return None

        sub_info = KILLER_SUBPOWER_INFO.get(best_stem)
        if sub_info is not None:
            sec_title, sec_desc = sub_info
        else:
            sec_title = f"{main_power_zh}·副技能"
            sec_desc = official_desc or f"杀手【{killer_zh}】的主动副力量技能。"

        sec_ability = AbilityInfo(
            id=499001,
            internal_name=f"killer_subpower_{killer_name}_{best_stem or 'alt'}",
            name=sec_title,
            hero_id=0,
            hero_name=f"杀手副力量 · {killer_zh} ({main_power_zh})",
            description=sec_desc,
            behavior=(f"已装配配件：{addon_summary}" if addon_summary else "杀手主动副力量 / 切换技能"),
            damage_type="杀手副力量",
            icon_path=best_icon_path or self.store.power_icon_by_killer.get(killer_name, ""),
        )
        return AnchoredSlot(
            kind="ability",
            rect=sec_rect,
            label="杀手副力量",
            confidence=min(0.99, max(0.75 if has_red_border else 0.55, best_sc)),
            ability=sec_ability,
        )

    def _scan_survivor_portraits(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        surv_rects: list[tuple[str, Rect]],
    ) -> list[AnchoredSlot]:
        """Recognize the 4 left-side circular DBD Survivor portraits (oval RGB-ZNCC + Anonymous-Mode OCR assist!)."""
        if self.store.survivor_index.size == 0 or not surv_rects:
            return []

        step = max(1, int(round(viewport.w / 640.0)))
        shifts = (-2 * step, -step, 0, step, 2 * step)
        name_dict: dict[int, tuple[str, str]] = {}
        for sid, h in self.store.survivors_by_id.items():
            # Include official CN translation variant '劳拉·克罗夫特' alongside '劳拉·克劳馥'
            if h.english_name == "Lara Croft":
                name_dict[sid] = ("劳拉·克罗夫特", h.english_name)
            else:
                name_dict[sid] = (h.name, h.english_name)
        slots: list[AnchoredSlot] = []
        for lbl, rect in surv_rects:
            center = self._crop_local(frame_bgr, viewport, rect)
            if center is None or float(center.std()) < 14.0:
                continue
            s_hit, s_cached = self._slot_cache.get(
                f"surv:{lbl}", center, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.56, allow_none_lock=False
            )
            if s_hit and isinstance(s_cached, AnchoredSlot):
                slots.append(s_cached)
                continue
            is_hooked = _is_dbd_hook_or_dead_portrait(center)
            best_sid = 0
            best_sc = 0.0
            if not is_hooked:
                cand: dict[int, float] = {}
                for dy in shifts:
                    for dx in shifts:
                        sr = Rect(rect.x + dx, rect.y + dy, rect.w, rect.h)
                        patch = self._crop_local(frame_bgr, viewport, sr)
                        if patch is None:
                            continue
                        qv = compute_dbd_survivor_zncc(patch, size=28)
                        for sid_k, sc in self.store.survivor_index.search(qv, top_k=6):
                            sid = int(sid_k)
                            fsc = float(sc)
                            if sid not in cand or fsc > cand[sid]:
                                cand[sid] = fsc
                if cand:
                    best_sid, best_sc = max(cand.items(), key=lambda kv: kv[1])

            # Anonymous-Mode / Official Character Name Top-Hat OCR boost right beside the circular portrait!
            if is_hooked or best_sc < 0.86:
                tx_rect = Rect(
                    rect.x2 + max(4, int(round(rect.w * 0.25))),
                    rect.y + int(round(rect.h * 0.35)),
                    max(48, int(round(rect.w * 4.4))),
                    max(16, int(round(rect.h * 0.85))),
                )
                tx_patch = self._crop_local(frame_bgr, viewport, tx_rect)
                if tx_patch is not None:
                    raw_txt = _ocr_dbd_survivor_name(tx_patch)
                    if raw_txt:
                        m = fuzzy_match_name(raw_txt, name_dict, min_ratio=0.50)
                        if m is not None:
                            ocr_sid, ocr_r = int(m[0]), float(m[1])
                            ocr_sc = min(0.98, max(0.84, ocr_r * 0.96))
                            if ocr_sc > best_sc:
                                best_sid, best_sc = ocr_sid, ocr_sc

            if best_sid and best_sc >= 0.48 and best_sid in self.store.survivors_by_id:
                s_sl = AnchoredSlot(
                    kind="hero",
                    rect=rect,
                    label=lbl,
                    confidence=min(0.99, best_sc),
                    hero=self.store.survivors_by_id[best_sid],
                )
                if best_sc >= 0.56:
                    self._slot_cache.put(f"surv:{lbl}", center, s_sl, best_sc, rect)
                slots.append(s_sl)
        return slots

    def anchor_viewport(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        candidate_hero_ids: Optional[list[int]] = None,
        locked_hero_id: Optional[int] = None,
        scan_topbar: bool = True,
        prior_topbar_ids: Optional[list[int]] = None,
        locked_topbar_heroes: Optional[dict[str, int]] = None,
    ) -> AnchorSnapshot:
        now = time.monotonic()
        if not self.store.is_ready():
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="no_data")

        prev_anc = self._locked_anchor
        anchor, raw_anchor = self._resolve_locked_anchor(frame_bgr, viewport)
        if anchor != prev_anc:
            self._locked_left_rects = None
            self._locked_left_divider = None
            self._locked_left_has_divider = False
            self._locked_left_has_red = False
            self._locked_surv_rects = None

        perk_rects = get_dbd_perk_rects(viewport, anchor=anchor)
        if self._locked_left_rects is None or not self._locked_left_has_divider or (
            self._last_detected_role == "killer" and not self._locked_left_has_red
        ):
            from src.games.dbd.hud_layout import _detect_dbd_left_colored_boxes, _detect_dbd_left_divider_line

            div_res = _detect_dbd_left_divider_line(frame_bgr, viewport, anchor)
            has_div = div_res is not None
            has_col = (not has_div) and (_detect_dbd_left_colored_boxes(frame_bgr, viewport, anchor) is not None)
            cand_left = get_dbd_left_item_rects(viewport, anchor=anchor, frame_bgr=frame_bgr)
            cand_red = _is_red_border_patch(
                self._crop_local(
                    frame_bgr,
                    viewport,
                    Rect(cand_left[0].x - 4, cand_left[0].y - 4, cand_left[0].w + 8, cand_left[0].h + 8),
                )
            )
            if self._locked_left_rects is None or cand_red or (not self._locked_left_has_divider and (has_div or has_col)):
                self._locked_left_rects = cand_left
                if div_res is not None:
                    self._locked_left_divider = div_res
                self._locked_left_has_divider = has_div or has_col or cand_red
                if cand_red:
                    self._locked_left_has_red = True
        item_rect, addon_rects = self._locked_left_rects

        # Check for DBD's Killer Power FIRST — BOTH vivid red-bordered active powers AND dark-bordered
        # Killer Powers (e.g. Trapper Bear Trap, Wraith Bell, Huntress Hatchets when not glowing red)!
        power_probe = self._crop_local(
            frame_bgr,
            viewport,
            Rect(item_rect.x - 4, item_rect.y - 4, item_rect.w + 8, item_rect.h + 8),
        )
        is_red_power = _is_red_border_patch(power_probe)
        main_it = None if is_red_power else self._match_left_item(frame_bgr, viewport, item_rect, "物品", is_addon=False)
        is_killer_power_match = is_red_power
        if not is_killer_power_match and self.store.killer_power_index.size > 0:
            p_patch = self._crop_local(frame_bgr, viewport, item_rect)
            if p_patch is not None and float(p_patch.std()) >= 16.0:
                kp_hits = self.store.killer_power_index.search(
                    compute_dbd_power_zncc(p_patch, size=32, border_trim=0.06), top_k=1
                )
                kp_sc = float(kp_hits[0][1]) if kp_hits else 0.0
                surv_it_sc = float(main_it.confidence) if main_it is not None else 0.0
                if kp_sc >= 0.48 and kp_sc > surv_it_sc + 0.03:
                    is_killer_power_match = True
                    main_it = None
        is_strong_surv_item = (not is_killer_power_match) and (main_it is not None) and (main_it.confidence >= 0.72)
        perk_slots, detected_role = self._scan_perks(
            frame_bgr,
            viewport,
            perk_rects,
            has_survivor_item=is_strong_surv_item,
            has_killer_power=is_killer_power_match,
        )

        # Scan left-side 4 Survivors; if fewer than 2 matched on the locked rects, freshly re-detect rects once
        # so a foggy/loading frame-1 Survivor rect lock NEVER stays misaligned until fullscreen toggle!
        if self._locked_surv_rects is None and (raw_anchor is not None or self._locked_anchor is not None):
            self._locked_surv_rects = get_dbd_survivor_portrait_rects(
                viewport,
                anchor=anchor,
                left_item_rect=item_rect,
                divider=self._locked_left_divider,
                frame_bgr=frame_bgr,
            )
        surv_slots = (
            self._scan_survivor_portraits(frame_bgr, viewport, self._locked_surv_rects)
            if (scan_topbar and self._locked_surv_rects is not None)
            else []
        )
        if scan_topbar and len(surv_slots) < 2 and (raw_anchor is not None or self._locked_anchor is not None):
            fresh_surv_rects = get_dbd_survivor_portrait_rects(
                viewport,
                anchor=anchor,
                left_item_rect=item_rect,
                divider=self._locked_left_divider,
                frame_bgr=frame_bgr,
            )
            if fresh_surv_rects and fresh_surv_rects != self._locked_surv_rects:
                fresh_surv_slots = self._scan_survivor_portraits(frame_bgr, viewport, fresh_surv_rects)
                if len(fresh_surv_slots) > len(surv_slots):
                    self._locked_surv_rects = fresh_surv_rects
                    surv_slots = fresh_surv_slots

        # Strict Game-Presence Gate on initial detection (blocks non-DBD videos),
        # plus resilient multi-signal retention once locked (prevents weapon-swing / dark-frame blinking!)
        strong_perks = sum(1 for s in perk_slots if s.confidence >= 0.50)
        if self._locked_anchor is not None:
            is_dbd = (
                (raw_anchor is not None and raw_anchor.matched_diamonds >= 2)
                or (len(perk_slots) >= 2)
                or (strong_perks >= 1 and len(surv_slots) >= 1)
                or (len(surv_slots) >= 2)
                or is_killer_power_match
            )
        else:
            is_dbd = (
                (raw_anchor is not None and raw_anchor.matched_diamonds >= 3 and len(perk_slots) >= 2)
                or (raw_anchor is not None and strong_perks >= 2)
                or (strong_perks >= 3)
                or (anchor is not None and is_strong_surv_item and strong_perks >= 2)
            )
        if not is_dbd:
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        self._last_detected_role = detected_role
        item_slots: list[AnchoredSlot] = []
        inv_rects: list[tuple[str, Rect]] = [("物品", item_rect)] + addon_rects

        if detected_role == "killer":
            # Killer match: match Killer Add-ons & Killer Power (NEVER mis-match Survivor Bandages/Medkits!)
            item_slots = self._match_killer_addons(frame_bgr, viewport, addon_rects, item_rect)
        else:
            # Survivor match: if main item missed on locked left rects (e.g. HUD scale shift, depleted/dim item,
            # or newly picked-up chest item), freshly re-probe left rects & lower threshold for dim depleted items!
            if main_it is None:
                fresh_left = get_dbd_left_item_rects(viewport, anchor=anchor, frame_bgr=frame_bgr)
                if fresh_left[0] != item_rect:
                    cand_it = self._match_left_item(frame_bgr, viewport, fresh_left[0], "物品", is_addon=False)
                    if cand_it is not None:
                        item_rect, addon_rects = fresh_left
                        self._locked_left_rects = fresh_left
                        inv_rects = [("物品", item_rect)] + addon_rects
                        main_it = cand_it
            if main_it is None:
                # Try wider shift + softer threshold (0.36) for dim/depleted Survivor items
                pad_d = max(4, int(round(viewport.w / 320.0)))
                pr_d = Rect(item_rect.x - pad_d, item_rect.y - pad_d, item_rect.w + 2 * pad_d, item_rect.h + 2 * pad_d)
                p_d = self._crop_local(frame_bgr, viewport, pr_d)
                hr_d = self.recognize_live_item_patch(p_d, pad_d, "物品", item_rect, threshold=0.36) if p_d is not None else None
                if hr_d is not None and hr_d.item is not None:
                    main_it = AnchoredSlot(kind="item", rect=item_rect, label="物品", confidence=hr_d.confidence, item=hr_d.item)

            main_type = ""
            if main_it is not None:
                item_slots.append(main_it)
                main_type = self.store.item_type_by_short.get(main_it.item.short_name, "") if main_it.item else ""
            # ALWAYS scan the 2 Add-on slots even if the main item is briefly depleted/occluded!
            used_addons: set[str] = set()
            for albl, arect in addon_rects:
                ad_slot = self._match_left_item(
                    frame_bgr,
                    viewport,
                    arect,
                    albl,
                    is_addon=True,
                    required_item_type=main_type,
                    exclude_keys=used_addons,
                )
                if ad_slot is not None:
                    if ad_slot.item is not None:
                        used_addons.add(ad_slot.item.short_name)
                    item_slots.append(ad_slot)

        scale_pct = int(round((anchor.hud_scale if anchor else 1.0) * 100))
        role_tag = "杀手" if detected_role == "killer" else "逃生者"
        return AnchorSnapshot(
            viewport=viewport,
            active_hero=None,
            active_hero_confidence=1.0 if anchor is not None else 0.85,
            ability_slots=perk_slots,
            item_slots=item_slots,
            topbar_slots=surv_slots,
            inventory_slot_rects=inv_rects,
            detected_match_hero_ids=[],
            source=f"DBD·{role_tag} v{self.store.patch or '10.3'}|技能:{len(perk_slots)} 物品:{len(item_slots)} 人类:{len(surv_slots)} ({scale_pct}%)",
            timestamp=now,
        )

    def match_roi_fallback(
        self,
        roi_bgr: np.ndarray,
        candidate_hero_ids: Optional[list[int]] = None,
        threshold: float = 0.52,
    ) -> Optional[HoverResult]:
        return None
