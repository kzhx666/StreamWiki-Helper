"""Dota 2 Hybrid GameAdapter:
- TopBar 10-hero Face-Only RGB-ZNCC (trims team color bar & ult badges)
- Hero locking primarily via Bottom Hero Nameplate OCR + Big Portrait (no need to read CD/unlearned/Arcana skill icons!)
- Instant live single-slot item recognition on hover (< 2ms, always fresh even as items change)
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
from src.core.vision import (
    MaskedCooldownBank,
    SlotDeltaCache,
    compute_ability_zncc_descriptor,
    compute_hero_face_zncc,
    compute_item_zncc_descriptor,
)
from src.games.base import GameAdapter
from src.games.dota2.data_sync import Dota2DataStore
from src.games.dota2.hud_layout import (
    BottomHudAnchor,
    build_ability_slot_rects,
    detect_bottom_hud_anchor,
    get_aghanims_slot_rect,
    get_bottom_portrait_rect,
    get_hero_nameplate_rect,
    get_innate_slot_rect,
    get_inventory_slot_rects,
    get_talent_slot_rect,
    get_topbar_portrait_rects,
)


# Sub-abilities / stance replacements / souvenir pool items that REPLACE an existing slot
# rather than occupying a dedicated extra slot on the base Dota 2 HUD.
_REPLACEMENT_OR_SUB_ABILITIES: set[str] = {
    "tiny_toss_tree",
    "largo_song_fight_song",
    "largo_song_double_time",
    "largo_song_good_vibrations",
    "kez_falcon_rush",
    "kez_talon_toss",
    "kez_shodo_sai",
    "kez_ravens_veil",
    "ringmaster_funhouse_mirror",
    "ringmaster_strongman_tonic",
    "ringmaster_whoopee_cushion",
    "ringmaster_summon_unicycle",
    "bex_engorge",
}

# Heroes whose HUD is strictly fixed at 6 slots from level 1 (never 4 slots)
_FIXED_SIX_SLOT_HEROES: set[int] = {11, 69, 74, 91}  # Shadow Fiend, Doom, Invoker, Io


def _select_bar_abilities(hero: HeroInfo) -> tuple[Optional[AbilityInfo], list[AbilityInfo]]:
    """Split hero's abilities into (innate_ability, base_bar_abilities[4..6])."""
    innate: Optional[AbilityInfo] = None
    bar: list[AbilityInfo] = []
    extra: list[AbilityInfo] = []

    for ab in hero.abilities:
        if ab.is_innate and innate is None:
            innate = ab
            continue
        if ab.is_granted_by_scepter or ab.is_granted_by_shard or ab.internal_name in _REPLACEMENT_OR_SUB_ABILITIES:
            extra.append(ab)
            continue
        bar.append(ab)

    if len(bar) < 4 and extra:
        bar.extend(extra[: 4 - len(bar)])
    if len(bar) > 6:
        bar = bar[:6]
    return innate, bar


def _get_candidate_bar_layouts(hero: HeroInfo) -> tuple[Optional[AbilityInfo], list[list[AbilityInfo]]]:
    """Return (innate, [base_bar, base+shard_bar, base+scepter_bar, ...]) in exact Valve HUD order.

    Crucial for Dota 2 heroes that gain a 5th/6th ability slot mid-game from Aghanim's Shard
    or Scepter (e.g. Bristleback Hairball [Q,W,E,D,R], Tiny Tree Volley [Q,W,E,D,R]), as well as
    heroes with replacement/stance sub-abilities (Tiny Toss Tree, Kez Sai, Largo Songs, Ringmaster Souvenirs)
    so we NEVER draw a phantom 5th/6th box on a 4-slot HUD!
    """
    innate: Optional[AbilityInfo] = None
    non_innate: list[AbilityInfo] = []
    for ab in hero.abilities:
        if ab.is_innate and innate is None:
            innate = ab
            continue
        non_innate.append(ab)

    non_sub = [ab for ab in non_innate if ab.internal_name not in _REPLACEMENT_OR_SUB_ABILITIES]
    base: list[AbilityInfo] = [
        ab for ab in non_sub if not (ab.is_granted_by_scepter or ab.is_granted_by_shard)
    ]
    if len(base) < 4:
        for ab in non_innate:
            if ab not in base:
                base.append(ab)
                if len(base) >= 4:
                    break

    variants: list[list[AbilityInfo]] = []
    seen: set[tuple[str, ...]] = set()

    def _add(lst: list[AbilityInfo]) -> None:
        trimmed = lst[:6]
        if not trimmed:
            return
        sig = tuple(a.internal_name for a in trimmed)
        if sig not in seen:
            seen.add(sig)
            variants.append(trimmed)

    by_name = {ab.internal_name: ab for ab in hero.abilities}
    # Special case 1: Invoker (6-slot HUD: Q=Quas, W=Wex, E=Exort, D=dynamic, F=dynamic, R=Invoke).
    # Valve marks invoker_invoke as is_innate=True even though Invoke ALWAYS sits in Slot 6 (R)!
    if {"invoker_quas", "invoker_wex", "invoker_exort", "invoker_invoke"}.issubset(by_name.keys()):
        invoked_pool = [
            ab
            for ab in hero.abilities
            if ab.internal_name not in ("invoker_quas", "invoker_wex", "invoker_exort", "invoker_invoke")
            and not ab.is_innate
        ]
        d_def = invoked_pool[0] if len(invoked_pool) > 0 else by_name["invoker_quas"]
        f_def = invoked_pool[1] if len(invoked_pool) > 1 else d_def
        inv_bar = [
            by_name["invoker_quas"],
            by_name["invoker_wex"],
            by_name["invoker_exort"],
            d_def,
            f_def,
            by_name["invoker_invoke"],
        ]
        return innate, [inv_bar]

    # Special case 2: Doom (ALWAYS 6-slot HUD: Q=Devour, W=Scorched Earth, E=Infernal Blade,
    # D=Devoured Creep Skill 1, F=Devoured Creep Skill 2, R=Doom!)
    if {"doom_bringer_devour", "doom_bringer_scorched_earth", "doom_bringer_infernal_blade", "doom_bringer_doom"}.issubset(
        by_name.keys()
    ):
        empty_d = AbilityInfo(
            id=0,
            internal_name="doom_bringer_empty1",
            name="吞噬野怪技能槽 1",
            hero_id=hero.id,
            hero_name=hero.name,
            description="使用「吞噬」吃掉中立生物后，此处将自动获得并实时识别该野怪的第 1 个技能。",
        )
        empty_f = AbilityInfo(
            id=0,
            internal_name="doom_bringer_empty2",
            name="吞噬野怪技能槽 2",
            hero_id=hero.id,
            hero_name=hero.name,
            description="使用「吞噬」吃掉中立生物后，此处将自动获得并实时识别该野怪的第 2 个技能。",
        )
        doom_bar = [
            by_name["doom_bringer_devour"],
            by_name["doom_bringer_scorched_earth"],
            by_name["doom_bringer_infernal_blade"],
            empty_d,
            empty_f,
            by_name["doom_bringer_doom"],
        ]
        return innate, [doom_bar]

    # Special case 3: Rubick (5-slot base or 6-slot with Aghanim's Scepter: Q, W, E, D=[Stolen 1], (F=[Stolen 2]), R=Spell Steal)
    if {"rubick_telekinesis", "rubick_fade_bolt", "rubick_arcane_supremacy", "rubick_spell_steal"}.issubset(
        by_name.keys()
    ):
        st1 = AbilityInfo(
            id=0,
            internal_name="rubick_empty1",
            name="窃取技能槽 1",
            hero_id=hero.id,
            hero_name=hero.name,
            description="使用「技能窃取」后，此处将实时识别拉比克当前窃取的第 1 个敌方技能。",
        )
        st2 = AbilityInfo(
            id=0,
            internal_name="rubick_empty2",
            name="窃取技能槽 2（阿哈利姆神杖）",
            hero_id=hero.id,
            hero_name=hero.name,
            description="装备阿哈利姆神杖后可同时保留 2 个窃取技能，此处将实时识别第 2 个敌方技能。",
        )
        rub_5 = [
            by_name["rubick_telekinesis"],
            by_name["rubick_fade_bolt"],
            by_name["rubick_arcane_supremacy"],
            st1,
            by_name["rubick_spell_steal"],
        ]
        rub_6 = [
            by_name["rubick_telekinesis"],
            by_name["rubick_fade_bolt"],
            by_name["rubick_arcane_supremacy"],
            st1,
            st2,
            by_name["rubick_spell_steal"],
        ]
        return innate, [rub_5, rub_6]

    # Special case 4: Kez (Katana vs Sai stance on 4-slot or 5-slot HUD with Switch Discipline in D)
    if {"kez_echo_slash", "kez_grappling_claw", "kez_kazurai_katana", "kez_raptor_dance", "kez_falcon_rush"}.issubset(
        by_name.keys()
    ):
        kat4 = [
            by_name["kez_echo_slash"],
            by_name["kez_grappling_claw"],
            by_name["kez_kazurai_katana"],
            by_name["kez_raptor_dance"],
        ]
        sai4 = [
            by_name["kez_falcon_rush"],
            by_name.get("kez_talon_toss", kat4[1]),
            by_name.get("kez_shodo_sai", kat4[2]),
            by_name.get("kez_ravens_veil", kat4[3]),
        ]
        _add(kat4)
        _add(sai4)
        if innate is not None:
            _add(kat4[:3] + [innate, kat4[3]])
            _add(sai4[:3] + [innate, sai4[3]])
        return innate, variants

    # Special case 5: Ringmaster (4-slot without souvenir, 5-slot with Souvenir in D, 6-slot with Shard Spotlight)
    if {"ringmaster_tame_the_beasts", "ringmaster_the_box", "ringmaster_impalement", "ringmaster_wheel"}.issubset(
        by_name.keys()
    ):
        rm4 = [
            by_name["ringmaster_tame_the_beasts"],
            by_name["ringmaster_the_box"],
            by_name["ringmaster_impalement"],
            by_name["ringmaster_wheel"],
        ]
        souv = next(
            (by_name[k] for k in ("ringmaster_funhouse_mirror", "ringmaster_strongman_tonic", "ringmaster_whoopee_cushion", "ringmaster_summon_unicycle") if k in by_name),
            None,
        )
        spot = by_name.get("ringmaster_spotlight")
        _add(rm4)
        if souv is not None:
            _add(rm4[:3] + [souv, rm4[3]])
        if spot is not None:
            _add(rm4[:3] + [spot, rm4[3]])
        if souv is not None and spot is not None:
            _add(rm4[:3] + [spot, souv, rm4[3]])
        return innate, variants

    _add(base)
    has_shard = any(ab.is_granted_by_shard for ab in non_sub)
    has_scepter = any(ab.is_granted_by_scepter for ab in non_sub)
    if has_shard:
        _add([ab for ab in non_sub if not ab.is_granted_by_scepter])
    if has_scepter:
        _add([ab for ab in non_sub if not ab.is_granted_by_shard])
    if has_shard and has_scepter:
        _add(non_sub)
    # Optional sub-ability variant (e.g. Bex Engorge on 5-slot HUD)
    if "bex_engorge" in by_name and len(base) == 4:
        _add(base[:3] + [by_name["bex_engorge"], base[3]])
    # Some 7.36+ 6-slot heroes (e.g. Monkey King Mischief) ALSO display their innate inside the 6-slot bar
    if innate is not None and len(base) == 5:
        _add(base[:4] + [innate, base[4]])
    # Universal 4-slot safety layout for heroes with conditional/facet 5th skills (e.g. Jakiro, Troll, KotL):
    # if the live HUD physically has 4 slots (inferred_slots == 4), NEVER force 5 misaligned boxes!
    if len(base) >= 5 and hero.id not in _FIXED_SIX_SLOT_HEROES:
        _add(base[:3] + [base[-1]])

    return innate, variants


def _pick_layout_for_hero(
    hero: HeroInfo,
    target_slots: Optional[int] = None,
) -> tuple[Optional[AbilityInfo], list[AbilityInfo]]:
    """Select the hero's bar layout best matching the HP-bar-inferred slot count (4, 5, or 6)."""
    innate, variants = _get_candidate_bar_layouts(hero)
    if not variants:
        return innate, []
    if target_slots is None:
        return innate, variants[0]
    for v in variants:
        if len(v) == target_slots:
            return innate, v
    # Closest layout length (preferring base layout on ties)
    return innate, min(variants, key=lambda v: abs(len(v) - target_slots))


# Droppable / zero-cost items that CAN legally appear in main inventory slots (物品1..6 / 背包1..3)
SPECIAL_INVENTORY_ITEMS: set[str] = {
    "aegis",
    "cheese",
    "refresher_shard",
    "roshans_banner",
    "tpscroll",
    "famango",
    "great_famango",
    "greater_famango",
    "tango_single",
    "ward_dispenser",
    "ward_observer",
    "ward_sentry",
    "smoke_of_deceit",
    "dust",
    "gem",
    "rapier",
    "blood_grenade",
    "bottle",
    "magic_stick",
    "magic_wand",
    "aghanims_shard",
    "ultimate_scepter",
}


def _is_cooldown_item_patch(patch_bgr: np.ndarray) -> bool:
    """Detect whether an inventory item slot is currently on cooldown (desaturated/darkened or has white CD digits)."""
    if patch_bgr is None or patch_bgr.size == 0:
        return False
    h, w = patch_bgr.shape[:2]
    if h < 12 or w < 16:
        return False
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    # Exclude bottom-right charge badge (which may have bright green charge ring even on cooldown!)
    # and top-left hotkey badge
    body = hsv[int(h * 0.12) : int(h * 0.62), int(w * 0.12) : int(w * 0.62)]
    if body.size == 0:
        return False
    mean_sat = float(body[:, :, 1].mean())
    mean_val = float(body[:, :, 2].mean())
    if mean_sat < 55.0 and mean_val < 125.0:
        return True
    # Check for bright white cooldown digit pixels in the center
    center = hsv[int(h * 0.22) : int(h * 0.76), int(w * 0.22) : int(w * 0.76)]
    if center.size > 0:
        white_frac = float(((center[:, :, 2] > 160) & (center[:, :, 1] < 48)).mean())
        if white_frac >= 0.035 and mean_val < 118.0 and mean_sat < 105.0:
            return True
    return False


_NEU_SZ = 40
_NEU_YY, _NEU_XX = np.mgrid[0:_NEU_SZ, 0:_NEU_SZ]
_NEU_C = (_NEU_SZ - 1) / 2.0
_NEU_RR = np.sqrt((_NEU_XX - _NEU_C) ** 2 + (_NEU_YY - _NEU_C) ** 2)
_NEU_CIRC = _NEU_RR <= (_NEU_SZ * 0.42)
_NEU_ANG = (np.arctan2(_NEU_XX - _NEU_C, -(_NEU_YY - _NEU_C)) + 2.0 * np.pi) % (2.0 * np.pi)


def _is_empty_neutral_slot(patch_bgr: np.ndarray) -> bool:
    """Detect empty dark-gray circular Dota 2 Neutral slot (with faint chest silhouette)."""
    if patch_bgr is None or patch_bgr.size == 0:
        return True
    qr = cv2.resize(patch_bgr, (_NEU_SZ, _NEU_SZ), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(qr, cv2.COLOR_BGR2HSV)
    s_in = hsv[:, :, 1][_NEU_CIRC]
    v_in = hsv[:, :, 2][_NEU_CIRC]
    if s_in.size == 0:
        return True
    has_white_digit = int(((hsv[:, :, 2] > 152) & (hsv[:, :, 1] < 50) & (_NEU_RR < 14.5)).sum()) >= 5
    if has_white_digit:
        return False
    # Empty neutral slot is dark desaturated slate gray (mean_sat < 22, p95_val < 95)
    if float(s_in.mean()) < 22.0 and float(np.percentile(v_in, 95)) < 95.0:
        return True
    return float(v_in.std()) < 10.0


def _is_empty_item_slot(patch_bgr: np.ndarray) -> bool:
    """Detect flat dark-gray empty Dota 2 inventory/backpack slots.

    Measured on real Dota 2 HUDs:
      - Empty slots: inner std = 2.5 ~ 6.0 (uniform dark slate gray)
      - Equipped items (even grayed-out cooldown Blink Dagger / dark Magic Stick): inner std >= 28.0
    """
    if patch_bgr is None or patch_bgr.size == 0:
        return True
    h, w = patch_bgr.shape[:2]
    inner = patch_bgr[int(h * 0.18) : int(h * 0.82), int(w * 0.18) : int(w * 0.82)]
    if inner.size == 0:
        return True
    return float(inner.std()) < 14.0


class Dota2Adapter(GameAdapter):
    game_id = "dota2"
    display_name = "DOTA 2"

    def __init__(self) -> None:
        self.store = Dota2DataStore()
        self._last_hud_anchor: Optional[BottomHudAnchor] = None
        self._last_vp: Optional[Rect] = None
        self._hero_tpl_ref_id: int = 0
        self._hero_tpl_face: Optional[np.ndarray] = None
        self._hero_tpl_gray: Optional[np.ndarray] = None
        self._ab_tpl_ref_id: int = 0
        self._ab_tpl_gray: Optional[np.ndarray] = None
        self._item_cd_bank: Optional[MaskedCooldownBank] = None
        self._backpack_bank: Optional[tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        self._last_item_by_slot: dict[str, str] = {}
        self._hero_items_by_id: dict[int, dict[str, str]] = {}
        self._last_active_hero_id: Optional[int] = None
        self._last_item_vp: Optional[Rect] = None
        self._slot_cache = SlotDeltaCache(fp_size=16, inner_crop=0.10, max_hits=40)

    def _get_item_cd_bank(self) -> MaskedCooldownBank:
        if self._item_cd_bank is None:
            bank = MaskedCooldownBank(44, 32)
            bank.build_from_paths([(k, it.icon_path) for k, it in self.store.items_by_short.items() if it.icon_path])
            self._item_cd_bank = bank
        return self._item_cd_bank

    def _get_backpack_bank(self) -> Optional[tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Center-cropped (44x24) Gray + Sobel + RGB bank matching Dota 2's flat backpack slot geometry.

        Dota 2 Panorama renders backpack icons at full width (~27.5u) with a vertical center crop
        (y=14%..86% / 22%..78%) and desaturated grayscale tint. Matching against full 88x64 RGB icons
        severely stretches the icon vertically and biases grayscale items toward naturally gray items
        (e.g. Crystalys / Null Talisman).
        """
        if self._backpack_bank is not None:
            return self._backpack_bank
        bp_allowed = self._get_allowed_item_keys("背包1")
        keys: list[str] = []
        g_list: list[np.ndarray] = []
        gx_list: list[np.ndarray] = []
        gy_list: list[np.ndarray] = []
        rgb_list: list[np.ndarray] = []
        for short in sorted(bp_allowed):
            it = self.store.items_by_short.get(short)
            if it is None or not it.icon_path:
                continue
            raw = np.fromfile(str(it.icon_path), dtype=np.uint8)
            im = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size > 0 else None
            if im is None or im.shape[0] < 16 or im.shape[1] < 16:
                continue
            ih = im.shape[0]
            for y0f, y1f in ((0.14, 0.86), (0.22, 0.78)):
                sub = im[int(round(ih * y0f)) : int(round(ih * y1f)), :]
                sr = cv2.resize(sub, (44, 24), interpolation=cv2.INTER_AREA)
                g = cv2.cvtColor(sr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                keys.append(short)
                g_list.append(g)
                gx_list.append(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
                gy_list.append(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
                rgb_list.append(sr.astype(np.float32))
        if not keys:
            return None
        self._backpack_bank = (
            keys,
            np.stack(g_list, axis=0),
            np.stack(gx_list, axis=0),
            np.stack(gy_list, axis=0),
            np.stack(rgb_list, axis=0),
        )
        return self._backpack_bank

    def _match_backpack_item_patch(
        self,
        padded_patch_bgr: np.ndarray,
        pad_px: int,
        allowed_keys: Optional[set[str]] = None,
        preferred_short: Optional[str] = None,
    ) -> tuple[str, float, bool]:
        """Dedicated aspect-matched, grayscale/charge-immune matcher for Dota 2's 3 bottom backpack slots."""
        bank = self._get_backpack_bank()
        if bank is None:
            return "", 0.0, False
        keys, T_G, T_GX, T_GY, T_RGB = bank
        ph, pw = padded_patch_bgr.shape[:2]
        bw = pw - 2 * pad_px
        bh = ph - 2 * pad_px
        if bw < 10 or bh < 8:
            return "", 0.0, False

        center = padded_patch_bgr[pad_px : pad_px + bh, pad_px : pad_px + bw]
        hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
        bright = hsv[:, :, 2] >= 35
        mean_s = float(hsv[:, :, 1][bright].mean()) if bright.any() else 0.0
        is_gray = mean_s < 52.0

        # Auto-detect bright white charge digits in bottom-right corner (e.g. Bottle '3', Sentry '1')
        c44 = cv2.resize(center, (44, 24), interpolation=cv2.INTER_AREA)
        chsv = cv2.cvtColor(c44, cv2.COLOR_BGR2HSV)
        br_white = (chsv[9:, 27:, 2] >= 170) & (chsv[9:, 27:, 1] <= 68)
        has_charge = int(br_white.sum()) >= 4

        mask = np.ones((24, 44), dtype=bool)
        mask[:2, :] = False
        mask[-2:, :] = False
        mask[:, :2] = False
        mask[:, -2:] = False
        if has_charge:
            mask[8:, 28:] = False

        # Pre-slice template views once per slot
        if allowed_keys is not None:
            keep = np.array([k in allowed_keys for k in keys], dtype=bool)
            if not keep.any():
                return "", 0.0, is_gray
            sub_keys = [k for k, f in zip(keys, keep) if f]
            tg_m = T_G[keep][:, mask]
            te_m = np.concatenate([T_GX[keep][:, mask], T_GY[keep][:, mask]], axis=1)
            trgb_m = T_RGB[keep][:, mask, :].reshape(len(sub_keys), -1) if not is_gray else None
        else:
            sub_keys = keys
            tg_m = T_G[:, mask]
            te_m = np.concatenate([T_GX[:, mask], T_GY[:, mask]], axis=1)
            trgb_m = T_RGB[:, mask, :].reshape(len(sub_keys), -1) if not is_gray else None

        tg_m = tg_m - tg_m.mean(axis=1, keepdims=True)
        tg_norm = np.linalg.norm(tg_m, axis=1) + 1e-6
        te_norm = np.linalg.norm(te_m, axis=1) + 1e-6
        if trgb_m is not None:
            trgb_m = trgb_m - trgb_m.mean(axis=1, keepdims=True)
            trgb_norm = np.linalg.norm(trgb_m, axis=1) + 1e-6
        else:
            trgb_norm = None

        if pad_px >= 3:
            step = max(1, pad_px // 2)
            shifts = (-pad_px, -step, 0, step, pad_px)
        elif pad_px == 2:
            shifts = (-2, -1, 0, 1, 2)
        elif pad_px == 1:
            shifts = (-1, 0, 1)
        else:
            shifts = (0,)

        best_row = np.full(len(sub_keys), -1.0, dtype=np.float32)
        for dy in shifts:
            y1 = pad_px + dy
            if y1 < 0 or y1 + bh > ph:
                continue
            for dx in shifts:
                x1 = pad_px + dx
                if x1 < 0 or x1 + bw > pw:
                    continue
                sub = padded_patch_bgr[y1 : y1 + bh, x1 : x1 + bw]
                sr = cv2.resize(sub, (44, 24), interpolation=cv2.INTER_AREA)
                g = cv2.cvtColor(sr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                qgx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[mask]
                qgy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)[mask]
                qe = np.concatenate([qgx, qgy])
                qen = float(np.linalg.norm(qe))
                if qen < 1e-4:
                    continue
                qe /= qen
                se = (te_m @ qe) / te_norm

                if is_gray:
                    qg = g[mask]
                    qg = qg - float(qg.mean())
                    qgn = float(np.linalg.norm(qg))
                    if qgn < 1e-4:
                        continue
                    qg /= qgn
                    sg = (tg_m @ qg) / tg_norm
                    sc = 0.72 * sg + 0.28 * se
                else:
                    qc = sr[mask].astype(np.float32).ravel()
                    qc = qc - float(qc.mean())
                    qcn = float(np.linalg.norm(qc))
                    if qcn < 1e-4:
                        continue
                    qc /= qcn
                    s_rgb = (trgb_m @ qc) / trgb_norm
                    sc = 0.68 * s_rgb + 0.32 * se
                best_row = np.maximum(best_row, sc)

        per_item: dict[str, float] = {}
        for k, sc_val in zip(sub_keys, best_row.tolist()):
            if k not in per_item or sc_val > per_item[k]:
                per_item[k] = float(sc_val)
        if preferred_short and preferred_short in per_item and per_item[preferred_short] >= 0.50:
            per_item[preferred_short] += 0.05

        ranked = sorted(per_item.items(), key=lambda kv: -kv[1])
        if not ranked:
            return "", 0.0, is_gray
        top_k, top_sc = ranked[0]
        min_th = 0.52 if is_gray else 0.48
        if top_sc < min_th:
            return "", 0.0, is_gray
        return top_k, min(0.99, top_sc), is_gray

    def reset_anchor_lock(self) -> None:
        self._last_hud_anchor = None
        self._last_vp = None
        self._last_item_by_slot.clear()
        self._last_item_vp = None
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

    def list_heroes(self) -> list[HeroInfo]:
        return sorted(self.store.heroes.values(), key=lambda h: (h.name, h.id))

    def list_items(self) -> list[ItemInfo]:
        return sorted(self.store.items_by_short.values(), key=lambda i: (-i.cost, i.name))

    def list_neutral_abilities(self) -> list[AbilityInfo]:
        return sorted(self.store.neutral_abilities.values(), key=lambda a: a.name)

    def get_hero(self, hero_id: int) -> Optional[HeroInfo]:
        return self.store.heroes.get(hero_id)

    def get_custom_icon_counts(self) -> tuple[int, int, int]:
        return self.store.get_custom_icon_counts()

    def learn_custom_hero_portraits(self, pairs: list[tuple[int, np.ndarray]]) -> int:
        """Save user-corrected alive TopBar portraits into heroes_custom/ and refresh hero_index."""
        saved = 0
        for hid, crop in pairs:
            if self.store.save_custom_hero_portrait(hid, crop, rebuild=False):
                saved += 1
        if saved > 0:
            self.store.rebuild_hero_index_only()
        return saved

    def get_inventory_slots_for_viewport(self, viewport: Rect) -> list[tuple[str, Rect]]:
        return get_inventory_slot_rects(viewport)

    def _crop_local(self, frame_bgr: np.ndarray, viewport: Rect, rect: Rect) -> Optional[np.ndarray]:
        fh, fw = frame_bgr.shape[:2]
        x1 = max(0, rect.x - viewport.x)
        y1 = max(0, rect.y - viewport.y)
        x2 = min(fw, rect.x2 - viewport.x)
        y2 = min(fh, rect.y2 - viewport.y)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return frame_bgr[y1:y2, x1:x2]

    def _ensure_hero_face_views(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Lazily cache reshaped (N,15,30,3) BGR and (N,15,30) luminance views of hero_index.matrix."""
        mat = self.store.hero_index.matrix
        if mat is None or mat.ndim != 2 or mat.shape[1] != 1350:
            return None, None, None
        ref_id = id(mat)
        if ref_id != self._hero_tpl_ref_id or self._hero_tpl_face is None or self._hero_tpl_gray is None:
            t_face = mat.reshape(mat.shape[0], 15, 30, 3)
            t_gray = (
                0.114 * t_face[:, :, :, 0]
                + 0.587 * t_face[:, :, :, 1]
                + 0.299 * t_face[:, :, :, 2]
            ).astype(np.float32)
            self._hero_tpl_ref_id = ref_id
            self._hero_tpl_face = t_face
            self._hero_tpl_gray = t_gray
        return mat, self._hero_tpl_face, self._hero_tpl_gray

    def _ensure_ability_gray_matrix(self) -> Optional[np.ndarray]:
        """Lazily cache normalized (N, 576) luminance view of ability_index for OOM-blue / CD / dark skills."""
        mat = self.store.ability_index.matrix
        if mat is None or mat.ndim != 2 or mat.shape[1] != 1728:
            return None
        ref_id = id(mat)
        if ref_id != self._ab_tpl_ref_id or self._ab_tpl_gray is None:
            t_ab = mat.reshape(mat.shape[0], 24, 24, 3)
            tg = (
                0.114 * t_ab[:, :, :, 0]
                + 0.587 * t_ab[:, :, :, 1]
                + 0.299 * t_ab[:, :, :, 2]
            ).reshape(mat.shape[0], -1).astype(np.float32)
            tg = tg - tg.mean(axis=1, keepdims=True)
            tg = tg / (np.linalg.norm(tg, axis=1, keepdims=True) + 1e-6)
            self._ab_tpl_ref_id = ref_id
            self._ab_tpl_gray = tg
        return self._ab_tpl_gray

    def _search_hero_face_robust(
        self,
        patch_bgr: np.ndarray,
        top_k: int = 3,
        allowed_keys: Optional[set[str]] = None,
    ) -> list[tuple[str, float]]:
        """Danmaku-masked & killstreak-flame-invariant TopBar portrait search.

        - Clean portraits: runs standard Face-Only RGB-ZNCC at full speed (<0.05ms).
        - Danmaku-occluded portraits: detects sharp white danmaku strokes + dark outline, evaluates
          Masked ZNCC on unoccluded pixels + cleaner top/bottom half-band.
        - Killstreak-flaming portraits ('头像冒火'): detects golden burning rim, trims outer frame,
          and fuses Inner-Core RGB + Luminance Grayscale + Per-Channel ZNCC (immune to golden fire tint
          and bottom-left rising smoke washout).
        """
        M_tpl, T_face, T_gray = self._ensure_hero_face_views()
        if M_tpl is None or T_face is None or T_gray is None:
            return self.store.hero_index.search(
                compute_hero_face_zncc(patch_bgr), top_k=top_k, allowed_keys=allowed_keys
            )

        r36 = cv2.resize(patch_bgr, (36, 24), interpolation=cv2.INTER_AREA)
        face = r36[3:18, 3:33]  # (15, 30, 3)

        # 0) Standard RGB-ZNCC (primary)
        q0 = face.astype(np.float32).reshape(-1)
        q0 = q0 - float(q0.mean())
        q0 = q0 / (float(np.linalg.norm(q0)) + 1e-6)
        best_sc = M_tpl @ q0  # (N,)

        # Detect true sharp white danmaku text strokes (neutral white + high local contrast, NOT smooth pale faces)
        bf = face[:, :, 0].astype(np.int16)
        gf = face[:, :, 1].astype(np.int16)
        rf = face[:, :, 2].astype(np.int16)
        cmax = np.maximum(np.maximum(bf, gf), rf)
        cmin = np.minimum(np.minimum(bf, gf), rf)
        chroma = cmax - cmin
        k3 = np.ones((3, 3), np.uint8)
        v_u8 = cmax.astype(np.uint8)
        local_rng = cv2.dilate(v_u8, k3) - cv2.erode(v_u8, k3)
        dm_white = ((cmin >= 175) & (chroma <= 40) & (local_rng >= 90)) | ((cmin >= 222) & (chroma <= 28))
        dm_frac = float(dm_white.mean())

        # Detect golden killstreak flame border along outer left/right/bottom rim of 36x24 portrait
        hsv_full = cv2.cvtColor(r36, cv2.COLOR_BGR2HSV)
        rim_mask = np.zeros((24, 36), dtype=bool)
        rim_mask[3:22, :5] = True
        rim_mask[3:22, 31:] = True
        rim_mask[19:24, 4:32] = True
        h_r = hsv_full[:, :, 0][rim_mask]
        s_r = hsv_full[:, :, 1][rim_mask]
        v_r = hsv_full[:, :, 2][rim_mask]
        gold_rim_frac = float(((h_r >= 10) & (h_r <= 34) & (s_r >= 68) & (v_r >= 145)).mean())
        has_flame = gold_rim_frac >= 0.14

        # Detect dead monochrome grayscale portrait (low saturation across face core WITH real luminance contrast!)
        face_s = hsv_full[2:17, 3:33, 1]
        face_v = hsv_full[2:17, 3:33, 2]
        is_dead_gray = float(face_s.mean()) < 34.0 and float(face_v.std()) >= 12.0

        if float(best_sc.max()) < 0.72 and ((0.04 <= dm_frac <= 0.65) or has_flame or is_dead_gray):
            N = M_tpl.shape[0]
            face_f = face.astype(np.float32)

            def _masked_rgb(mask_2d: np.ndarray) -> np.ndarray:
                m3 = np.repeat(mask_2d.reshape(-1), 3)
                qs = face_f.reshape(-1)[m3]
                qs = qs - float(qs.mean())
                qs = qs / (float(np.linalg.norm(qs)) + 1e-6)
                Ts = M_tpl[:, m3]
                Ts = Ts - Ts.mean(axis=1, keepdims=True)
                Tn = np.linalg.norm(Ts, axis=1, keepdims=True) + 1e-6
                return (Ts / Tn) @ qs

            def _masked_gray_and_ch(mask_2d: np.ndarray) -> np.ndarray:
                mf = mask_2d.reshape(-1)
                qg = (
                    0.114 * face_f[:, :, 0] + 0.587 * face_f[:, :, 1] + 0.299 * face_f[:, :, 2]
                ).reshape(-1)[mf]
                qg = qg - float(qg.mean())
                qg = qg / (float(np.linalg.norm(qg)) + 1e-6)
                Tg = T_gray.reshape(N, -1)[:, mf]
                Tg = Tg - Tg.mean(axis=1, keepdims=True)
                Tgn = np.linalg.norm(Tg, axis=1, keepdims=True) + 1e-6
                sc_g = (Tg / Tgn) @ qg

                sc_c = np.zeros(N, dtype=np.float32)
                for c in range(3):
                    qc = face_f[:, :, c].reshape(-1)[mf]
                    qc = qc - float(qc.mean())
                    qcn = float(np.linalg.norm(qc)) + 1e-6
                    Tc = T_face[:, :, :, c].reshape(N, -1)[:, mf]
                    Tc = Tc - Tc.mean(axis=1, keepdims=True)
                    Tcn = np.linalg.norm(Tc, axis=1, keepdims=True) + 1e-6
                    sc_c += (Tc / Tcn) @ (qc / qcn)
                sc_c /= 3.0
                return 0.50 * sc_g + 0.50 * sc_c

            # 1) Danmaku-Masked ZNCC + Cleaner Horizontal Band Rescue
            if 0.04 <= dm_frac <= 0.65:
                dm_dil = cv2.dilate(dm_white.astype(np.uint8), k3, iterations=1).astype(bool)
                occ = dm_white | (dm_dil & (cmax < 75))
                valid = ~occ
                if float(valid.mean()) >= 0.35:
                    best_sc = np.maximum(best_sc, _masked_rgb(valid) * 0.96)
                top_dm = float(dm_white[:6, :].mean())
                bot_dm = float(dm_white[9:, :].mean())
                if top_dm >= 0.12 and bot_dm <= 0.10:
                    sub_v = valid.copy()
                    sub_v[:5, :] = False
                    if float(sub_v.mean()) >= 0.28:
                        best_sc = np.maximum(best_sc, _masked_rgb(sub_v) * 0.92)
                elif bot_dm >= 0.12 and top_dm <= 0.10:
                    sub_v = valid.copy()
                    sub_v[10:, :] = False
                    if float(sub_v.mean()) >= 0.28:
                        best_sc = np.maximum(best_sc, _masked_rgb(sub_v) * 0.92)

            # 2) Killstreak-Flame Inner-Core + Luminance/Per-Channel ZNCC
            if has_flame:
                inner = np.zeros((15, 30), dtype=bool)
                inner[0:13, 4:26] = True
                if 0.04 <= dm_frac <= 0.65:
                    inner &= ~dm_white
                if float(inner.mean()) >= 0.28:
                    sc_fl1 = 0.45 * _masked_rgb(inner) + 0.55 * _masked_gray_and_ch(inner)
                    best_sc = np.maximum(best_sc, sc_fl1 * 0.96)
                upper_in = np.zeros((15, 30), dtype=bool)
                upper_in[0:10, 5:25] = True
                if 0.04 <= dm_frac <= 0.65:
                    upper_in &= ~dm_white
                if float(upper_in.mean()) >= 0.24:
                    sc_fl2 = 0.35 * _masked_rgb(upper_in) + 0.65 * _masked_gray_and_ch(upper_in)
                    best_sc = np.maximum(best_sc, sc_fl2 * 0.92)

            # 3) Dead Monochrome Grayscale TopBar Portrait Rescue: compare pure luminance against T_gray
            #    (RGB-ZNCC collapses on vibrant templates when query is dead grayscale R==G==B!)
            if is_dead_gray:
                def _pure_gray(mask_2d: np.ndarray) -> np.ndarray:
                    mf = mask_2d.reshape(-1)
                    qg = (
                        0.114 * face_f[:, :, 0] + 0.587 * face_f[:, :, 1] + 0.299 * face_f[:, :, 2]
                    ).reshape(-1)[mf]
                    if float(qg.std()) < 10.0:
                        return np.zeros(N, dtype=np.float32)
                    qg = qg - float(qg.mean())
                    qg = qg / (float(np.linalg.norm(qg)) + 1e-6)
                    Tg = T_gray.reshape(N, -1)[:, mf]
                    Tg = Tg - Tg.mean(axis=1, keepdims=True)
                    Tgn = np.linalg.norm(Tg, axis=1, keepdims=True) + 1e-6
                    return (Tg / Tgn) @ qg

                full_m = np.ones((15, 30), dtype=bool)
                if 0.04 <= dm_frac <= 0.65:
                    full_m &= ~dm_white
                if float(full_m.mean()) >= 0.35:
                    best_sc = np.maximum(best_sc, _pure_gray(full_m) * 0.90)
                # Upper-75% face ignores respawn timer box / facet badge overlapping the bottom edge
                top_m = np.zeros((15, 30), dtype=bool)
                top_m[0:11, 2:28] = True
                if 0.04 <= dm_frac <= 0.65:
                    top_m &= ~dm_white
                if float(top_m.mean()) >= 0.28:
                    best_sc = np.maximum(best_sc, _pure_gray(top_m) * 0.86)

        keys = self.store.hero_index.keys
        best_per_key: dict[str, float] = {}
        for idx, score in enumerate(best_sc.tolist()):
            k = keys[idx]
            if allowed_keys is not None and k not in allowed_keys:
                continue
            prev = best_per_key.get(k)
            if prev is None or score > prev:
                best_per_key[k] = score
        ranked = sorted(best_per_key.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]

    def _scan_topbar(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        allowed_hero_ids: Optional[set[str]] = None,
        threshold: float = 0.58,
        hud_anchor: Optional[BottomHudAnchor] = None,
    ) -> tuple[list[AnchoredSlot], list[int]]:
        """Recognize alive & dead Top Bar hero portraits using Danmaku/Flame-Robust Face ZNCC + 5x3 shift.

        Alive portraits vote at full confidence (>= 0.58). Dead grayscale portraits (sat < 30) are still
        matched via cooldown/grayscale face descriptors at a stricter threshold (>= 0.62) with reduced vote
        weight (0.50x) so a hero who is ALREADY dead when tuning in still gets recognized immediately while
        alive votes always dominate once respawned!
        """
        slots: list[AnchoredSlot] = []
        found_ids: list[int] = []
        used_ids: set[int] = set()
        step = max(1, int(round(viewport.w / 1024.0)))

        for label, rect in get_topbar_portrait_rects(viewport, hud_anchor=hud_anchor):
            center_patch = self._crop_local(frame_bgr, viewport, rect)
            if center_patch is None:
                continue
            tb_hit, tb_cached = self._slot_cache.get(
                f"tb:{label}", center_patch, rect, mad_thr=5.5, cos_thr=0.968, min_lock_conf=0.60, allow_none_lock=False
            )
            if (
                tb_hit
                and isinstance(tb_cached, AnchoredSlot)
                and tb_cached.hero is not None
                and tb_cached.hero.id not in used_ids
                and (allowed_hero_ids is None or str(tb_cached.hero.id) in allowed_hero_ids)
            ):
                used_ids.add(tb_cached.hero.id)
                found_ids.append(tb_cached.hero.id)
                slots.append(tb_cached)
                continue
            # Check inner face saturation excluding neutral white danmaku pixels so white danmaku never
            # misclassifies an alive portrait as dead grayscale!
            ph, pw = center_patch.shape[:2]
            face_inner = center_patch[int(ph * 0.15) : int(ph * 0.78), int(pw * 0.12) : int(pw * 0.88)]
            is_dead_portrait = False
            if face_inner.size > 0:
                fhsv = cv2.cvtColor(face_inner, cv2.COLOR_BGR2HSV)
                non_white = ~((fhsv[:, :, 2] >= 200) & (fhsv[:, :, 1] <= 38))
                sat_vals = fhsv[:, :, 1][non_white] if non_white.any() else fhsv[:, :, 1]
                mean_sat = float(sat_vals.mean())
                is_dead_portrait = mean_sat < 30.0

            best_scores: dict[int, float] = {}
            for dy in (-step, 0, step):
                for dx in (-2 * step, -step, 0, step, 2 * step):
                    s_rect = Rect(rect.x + dx, rect.y + dy, rect.w, rect.h)
                    patch = self._crop_local(frame_bgr, viewport, s_rect)
                    if patch is None:
                        continue
                    vec = compute_hero_face_zncc(patch)
                    for key_str, sc in self.store.hero_index.search(
                        vec, top_k=3, allowed_keys=allowed_hero_ids
                    ):
                        hid = int(key_str)
                        if hid not in best_scores or sc > best_scores[hid]:
                            best_scores[hid] = float(sc)

            # Stage-2 Danmaku-Masked & Killstreak-Flame Rescue: triggered ONLY when standard ZNCC < 0.68
            # so clean slots keep 0ms overhead while danmaku/flaming portraits get full occlusion-immune rescue!
            if (not best_scores) or max(best_scores.values()) < 0.68:
                for dy in (-step, 0, step):
                    for dx in (-step, 0, step):
                        s_rect = Rect(rect.x + dx, rect.y + dy, rect.w, rect.h)
                        patch = self._crop_local(frame_bgr, viewport, s_rect)
                        if patch is None:
                            continue
                        for key_str, sc in self._search_hero_face_robust(
                            patch, top_k=3, allowed_keys=allowed_hero_ids
                        ):
                            hid = int(key_str)
                            if hid not in best_scores or sc > best_scores[hid]:
                                best_scores[hid] = float(sc)

            eff_th = max(threshold, 0.62) if is_dead_portrait else threshold
            ranked = sorted(best_scores.items(), key=lambda kv: -kv[1])
            for hid, score in ranked:
                if score < eff_th:
                    break
                if hid in used_ids:
                    continue
                hero = self.store.heroes.get(hid)
                if hero is not None:
                    used_ids.add(hid)
                    found_ids.append(hid)
                    eff_conf = max(0.52, score * 0.78) if is_dead_portrait else score
                    tb_sl = AnchoredSlot(
                        kind="hero",
                        rect=rect,
                        label=label,
                        confidence=eff_conf,
                        hero=hero,
                    )
                    if (not is_dead_portrait) and eff_conf >= 0.62:
                        self._slot_cache.put(f"tb:{label}", center_patch, tb_sl, eff_conf, rect)
                    slots.append(tb_sl)
                    break
        return slots, found_ids

    def _get_allowed_item_keys(self, slot_label: str) -> Optional[set[str]]:
        if slot_label == "中立":
            neutral_keys = {k for k, it in self.store.items_by_short.items() if 0 <= it.neutral_tier <= 5}
            return neutral_keys or None
        if slot_label == "回城":
            return {"tpscroll"}
        # Main inventory (物品1..6) & Backpack (背包1..3): exclude Neutral-only items & Neutral enchantments!
        buyable = {
            k
            for k, it in self.store.items_by_short.items()
            if it.neutral_tier < 0 and (it.cost > 0 or k in SPECIAL_INVENTORY_ITEMS)
        }
        return buyable or None

    def _match_cooldown_item_patch(
        self,
        padded_patch_bgr: np.ndarray,
        pad_px: int,
        allowed_keys: Optional[set[str]] = None,
        preferred_short: Optional[str] = None,
    ) -> tuple[str, float]:
        """Shadow/pie-sweep & white-digit immune cooldown item matcher (< 12ms vectorized)."""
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
        if bw < 10 or bh < 8:
            return "", 0.0

        # Filter candidate rows by allowed_keys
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
            s2 = pad_px
            shift_pairs = [
                (0, 0),
                (-s1, 0), (s1, 0), (0, -s1), (0, s1),
                (-s1, -s1), (s1, -s1), (-s1, s1), (s1, s1),
                (-s2, 0), (s2, 0), (0, -s2), (0, s2),
            ]
        elif pad_px == 1:
            shift_pairs = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        else:
            shift_pairs = [(0, 0)]
        kernel3 = np.ones((3, 3), dtype=np.uint8)

        for dy, dx in shift_pairs:
            y1 = pad_px + dy
            x1 = pad_px + dx
            if y1 < 0 or x1 < 0 or y1 + bh > ph or x1 + bw > pw:
                continue
            sub = padded_patch_bgr[y1 : y1 + bh, x1 : x1 + bw]
            qr = cv2.resize(sub, (44, 32), interpolation=cv2.INTER_AREA)
            qg = cv2.cvtColor(qr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            qgx = cv2.Sobel(qg, cv2.CV_32F, 1, 0, ksize=3)
            qgy = cv2.Sobel(qg, cv2.CV_32F, 0, 1, ksize=3)
            qhsv = cv2.cvtColor(qr, cv2.COLOR_BGR2HSV)

            # Mask out bright white cooldown digits + halo + bottom-right charge badge + top-left hotkey
            bad = (qhsv[:, :, 2] > 145) & (qhsv[:, :, 1] < 55)
            bad = cv2.dilate(bad.astype(np.uint8), kernel3) > 0
            bad[15:, 26:] = True
            bad[:7, :10] = True
            bad[0:2, :] = True
            bad[-2:, :] = True
            bad[:, 0:2] = True
            bad[:, -2:] = True
            vm = (~bad).ravel()
            if int(vm.sum()) < 220:
                continue

            qa = np.concatenate([qgx.ravel()[vm], qgy.ravel()[vm]])
            qa_n = float(np.linalg.norm(qa))
            if qa_n < 1e-4:
                continue
            qa /= qa_n

            TB = np.concatenate([T_GX[:, vm], T_GY[:, vm]], axis=1)
            tb_n = np.linalg.norm(TB, axis=1) + 1e-6
            s_edge = (TB @ qa) / tb_n

            # Residual hue-direction consistency (even desaturated CD icons preserve warm vs cool tint!)
            qf = qr.astype(np.float32)
            vb = (~bad) & (qg > 30)
            s_hue = np.zeros(len(sub_keys), dtype=np.float32)
            if int(vb.sum()) > 20:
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

        # Temporal continuity boost for the item previously seen off-cooldown in this exact hero slot!
        if preferred_short:
            for idx, k in enumerate(sub_keys):
                if k == preferred_short and best_by_row[idx] >= 0.24:
                    best_by_row[idx] += 0.14

        best_idx = int(np.argmax(best_by_row))
        if best_idx < 0 or best_by_row[best_idx] <= 0.0:
            return "", 0.0
        return sub_keys[best_idx], min(0.99, float(best_by_row[best_idx]))

    def _match_neutral_circular_patch(
        self,
        padded_patch_bgr: np.ndarray,
        pad_px: int,
        preferred_short: Optional[str] = None,
    ) -> tuple[str, float, bool]:
        """Circular + radial-cooldown-sweep-immune matcher dedicated to Dota 2's circular Neutral Item slot."""
        if (
            self.store.neutral_circ_rgb is None
            or self.store.neutral_circ_gx is None
            or self.store.neutral_circ_gy is None
            or not self.store.neutral_circ_keys
        ):
            return "", 0.0, False

        ph, pw = padded_patch_bgr.shape[:2]
        bw = pw - 2 * pad_px
        bh = ph - 2 * pad_px
        if bw < 10 or bh < 10:
            return "", 0.0, False

        center_patch = padded_patch_bgr[pad_px : pad_px + bh, pad_px : pad_px + bw]
        if _is_empty_neutral_slot(center_patch):
            return "", 0.0, False

        T_RGB = self.store.neutral_circ_rgb
        T_GX = self.store.neutral_circ_gx
        T_GY = self.store.neutral_circ_gy
        keys = self.store.neutral_circ_keys

        if pad_px >= 2:
            s1 = max(1, pad_px // 2)
            s2 = pad_px
            shifts = [
                (0, 0),
                (-s1, 0), (s1, 0), (0, -s1), (0, s1),
                (-s1, -s1), (s1, -s1), (-s1, s1), (s1, s1),
                (-s2, 0), (s2, 0), (0, -s2), (0, s2),
            ]
        elif pad_px == 1:
            shifts = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        else:
            shifts = [(0, 0)]

        kernel7 = np.ones((7, 7), dtype=np.uint8)
        best_by_row = np.full(len(keys), -1.0, dtype=np.float32)
        any_cd_sweep = False

        def _near_ray(ang_rad: float, px_tol: float = 2.5) -> np.ndarray:
            ux, uy = float(np.sin(ang_rad)), float(-np.cos(ang_rad))
            dx, dy = _NEU_XX - _NEU_C, _NEU_YY - _NEU_C
            proj = dx * ux + dy * uy
            perp = np.abs(dx * (-uy) + dy * ux)
            return (proj >= -1.0) & (perp <= px_tol)

        for dy, dx in shifts:
            y1 = pad_px + dy
            x1 = pad_px + dx
            if y1 < 0 or x1 < 0 or y1 + bh > ph or x1 + bw > pw:
                continue
            sub = padded_patch_bgr[y1 : y1 + bh, x1 : x1 + bw]
            qr = cv2.resize(sub, (_NEU_SZ, _NEU_SZ), interpolation=cv2.INTER_AREA)
            qhsv = cv2.cvtColor(qr, cv2.COLOR_BGR2HSV)
            qg = cv2.cvtColor(qr, cv2.COLOR_BGR2GRAY).astype(np.float32)

            med_g = float(np.median(qg[_NEU_CIRC]))
            white_digit = (qhsv[:, :, 2] > 148) & (qhsv[:, :, 1] < 55) & (_NEU_RR < 14.5)
            has_digit = int(white_digit.sum()) >= 5
            is_cd_mode = has_digit and med_g < 105.0

            restored = qr.astype(np.float32).copy()
            vm = _NEU_CIRC.copy()

            if is_cd_mode:
                digit_mask = cv2.dilate(white_digit.astype(np.uint8), kernel7) > 0
                vm = vm & (~digit_mask)
                ring = _NEU_CIRC & (_NEU_RR >= 5.5) & (~digit_mask)
                best_ratio = 1.0
                best_theta = 0.0
                if int(ring.sum()) > 70:
                    for deg in range(15, 346, 15):
                        th = float(np.deg2rad(deg))
                        sb = ring & (_NEU_ANG < th)
                        sd = ring & (_NEU_ANG >= th)
                        if int(sb.sum()) < 22 or int(sd.sum()) < 22:
                            continue
                        ratio = (float(qg[sb].mean()) + 5.0) / (float(qg[sd].mean()) + 5.0)
                        if ratio > best_ratio:
                            best_ratio = ratio
                            best_theta = th
                if best_ratio >= 1.35:
                    any_cd_sweep = True
                    gain = min(2.8, best_ratio)
                    dark_sec = _NEU_ANG >= best_theta
                    restored[dark_sec] = np.clip(restored[dark_sec] * gain, 0.0, 255.0)
                    vm = vm & (~(_near_ray(0.0, 2.5) | _near_ray(best_theta, 2.5)))
                else:
                    any_cd_sweep = True

            if int(vm.sum()) < 160:
                continue

            # 1. Masked Circular RGB-ZNCC
            qf = restored[vm]
            qf = qf - qf.mean()
            qn = float(np.linalg.norm(qf))
            if qn < 1e-4:
                continue
            qf_flat = qf.ravel() / qn
            tf_all = T_RGB[:, vm, :].reshape(len(keys), -1)
            tf_all = tf_all - tf_all.mean(axis=1, keepdims=True)
            s_rgb = (tf_all @ qf_flat) / (np.linalg.norm(tf_all, axis=1) + 1e-6)

            # 2. Masked Circular Sobel Gradients
            vm_flat = vm.ravel()
            rg = cv2.cvtColor(restored.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
            qgx = cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3).ravel()[vm_flat]
            qgy = cv2.Sobel(rg, cv2.CV_32F, 0, 1, ksize=3).ravel()[vm_flat]
            qa = np.concatenate([qgx, qgy])
            qan = float(np.linalg.norm(qa))
            if qan > 1e-4:
                qa /= qan
                tb = np.concatenate([T_GX[:, vm_flat], T_GY[:, vm_flat]], axis=1)
                s_edge = (tb @ qa) / (np.linalg.norm(tb, axis=1) + 1e-6)
            else:
                s_edge = np.zeros(len(keys), dtype=np.float32)

            sc = 0.60 * s_rgb + 0.40 * s_edge
            best_by_row = np.maximum(best_by_row, sc)

        # Collapse multiple variants (full/square/toggle states) per short_name
        per_item: dict[str, float] = {}
        for k, sc_val in zip(keys, best_by_row.tolist()):
            if k not in per_item or sc_val > per_item[k]:
                per_item[k] = float(sc_val)
        if preferred_short and preferred_short in per_item and per_item[preferred_short] >= 0.30:
            per_item[preferred_short] += 0.12

        ranked = sorted(per_item.items(), key=lambda kv: -kv[1])
        if not ranked:
            return "", 0.0, any_cd_sweep
        top_k, top_sc = ranked[0]
        second_sc = ranked[1][1] if len(ranked) > 1 else 0.0
        # Require clean margin when matching darkened cooldown neutral items to prevent false positives
        min_th = 0.42 if any_cd_sweep else 0.48
        if top_sc < min_th:
            return "", 0.0, any_cd_sweep
        if any_cd_sweep and top_sc < 0.50 and (top_sc - second_sc) < 0.045:
            return "", 0.0, any_cd_sweep
        return top_k, min(0.99, top_sc), any_cd_sweep

    def recognize_live_item_patch(
        self,
        padded_patch_bgr: np.ndarray,
        pad_px: int,
        slot_label: str,
        slot_rect: Rect,
        threshold: float = 0.52,
        preferred_short: Optional[str] = None,
    ) -> Optional[HoverResult]:
        """Instant live single-slot item recognition (< 2ms normal, ~10ms cooldown-immune)."""
        if self.store.item_index.size == 0 or padded_patch_bgr is None:
            return None
        ph, pw = padded_patch_bgr.shape[:2]
        bw = pw - 2 * pad_px
        bh = ph - 2 * pad_px
        if bw < 10 or bh < 8:
            return None

        center_patch = padded_patch_bgr[pad_px : pad_px + bh, pad_px : pad_px + bw]

        # Circular Neutral Item slot: dedicated circular + radial cooldown sweep matcher!
        if slot_label == "中立":
            nk, nsc, ncd = self._match_neutral_circular_patch(
                padded_patch_bgr, pad_px, preferred_short=preferred_short
            )
            if nk:
                n_item = self.store.items_by_short.get(nk)
                if n_item is not None:
                    return HoverResult(
                        kind="item",
                        confidence=nsc,
                        source="item_slot_cd" if ncd else "item_slot",
                        anchor_rect=slot_rect,
                        item=n_item,
                        slot_label=slot_label,
                    )
            return None

        if _is_empty_item_slot(center_patch):
            return None

        # TP Scroll slot (can ONLY contain tpscroll when non-empty; also handles cooldown digits like '20'!)
        if slot_label == "回城":
            tp = self.store.items_by_short.get("tpscroll")
            if tp is not None:
                vec = compute_item_zncc_descriptor(center_patch, inner_crop=0.10)
                hits = self.store.item_index.search(vec, top_k=1, allowed_keys={"tpscroll"})
                rgb_sc = float(hits[0][1]) if hits else 0.0
                if rgb_sc >= 0.24 or _is_cooldown_item_patch(center_patch):
                    return HoverResult(
                        kind="item",
                        confidence=max(0.58, rgb_sc),
                        source="item_slot_cd" if rgb_sc < 0.34 else "item_slot",
                        anchor_rect=slot_rect,
                        item=tp,
                        slot_label=slot_label,
                    )
            return None

        allowed_keys = self._get_allowed_item_keys(slot_label)

        # Bottom 3 Backpack slots: vertically center-cropped & desaturated grayscale icons!
        if slot_label.startswith("背包"):
            bp_key, bp_sc, bp_gray = self._match_backpack_item_patch(
                padded_patch_bgr,
                pad_px,
                allowed_keys=allowed_keys,
                preferred_short=preferred_short,
            )
            if bp_key:
                bp_item = self.store.items_by_short.get(bp_key)
                if bp_item is not None:
                    return HoverResult(
                        kind="item",
                        confidence=bp_sc,
                        source="item_slot_bp" if bp_gray else "item_slot",
                        anchor_rect=slot_rect,
                        item=bp_item,
                        slot_label=slot_label,
                    )
            return None

        is_cd = _is_cooldown_item_patch(center_patch)

        # 1. Fast RGB-ZNCC path (micro-shift aligned)
        shifts = (-pad_px, 0, pad_px) if pad_px > 0 else (0,)
        best_key = ""
        best_sc = 0.0
        if not is_cd:
            for dy in shifts:
                for dx in shifts:
                    y1 = pad_px + dy
                    x1 = pad_px + dx
                    if y1 < 0 or x1 < 0 or y1 + bh > ph or x1 + bw > pw:
                        continue
                    sub = padded_patch_bgr[y1 : y1 + bh, x1 : x1 + bw]
                    vec = compute_item_zncc_descriptor(sub, inner_crop=0.10)
                    hits = self.store.item_index.search(vec, top_k=1, allowed_keys=allowed_keys)
                    if hits and hits[0][1] > best_sc:
                        best_key, best_sc = hits[0][0], float(hits[0][1])

        # 2. Cooldown-immune digit-masked Sobel+Hue + Visible-Pixel Masked RGB/Sobel matcher
        used_cd = False
        if is_cd or best_sc < 0.72:
            cd_key, cd_sc = self._match_cooldown_item_patch(
                padded_patch_bgr,
                pad_px,
                allowed_keys=allowed_keys,
                preferred_short=preferred_short,
            )
            # Visible-pixel masked RGB-ZNCC + Sobel ignores radial dark clock-sweep & white digits!
            # (Keep mask_blue_sweep=False for Dota 2 so blue items like Blink Dagger & Eul's stay unmasked!)
            m_key, m_sc, _ = self._get_item_cd_bank().match_padded(
                padded_patch_bgr,
                pad_px,
                allowed_keys=allowed_keys,
                preferred_key=preferred_short,
                mask_blue_sweep=False,
                mask_dark_sweep=True,
                mask_bottom_right=True,
                mask_top_left=True,
                min_visible=75,
                min_grad_norm=90.0,
            )
            if m_key and m_sc > cd_sc:
                cd_key, cd_sc = m_key, m_sc
            if is_cd:
                if cd_key and cd_sc >= 0.44:
                    best_key, best_sc, used_cd = cd_key, cd_sc, True
            elif cd_key and cd_sc >= 0.48 and cd_sc >= best_sc - 0.04:
                best_key, best_sc, used_cd = cd_key, cd_sc, True

        min_th = (
            (0.40 if slot_label.startswith("背包") else 0.42)
            if used_cd
            else (0.44 if slot_label == "中立" else (0.58 if slot_label.startswith("背包") else threshold))
        )
        if best_sc < min_th or not best_key:
            return None
        item = self.store.items_by_short.get(best_key)
        if item is None:
            return None
        return HoverResult(
            kind="item",
            confidence=best_sc,
            source="item_slot_cd" if used_cd else "item_slot",
            anchor_rect=slot_rect,
            item=item,
            slot_label=slot_label,
        )

    def _scan_items(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        threshold: float = 0.54,
        hud_anchor: Optional[BottomHudAnchor] = None,
        active_hero_id: Optional[int] = None,
    ) -> tuple[list[AnchoredSlot], list[tuple[str, Rect]]]:
        """Batch scan inventory items & return calibrated inventory slot rects."""
        inv_rects = get_inventory_slot_rects(viewport, hud_anchor=hud_anchor)
        if self.store.item_index.size == 0:
            return [], inv_rects
        if self._last_item_vp is not None and not self._same_viewport(self._last_item_vp, viewport):
            self._last_item_by_slot.clear()
            self._hero_items_by_id.clear()
            self._last_active_hero_id = None
            self._slot_cache.clear()
        self._last_item_vp = viewport

        # Hero-switch instant flush: NEVER carry over previous hero's cached items, empty locks,
        # or cooldown preferred_short bias onto a newly switched hero!
        if active_hero_id is not None and active_hero_id != self._last_active_hero_id:
            self._slot_cache.invalidate_prefix("item:")
            self._last_active_hero_id = active_hero_id
        hero_item_mem = (
            self._hero_items_by_id.setdefault(active_hero_id, {})
            if active_hero_id is not None
            else self._last_item_by_slot
        )

        slots: list[AnchoredSlot] = []
        pad = max(1, int(round(viewport.w / 960.0)))
        neu_pad = max(2, int(round(viewport.w / 640.0)))
        for label, rect in inv_rects:
            cur_pad = neu_pad if (label == "中立" or label.startswith("背包")) else pad
            padded_rect = Rect(rect.x - cur_pad, rect.y - cur_pad, rect.w + 2 * cur_pad, rect.h + 2 * cur_pad)
            patch = self._crop_local(frame_bgr, viewport, padded_rect)
            if patch is None:
                continue
            center = patch[cur_pad : patch.shape[0] - cur_pad, cur_pad : patch.shape[1] - cur_pad]
            it_hit, it_cached = self._slot_cache.get(
                f"item:{label}", center, rect, mad_thr=6.0, cos_thr=0.965, min_lock_conf=0.60, allow_none_lock=True
            )
            if it_hit:
                if isinstance(it_cached, AnchoredSlot):
                    slots.append(it_cached)
                continue
            if _is_empty_item_slot(center):
                hero_item_mem.pop(label, None)
                self._slot_cache.put(f"item:{label}", center, None, 1.0, rect)
                continue
            pref_short = hero_item_mem.get(label)
            res = self.recognize_live_item_patch(
                patch, cur_pad, label, rect, threshold=threshold, preferred_short=pref_short
            )
            if res is not None and res.item is not None:
                if res.source in ("item_slot", "item_slot_bp") and res.confidence >= 0.64:
                    hero_item_mem[label] = res.item.short_name
                it_sl = AnchoredSlot(
                    kind="item",
                    rect=rect,
                    label=label,
                    confidence=res.confidence,
                    item=res.item,
                )
                if res.confidence >= 0.60:
                    self._slot_cache.put(f"item:{label}", center, it_sl, res.confidence, rect)
                slots.append(it_sl)
            elif pref_short and _is_cooldown_item_patch(center):
                held_item = self.store.items_by_short.get(pref_short)
                if held_item is not None:
                    slots.append(
                        AnchoredSlot(
                            kind="item",
                            rect=rect,
                            label=label,
                            confidence=0.60,
                            item=held_item,
                        )
                    )
        return slots, inv_rects

    def extract_topbar_previews(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
    ) -> list[tuple[str, np.ndarray, list[tuple[int, float]]]]:
        """Extract magnified TopBar crops + AI top-5 hero candidates for interactive user confirmation.

        Matches BOTH alive and dead/grayscale portraits so the user gets helpful pre-selections
        even if some heroes are dead at the moment of capture.
        """
        hud_anchor = detect_bottom_hud_anchor(frame_bgr, viewport)
        results: list[tuple[str, np.ndarray, list[tuple[int, float]]]] = []
        step = max(1, int(round(viewport.w / 1024.0)))
        used_top1: set[int] = set()

        for label, rect in get_topbar_portrait_rects(viewport, hud_anchor=hud_anchor):
            center_patch = self._crop_local(frame_bgr, viewport, rect)
            if center_patch is None:
                continue
            tb_hit, tb_cached = self._slot_cache.get(
                f"tb:{label}", center_patch, rect, mad_thr=5.5, cos_thr=0.968, min_lock_conf=0.60, allow_none_lock=False
            )
            if (
                tb_hit
                and isinstance(tb_cached, AnchoredSlot)
                and tb_cached.hero is not None
                and tb_cached.hero.id not in used_ids
                and (allowed_hero_ids is None or str(tb_cached.hero.id) in allowed_hero_ids)
            ):
                used_ids.add(tb_cached.hero.id)
                found_ids.append(tb_cached.hero.id)
                slots.append(tb_cached)
                continue
            best_scores: dict[int, float] = {}
            for dy in (-step, 0, step):
                for dx in (-2 * step, -step, 0, step, 2 * step):
                    s_rect = Rect(rect.x + dx, rect.y + dy, rect.w, rect.h)
                    patch = self._crop_local(frame_bgr, viewport, s_rect)
                    if patch is None:
                        continue
                    for key_str, sc in self._search_hero_face_robust(patch, top_k=6):
                        hid = int(key_str)
                        if hid not in best_scores or sc > best_scores[hid]:
                            best_scores[hid] = float(sc)

            ranked = sorted(best_scores.items(), key=lambda kv: -kv[1])
            # Prefer a unique hero as top-1 when scores are close
            if ranked and ranked[0][0] in used_top1 and len(ranked) > 1 and (ranked[0][1] - ranked[1][1]) < 0.08:
                ranked[0], ranked[1] = ranked[1], ranked[0]
            if ranked:
                used_top1.add(ranked[0][0])
            results.append((label, center_patch.copy(), ranked[:6]))
        return results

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
        """Portrait & Nameplate-First Hybrid Anchor:
        1) TopBar 10-Hero Face-Only RGB-ZNCC -> discovers exact 10 heroes in match
        2) Hero Nameplate Chinese OCR (reads '蝙蝠骑士', '撼地者' right above big portrait!)
        3) Big Bottom Portrait match against the 10-hero pool (no need to read CD/unlearned/Arcana skills!)
        4) Directly maps that hero's [先天, Q, W, E, (D), (F), R] onto the calibrated skill bar slots!
        """
        now = time.monotonic()
        if not self.store.heroes:
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="no_data")

        # Step 0: Auto-calibrate bottom & top HUD to +-1px via green HP bar + blue Mana bar!
        detected_hud_anchor = detect_bottom_hud_anchor(frame_bgr, viewport)
        hud_anchor = detected_hud_anchor
        cached_anchor_used = False
        if (
            hud_anchor is None
            and self._last_hud_anchor is not None
            and self._same_viewport(self._last_vp, viewport)
        ):
            hud_anchor = self._last_hud_anchor
            cached_anchor_used = True
        elif (
            hud_anchor is not None
            and self._last_hud_anchor is not None
            and self._same_viewport(self._last_vp, viewport)
        ):
            # Firm anti-jitter position lock on same viewport + same skill-slot count (4/5/6):
            # Eliminates ±1..6px micro-jitter caused by animated HP/MP shimmer & stream compression!
            # Immediately unlocks & re-snaps on fullscreen/window resize or hero skill-count change (4<->5<->6).
            prev_a = self._last_hud_anchor
            tb_same = (
                hud_anchor.tb_y_top == prev_a.tb_y_top
                or (
                    hud_anchor.tb_y_top is not None
                    and prev_a.tb_y_top is not None
                    and abs(hud_anchor.tb_y_top - prev_a.tb_y_top) <= 6
                )
            )
            if (
                hud_anchor.inferred_slots == prev_a.inferred_slots
                and abs(hud_anchor.u - prev_a.u) <= 0.045
                and abs(hud_anchor.x_left - prev_a.x_left) <= 8
                and abs(hud_anchor.x_right - prev_a.x_right) <= 12
                and abs(hud_anchor.y_hp_top - prev_a.y_hp_top) <= 6
                and abs(hud_anchor.game_x0 - prev_a.game_x0) <= 8
                and abs(hud_anchor.game_y0 - prev_a.game_y0) <= 8
                and abs(hud_anchor.game_w - prev_a.game_w) <= 10
                and tb_same
            ):
                hud_anchor = BottomHudAnchor(
                    x_left=prev_a.x_left,
                    x_right=prev_a.x_right,
                    y_hp_top=prev_a.y_hp_top,
                    u=prev_a.u,
                    inferred_slots=prev_a.inferred_slots,
                    game_x0=prev_a.game_x0,
                    game_y0=prev_a.game_y0,
                    game_w=prev_a.game_w,
                    game_h=prev_a.game_h,
                    # Always follow live barrier/shield transitions immediately (never freeze Void Spirit's shield_dy onto Tiny!)
                    shield_dy=hud_anchor.shield_dy,
                    tb_y_top=prev_a.tb_y_top if prev_a.tb_y_top is not None else hud_anchor.tb_y_top,
                )
            else:
                # Genuine layout change (e.g. 4<->5<->6 skills or HUD resize) -> flush cache and adopt fresh anchor!
                self._slot_cache.clear()
        inferred_slots: Optional[int] = hud_anchor.inferred_slots if hud_anchor is not None else None

        api_pool = [hid for hid in (candidate_hero_ids or []) if hid in self.store.heroes]
        allowed_hero_keys = {str(h) for h in api_pool} if api_pool else None

        # Step 1: Use user-confirmed locked 10 heroes directly (ZERO repeated TopBar CV cost!),
        # or fall back to live TopBar scanning when unlocked.
        topbar_slots: list[AnchoredSlot] = []
        detected_ids: list[int] = []
        locked_tb_pool: list[int] = []

        if locked_topbar_heroes:
            for lbl, rect in get_topbar_portrait_rects(viewport, hud_anchor=hud_anchor):
                hid = locked_topbar_heroes.get(lbl)
                if hid and hid in self.store.heroes:
                    h_obj = self.store.heroes[hid]
                    locked_tb_pool.append(hid)
                    topbar_slots.append(
                        AnchoredSlot(
                            kind="hero",
                            rect=rect,
                            label=lbl,
                            confidence=1.0,
                            hero=h_obj,
                        )
                    )
            detected_ids = list(locked_tb_pool)
        elif scan_topbar:
            topbar_slots, detected_ids = self._scan_topbar(
                frame_bgr, viewport, allowed_hero_ids=allowed_hero_keys, hud_anchor=hud_anchor
            )

        # Strict Game-Presence Gate:
        # On cold start without a physical green-over-blue Dota 2 bottom HP/MP bar (detected_hud_anchor is None),
        # refuse to trigger on browse grids / stream thumbnails / non-Dota2 videos UNLESS:
        #   (a) we already locked a live match on this viewport (cached_anchor_used) AND >=2 TopBar heroes are visible
        #       (survives massive 6-8 death teamfight wipes without losing the match or wiping the 10-hero pool!), OR
        #   (b) >=5 TopBar faces match with VERY high confidence (>= 0.72) AND bottom skill matching confirms a hero!
        very_high_tb_count = sum(1 for s in topbar_slots if s.confidence >= 0.72)
        solid_tb_count = sum(1 for s in topbar_slots if s.confidence >= 0.58)
        if (
            detected_hud_anchor is None
            and not locked_hero_id
            and not locked_topbar_heroes
            and not (cached_anchor_used and len(topbar_slots) >= 2)
            and very_high_tb_count < 5
            and solid_tb_count < 6
        ):
            if cached_anchor_used:
                self._last_hud_anchor = None
                self._last_vp = None
            return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        # Manual hero lock override (strictly matches physical HP-bar slot count 4/5/6!)
        if locked_hero_id and locked_hero_id in self.store.heroes:
            hero = self.store.heroes[locked_hero_id]
            if hud_anchor is not None:
                self._last_hud_anchor = hud_anchor
                self._last_vp = viewport
            innate, bar_abs = _pick_layout_for_hero(hero, target_slots=inferred_slots)
            n_draw = inferred_slots if inferred_slots is not None else len(bar_abs)
            slot_rects = build_ability_slot_rects(viewport, n_draw, hud_anchor=hud_anchor)
            ab_slots = self._pair_hero_slots(
                hero,
                innate,
                bar_abs,
                slot_rects,
                viewport,
                default_conf=1.0,
                hud_anchor=hud_anchor,
                frame_bgr=frame_bgr,
            )
            item_slots, inv_rects = (
                ([], [])
                if fast_probe
                else self._scan_items(
                    frame_bgr, viewport, hud_anchor=hud_anchor, active_hero_id=hero.id
                )
            )
            return AnchorSnapshot(
                viewport=viewport,
                active_hero=hero,
                active_hero_confidence=1.0,
                ability_slots=ab_slots,
                item_slots=item_slots,
                topbar_slots=topbar_slots,
                inventory_slot_rects=inv_rects,
                detected_match_hero_ids=locked_tb_pool or api_pool or detected_ids,
                source="locked_hero",
                timestamp=now,
            )

        strict_match_pool = locked_tb_pool or api_pool
        if strict_match_pool:
            # 100% confirmed 10-hero pool (from user TopBar lock or OpenDota API): NEVER match off-match heroes!
            effective_pool = list(dict.fromkeys(strict_match_pool))
            topbar_prior_set = set(effective_pool)
            source = "本局10人锁" if locked_tb_pool else "api_pool"
        else:
            combined_tb = set(detected_ids) | {hid for hid in (prior_topbar_ids or []) if hid in self.store.heroes}
            effective_pool = list(self.store.heroes.keys())
            topbar_prior_set = combined_tb
            source = "topbar+全库" if combined_tb else "full_pool"

        # Step 2: Bottom Hero Nameplate OCR (HP-bar-calibrated & immune to skins/CD/unlearned gray skills!)
        ocr_hero_id: Optional[int] = None
        ocr_conf = 0.0
        if not fast_probe:
            np_rect = get_hero_nameplate_rect(viewport, hud_anchor=hud_anchor)
            np_patch = self._crop_local(frame_bgr, viewport, np_rect)
            if np_patch is not None and np_patch.shape[0] >= 10:
                raw_txt = ocr_text_bgr(np_patch, lang_tag="zh-Hans-CN", upscale=3)
                if raw_txt:
                    all_dict = {
                        hid: (self.store.heroes[hid].name, self.store.heroes[hid].english_name)
                        for hid in effective_pool
                        if hid in self.store.heroes
                    }
                    m = fuzzy_match_name(raw_txt, all_dict, min_ratio=0.52)
                    if m is not None:
                        ocr_hero_id, ocr_conf = m

        # If OCR matched with high confidence, lock directly with exact physical 4/5/6-skill layout!
        if ocr_hero_id is not None and ocr_conf >= 0.68 and ocr_hero_id in self.store.heroes:
            hero = self.store.heroes[ocr_hero_id]
            if hud_anchor is not None:
                self._last_hud_anchor = hud_anchor
                self._last_vp = viewport
            innate, bar_abs = _pick_layout_for_hero(hero, target_slots=inferred_slots)
            n_draw = inferred_slots if inferred_slots is not None else len(bar_abs)
            slot_rects = build_ability_slot_rects(viewport, n_draw, hud_anchor=hud_anchor)
            ab_slots = self._pair_hero_slots(
                hero,
                innate,
                bar_abs,
                slot_rects,
                viewport,
                default_conf=ocr_conf,
                hud_anchor=hud_anchor,
                frame_bgr=frame_bgr,
            )
            item_slots, inv_rects = (
                ([], [])
                if fast_probe
                else self._scan_items(
                    frame_bgr, viewport, hud_anchor=hud_anchor, active_hero_id=hero.id
                )
            )
            return AnchorSnapshot(
                viewport=viewport,
                active_hero=hero,
                active_hero_confidence=round(ocr_conf, 3),
                ability_slots=ab_slots,
                item_slots=item_slots,
                topbar_slots=topbar_slots,
                inventory_slot_rects=inv_rects,
                detected_match_hero_ids=strict_match_pool or detected_ids,
                source=f"{source}+铭牌OCR",
                timestamp=now,
            )

        # Step 3: Bottom Big Portrait matching (HP-bar-calibrated!)
        portrait_scores: dict[int, float] = {}
        port_rect = get_bottom_portrait_rect(viewport, hud_anchor=hud_anchor)
        port_patch = self._crop_local(frame_bgr, viewport, port_rect)
        if port_patch is not None:
            p_vec1 = compute_hero_face_zncc(port_patch)
            ph = port_patch.shape[0]
            p_vec2 = compute_hero_face_zncc(port_patch[: max(12, int(ph * 0.78)), :])
            allowed_keys = {str(i) for i in effective_pool} if strict_match_pool else None
            for vec in (p_vec1, p_vec2):
                for k, sc in self.store.hero_index.search(vec, top_k=15, allowed_keys=allowed_keys):
                    hid = int(k)
                    if hid not in portrait_scores or sc > portrait_scores[hid]:
                        portrait_scores[hid] = float(sc)

        # Step 4: 1-to-1 Ordered RGB-ZNCC Skill-Bar Matching across BOTH base & Shard/Scepter 4/5/6-skill layouts!
        ab_rows_by_key: dict[str, list[int]] = {}
        for r_idx, k in enumerate(self.store.ability_index.keys):
            ab_rows_by_key.setdefault(k, []).append(r_idx)

        ab_bonus_by_hero: dict[int, float] = {}
        best_layout_by_hero: dict[int, tuple[Optional[AbilityInfo], list[AbilityInfo]]] = {}
        ab_mat = self.store.ability_index.matrix
        ab_gray_mat = self._ensure_ability_gray_matrix()
        if ab_mat is not None and len(ab_rows_by_key) > 0:
            slot_vecs_by_n: dict[int, list[Optional[np.ndarray]]] = {}
            for n_slots in (4, 5, 6):
                s_rects = build_ability_slot_rects(viewport, n_slots, hud_anchor=hud_anchor)
                vecs: list[Optional[np.ndarray]] = []
                for _, rect in s_rects:
                    patch = self._crop_local(frame_bgr, viewport, rect)
                    if patch is not None:
                        qvec = compute_ability_zncc_descriptor(patch)
                        sc_v = ab_mat @ qvec
                        # Luminance-assisted boost for OOM-blue, desaturated cooldown, or dark unlearned skills
                        if ab_gray_mat is not None and float(sc_v.max()) < 0.68:
                            r32 = cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA)
                            inner = r32[4:28, 4:28].astype(np.float32)
                            qg = (0.114 * inner[:, :, 0] + 0.587 * inner[:, :, 1] + 0.299 * inner[:, :, 2]).reshape(-1)
                            qgn = float(np.linalg.norm(qg - float(qg.mean())))
                            if qgn > 1e-4:
                                qg = (qg - float(qg.mean())) / qgn
                                sc_v = np.maximum(sc_v, (ab_gray_mat @ qg) * 0.90)
                        vecs.append(sc_v)
                    else:
                        vecs.append(None)
                slot_vecs_by_n[n_slots] = vecs

            for hid in effective_pool:
                hero = self.store.heroes.get(hid)
                if hero is None:
                    continue
                innate, candidate_bars = _get_candidate_bar_layouts(hero)
                is_invoker = hero.short_name == "invoker" or hero.id == 74
                invoker_dyn_rows: list[int] = []
                if is_invoker:
                    for ab in hero.abilities:
                        if ab.internal_name not in ("invoker_quas", "invoker_wex", "invoker_exort", "invoker_invoke"):
                            invoker_dyn_rows.extend(ab_rows_by_key.get(f"{hid}:{ab.internal_name}", []))
                # Pre-collect all hero ability rows for flexible 6-slot heroes (e.g. Monkey King with sub-ability!)
                all_hero_rows: list[int] = []
                if inferred_slots == 6:
                    for ab in hero.abilities:
                        all_hero_rows.extend(ab_rows_by_key.get(f"{hid}:{ab.internal_name}", []))

                best_h_sc = -1.0
                best_h_bar: Optional[list[AbilityInfo]] = None
                for bar_abs in candidate_bars:
                    n_slots = max(4, min(6, len(bar_abs)))
                    slot_scores_vecs = slot_vecs_by_n[n_slots]
                    per_slot: list[float] = []
                    for s_idx, ab in enumerate(bar_abs[:n_slots]):
                        sc_arr = slot_scores_vecs[s_idx]
                        if sc_arr is None:
                            per_slot.append(0.0)
                            continue
                        if is_invoker and s_idx in (3, 4) and invoker_dyn_rows:
                            per_slot.append(max(float(sc_arr[r]) for r in invoker_dyn_rows))
                        else:
                            rows = ab_rows_by_key.get(f"{hid}:{ab.internal_name}")
                            if not rows:
                                per_slot.append(0.0)
                            else:
                                per_slot.append(max(float(sc_arr[r]) for r in rows))
                    if not per_slot:
                        continue
                    per_slot.sort(reverse=True)
                    k_keep = min(3, len(per_slot))
                    raw_ab_sc = float(np.mean(per_slot[:k_keep]))
                    # Also allow position-flexible match when a 6-slot hero has an unindexed sub-ability shifting D/F/R!
                    if inferred_slots == 6 and n_slots == 6 and all_hero_rows:
                        flex_scores = [
                            max(float(v[r]) for r in all_hero_rows)
                            for v in slot_vecs_by_n[6]
                            if v is not None
                        ]
                        if len(flex_scores) >= 3:
                            flex_scores.sort(reverse=True)
                            raw_ab_sc = max(raw_ab_sc, 0.96 * float(np.mean(flex_scores[:3])))
                    # Reward matching the physically measured HP-bar slot width (4 vs 5 vs 6 skills)!
                    layout_adj = 0.0
                    if inferred_slots is not None:
                        layout_adj = 0.07 if n_slots == inferred_slots else -0.09
                    eff_sc = raw_ab_sc + layout_adj
                    if eff_sc > best_h_sc:
                        best_h_sc = eff_sc
                        best_h_bar = bar_abs

                if best_h_bar is not None:
                    ab_bonus_by_hero[hid] = max(0.0, best_h_sc)
                    best_layout_by_hero[hid] = (innate, best_h_bar)

        # Fuse: Ordered 1-to-1 Skill Bar (dominant, 100% webcam-immune!) + Nameplate OCR + Big Portrait + TopBar Prior
        strong_match_prior = 0.26 if len(topbar_prior_set) >= 5 else 0.14
        best_hero: Optional[HeroInfo] = None
        best_score = 0.0
        second_score = 0.0
        best_ab_sc = 0.0
        best_p_sc = 0.0
        for hid in effective_pool:
            hero = self.store.heroes.get(hid)
            if hero is None:
                continue
            p_sc = portrait_scores.get(hid, 0.0)
            ab_sc = ab_bonus_by_hero.get(hid, 0.0)
            ocr_sc = ocr_conf if (ocr_hero_id == hid) else 0.0
            in_tb = hid in topbar_prior_set
            tb_prior = strong_match_prior if in_tb else 0.0
            # When skill bar strongly matches (>= 0.50), trust it even if a streamer's webcam covers the portrait!
            p_weight = 0.18 if ab_sc >= 0.55 else 0.35
            total = 1.15 * ab_sc + p_weight * p_sc + 0.85 * ocr_sc + tb_prior
            if (not strict_match_pool) and len(topbar_prior_set) >= 6 and (not in_tb):
                if ocr_sc < 0.60 and ab_sc < 0.56:
                    total -= 0.22
            if total > best_score:
                second_score = best_score
                best_score = total
                best_hero = hero
                best_ab_sc = ab_sc
                best_p_sc = p_sc
            elif total > second_score:
                second_score = total

        # Final anti-false-positive gate (blocks BOTH non-game pages AND LoL's similar green-HP/blue-MP bar!)
        margin = best_score - second_score
        if detected_hud_anchor is None and not locked_hero_id and not locked_topbar_heroes and not cached_anchor_used:
            # Without physical bottom HP/MP bar, require strong skill-bar match AND clear margin (blocks browse grids!)
            if best_ab_sc < 0.48 or margin < 0.14:
                return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")
        elif not locked_hero_id and not locked_topbar_heroes and not cached_anchor_used:
            # Even with a bottom green/blue bar (shared with LoL!), reject weak low-topbar noise (< 5 topbar & < 0.66)
            if (
                len(topbar_slots) < 5
                and best_score < 0.66
                and (best_hero is None or ocr_hero_id != best_hero.id)
            ):
                return AnchorSnapshot(viewport=viewport, timestamp=now, source="not_target_game")

        ability_slots: list[AnchoredSlot] = []
        if best_hero is not None and best_score >= 0.44:
            if hud_anchor is not None:
                self._last_hud_anchor = hud_anchor
                self._last_vp = viewport
            innate, bar_abs = best_layout_by_hero.get(
                best_hero.id, _pick_layout_for_hero(best_hero, target_slots=inferred_slots)
            )
            if inferred_slots is not None and len(bar_abs) != inferred_slots:
                innate, bar_abs = _pick_layout_for_hero(best_hero, target_slots=inferred_slots)
            n_draw = inferred_slots if inferred_slots is not None else len(bar_abs)
            slot_rects = build_ability_slot_rects(viewport, n_draw, hud_anchor=hud_anchor)
            conf = min(0.99, best_score)
            ability_slots = self._pair_hero_slots(
                best_hero,
                innate,
                bar_abs,
                slot_rects,
                viewport,
                default_conf=conf,
                hud_anchor=hud_anchor,
                frame_bgr=frame_bgr,
            )
            tag = "血条精校+技能栏" if hud_anchor is not None else "技能栏识别"
            if ocr_hero_id == best_hero.id:
                tag = "血条精校+铭牌OCR" if hud_anchor is not None else "铭牌OCR+技能栏"
            source = f"{source}+{tag}"
        else:
            best_hero = None
            best_score = 0.0

        item_slots, inv_rects = (
            ([], [])
            if fast_probe
            else self._scan_items(
                frame_bgr,
                viewport,
                hud_anchor=hud_anchor,
                active_hero_id=best_hero.id if best_hero is not None else None,
            )
        )

        return AnchorSnapshot(
            viewport=viewport,
            active_hero=best_hero,
            active_hero_confidence=round(min(0.99, best_score), 3),
            ability_slots=ability_slots,
            item_slots=item_slots,
            topbar_slots=topbar_slots,
            inventory_slot_rects=inv_rects,
            detected_match_hero_ids=strict_match_pool or detected_ids,
            source=source,
            timestamp=now,
        )

    def _match_dynamic_ability_patch(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        rect: Rect,
        feature_index,
        lookup_map: dict[str, AbilityInfo],
        allowed_keys: Optional[set[str]] = None,
        used_names: Optional[set[str]] = None,
        min_score: float = 0.36,
    ) -> Optional[AbilityInfo]:
        """Match a dynamic ability slot (Doom D/F neutral skills, Rubick D/F stolen spells, Invoker D/F).

        Includes white cooldown-digit masking & 3x3 micro-shift alignment so skills currently on cooldown
        (with big white countdown digits like '15' over the center) still match accurately!
        """
        mat = feature_index.matrix
        if mat is None or mat.size == 0 or mat.ndim != 2 or mat.shape[1] != 1728:
            return None
        keys = feature_index.keys
        step = max(1, int(round(viewport.w / 1280.0)))
        best_per_key: dict[str, float] = {}

        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                s_rect = Rect(rect.x + dx, rect.y + dy, rect.w, rect.h)
                patch = self._crop_local(frame_bgr, viewport, s_rect)
                if patch is None:
                    continue
                r32 = cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA)
                inner = r32[4:28, 4:28]  # (24, 24, 3)

                # Standard inner-24x24 RGB-ZNCC
                q0 = inner.astype(np.float32).reshape(-1)
                q0 = q0 - float(q0.mean())
                q0 = q0 / (float(np.linalg.norm(q0)) + 1e-6)
                scs = mat @ q0

                # Cooldown white-digit masked ZNCC (handles white CD digits like '15' and mana cost numbers!)
                bi = inner[:, :, 0].astype(np.int16)
                gi = inner[:, :, 1].astype(np.int16)
                ri = inner[:, :, 2].astype(np.int16)
                cmax = np.maximum(np.maximum(bi, gi), ri)
                cmin = np.minimum(np.minimum(bi, gi), ri)
                chroma = cmax - cmin
                # Mask white CD digits + bottom-right mana badge (y >= 17, x >= 11)
                white_cd = (cmin >= 170) & (chroma <= 42)
                mana_corner = np.zeros((24, 24), dtype=bool)
                mana_corner[17:, 11:] = True
                if float(white_cd.mean()) >= 0.025 or float(scs.max()) < 0.62:
                    k3 = np.ones((3, 3), np.uint8)
                    cd_dil = cv2.dilate(white_cd.astype(np.uint8), k3, iterations=1).astype(bool)
                    valid = ~(white_cd | (cd_dil & (cmax < 70)) | mana_corner)
                    if float(valid.mean()) >= 0.35:
                        m3 = np.repeat(valid.reshape(-1), 3)
                        qs = inner.astype(np.float32).reshape(-1)[m3]
                        qs = qs - float(qs.mean())
                        qs = qs / (float(np.linalg.norm(qs)) + 1e-6)
                        Ts = mat[:, m3]
                        Ts = Ts - Ts.mean(axis=1, keepdims=True)
                        Tn = np.linalg.norm(Ts, axis=1, keepdims=True) + 1e-6
                        sc_m = (Ts / Tn) @ qs
                        scs = np.maximum(scs, sc_m * 0.97)

                top_idx = np.argpartition(scs, -min(5, len(scs)))[-min(5, len(scs)) :]
                for idx in top_idx:
                    k = keys[idx]
                    if allowed_keys is not None and k not in allowed_keys:
                        continue
                    sc = float(scs[idx])
                    if k not in best_per_key or sc > best_per_key[k]:
                        best_per_key[k] = sc

        for k, sc in sorted(best_per_key.items(), key=lambda kv: -kv[1]):
            if sc < min_score:
                break
            ab = lookup_map.get(k)
            if ab is None:
                continue
            if used_names and ab.internal_name in used_names:
                continue
            return ab
        return None

    def _pair_hero_slots(
        self,
        hero: HeroInfo,
        innate: Optional[AbilityInfo],
        bar_abs: list[AbilityInfo],
        slot_rects: list[tuple[str, Rect]],
        viewport: Rect,
        default_conf: float,
        hud_anchor: Optional[BottomHudAnchor] = None,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> list[AnchoredSlot]:
        slots: list[AnchoredSlot] = []
        # Add Talent Tree slot immediately left of Innate
        if hero.talents:
            slots.append(
                AnchoredSlot(
                    kind="talents",
                    rect=get_talent_slot_rect(viewport, hud_anchor=hud_anchor),
                    label="天赋树",
                    confidence=default_conf,
                    hero=hero,
                )
            )
        if innate is not None and slot_rects:
            innate_rect = get_innate_slot_rect(viewport, slot_rects[0][1], hud_anchor=hud_anchor)
            slots.append(
                AnchoredSlot(
                    kind="ability",
                    rect=innate_rect,
                    label="先天",
                    confidence=default_conf,
                    ability=innate,
                    hero=hero,
                )
            )

        # Smart per-slot visual assignment for dynamic-spell & 6-skill heroes:
        # - Doom (D/F devoured neutral creep abilities -> neutral_ability_index with CD-digit masking!)
        # - Rubick (D/F stolen enemy hero spells -> full ability_index with CD-digit masking!)
        # - Invoker (D/F currently invoked spells -> Invoker's 10 invoked abilities!)
        # - Other 6-slot heroes (e.g. Monkey King) -> visual snap across hero's own abilities!
        assigned_abs: list[Optional[AbilityInfo]] = [
            bar_abs[i] if i < len(bar_abs) else None for i in range(len(slot_rects))
        ]
        is_invoker = hero.short_name == "invoker" or hero.id == 74
        is_doom = hero.short_name == "doom_bringer" or hero.id == 69
        is_rubick = hero.short_name == "rubick" or hero.id == 86
        if frame_bgr is not None and (is_doom or is_rubick or is_invoker or (len(slot_rects) >= 6 and self.store.ability_index.size > 0)):
            hero_ab_keys = {f"{hero.id}:{ab.internal_name}": ab for ab in hero.abilities}
            used_names: set[str] = set()
            if is_doom:
                # Doom Q(0), W(1), E(2), R(5) are fixed; D(3) & F(4) are live-matched neutral creep abilities!
                for dyn_i in (3, 4):
                    if dyn_i >= len(slot_rects):
                        continue
                    hit_neut = self._match_dynamic_ability_patch(
                        frame_bgr,
                        viewport,
                        slot_rects[dyn_i][1],
                        self.store.neutral_ability_index,
                        self.store.neutral_abilities,
                        used_names=used_names,
                        min_score=0.38,
                    )
                    if hit_neut is not None:
                        assigned_abs[dyn_i] = hit_neut
                        used_names.add(hit_neut.internal_name)
            elif is_rubick:
                # Rubick Q(0), W(1), E(2), R(last) are fixed; D(3) (& F(4) on 6-slot Aghs) match stolen hero spells!
                rubick_own = set(hero_ab_keys.keys())
                stealable = {k for k in self.store.abilities_by_key.keys() if k not in rubick_own}
                dyn_indices = (3, 4) if len(slot_rects) >= 6 else (3,)
                for dyn_i in dyn_indices:
                    if dyn_i >= len(slot_rects):
                        continue
                    hit_stolen = self._match_dynamic_ability_patch(
                        frame_bgr,
                        viewport,
                        slot_rects[dyn_i][1],
                        self.store.ability_index,
                        self.store.abilities_by_key,
                        allowed_keys=stealable,
                        used_names=used_names,
                        min_score=0.44,
                    )
                    if hit_stolen is not None:
                        assigned_abs[dyn_i] = hit_stolen
                        used_names.add(hit_stolen.internal_name)
            elif is_invoker:
                invoker_dyn_keys = {
                    k
                    for k, ab in hero_ab_keys.items()
                    if ab.internal_name not in ("invoker_quas", "invoker_wex", "invoker_exort", "invoker_invoke")
                }
                for fixed_i in (0, 1, 2, 5):
                    if fixed_i < len(assigned_abs) and assigned_abs[fixed_i] is not None:
                        used_names.add(assigned_abs[fixed_i].internal_name)
                for dyn_i in (3, 4):
                    if dyn_i >= len(slot_rects):
                        continue
                    hit_inv = self._match_dynamic_ability_patch(
                        frame_bgr,
                        viewport,
                        slot_rects[dyn_i][1],
                        self.store.ability_index,
                        hero_ab_keys,
                        allowed_keys=invoker_dyn_keys or set(hero_ab_keys.keys()),
                        used_names=used_names,
                        min_score=0.34,
                    )
                    if hit_inv is not None:
                        assigned_abs[dyn_i] = hit_inv
                        used_names.add(hit_inv.internal_name)
            else:
                # Non-Doom/Rubick/Invoker 6-slot hero (e.g. Monkey King): visually snap each slot to its real icon!
                cand_matches: list[tuple[float, int, AbilityInfo]] = []
                allowed_k = set(hero_ab_keys.keys())
                for s_idx, (_, rect) in enumerate(slot_rects):
                    patch = self._crop_local(frame_bgr, viewport, rect)
                    if patch is None:
                        continue
                    for k, sc in self.store.ability_index.search(
                        compute_ability_zncc_descriptor(patch), top_k=2, allowed_keys=allowed_k
                    ):
                        ab_hit = hero_ab_keys.get(k)
                        if ab_hit is not None and sc >= 0.42:
                            cand_matches.append((float(sc), s_idx, ab_hit))
                if len(cand_matches) >= 3:
                    cand_matches.sort(key=lambda x: -x[0])
                    new_assign: list[Optional[AbilityInfo]] = [None] * len(slot_rects)
                    taken_slots: set[int] = set()
                    taken_abs: set[str] = set()
                    for sc, s_idx, ab_hit in cand_matches:
                        if s_idx in taken_slots or ab_hit.internal_name in taken_abs:
                            continue
                        new_assign[s_idx] = ab_hit
                        taken_slots.add(s_idx)
                        taken_abs.add(ab_hit.internal_name)
                    # Fill any remaining cooldown/sub-ability slot with leftover bar_abs
                    leftover = [ab for ab in bar_abs if ab.internal_name not in taken_abs]
                    for s_idx in range(len(slot_rects)):
                        if new_assign[s_idx] is None and leftover:
                            new_assign[s_idx] = leftover.pop(0)
                    assigned_abs = new_assign

        # Dynamic replacement-skill check for heroes with stance/sub-abilities (e.g. Tiny E 抓树<->扔树,
        # Kez Katana<->Sai, Jakiro Liquid Fire/Ice, Troll Ranged/Melee Axes, Ringmaster Souvenirs):
        if (
            frame_bgr is not None
            and not (is_doom or is_rubick or is_invoker)
            and self.store.ability_index.size > 0
            and len(hero.abilities) > len(slot_rects) + (1 if innate is not None else 0)
        ):
            hero_ab_map = {f"{hero.id}:{ab.internal_name}": ab for ab in hero.abilities if not ab.is_innate}
            if len(hero_ab_map) > len(slot_rects):
                allowed_k = set(hero_ab_map.keys())
                for s_idx, (_, rect) in enumerate(slot_rects):
                    cur_ab = assigned_abs[s_idx]
                    patch = self._crop_local(frame_bgr, viewport, rect)
                    if patch is None:
                        continue
                    hits = self.store.ability_index.search(
                        compute_ability_zncc_descriptor(patch), top_k=3, allowed_keys=allowed_k
                    )
                    if not hits:
                        continue
                    best_k, best_sc = hits[0]
                    cur_k = f"{hero.id}:{cur_ab.internal_name}" if cur_ab is not None else ""
                    cur_sc = next((sc for k, sc in hits if k == cur_k), 0.0)
                    cand_ab = hero_ab_map.get(best_k)
                    if (
                        cand_ab is not None
                        and best_k != cur_k
                        and best_sc >= 0.58
                        and best_sc >= cur_sc + 0.16
                        and all(
                            a is None or a.internal_name != cand_ab.internal_name
                            for j, a in enumerate(assigned_abs)
                            if j != s_idx
                        )
                    ):
                        assigned_abs[s_idx] = cand_ab

        for (lbl, rect), ab in zip(slot_rects, assigned_abs):
            if ab is None:
                continue
            slots.append(
                AnchoredSlot(
                    kind="ability",
                    rect=rect,
                    label=lbl,
                    confidence=default_conf,
                    ability=ab,
                    hero=hero,
                )
            )
        # Add dedicated Aghanim's Scepter & Shard status icon slot right between R and Item 1
        last_ab_rect = slot_rects[-1][1] if slot_rects else None
        agh_rect = get_aghanims_slot_rect(viewport, hud_anchor=hud_anchor, last_ability_rect=last_ab_rect)
        slots.append(
            AnchoredSlot(
                kind="aghanims",
                rect=agh_rect,
                label="神杖/魔晶",
                confidence=default_conf,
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
        threshold: float = 0.62,
    ) -> Optional[HoverResult]:
        """Fallback recognition outside anchored HUD slots: checks both abilities and items."""
        if not self.store.heroes or roi_bgr is None:
            return None
        rh, rw = roi_bgr.shape[:2]
        cx = cursor_x - roi_rect.x
        cy = cursor_y - roi_rect.y

        allowed_ab_keys: Optional[set[str]] = None
        pool_ids = list(candidate_hero_ids or [])
        if active_hero_id and active_hero_id not in pool_ids:
            pool_ids.append(active_hero_id)
        if pool_ids:
            allowed_ab_keys = {
                f"{hid}:{ab.internal_name}"
                for hid in pool_ids
                if hid in self.store.heroes
                for ab in self.store.heroes[hid].abilities
            }

        best_ab: Optional[AbilityInfo] = None
        best_ab_score = 0.0
        best_ab_box: Optional[Rect] = None

        for side in (40, 52, 64, 78):
            half = side // 2
            x1, y1 = cx - half, cy - half
            x2, y2 = x1 + side, y1 + side
            if x1 < 0 or y1 < 0 or x2 > rw or y2 > rh:
                continue
            patch = roi_bgr[y1:y2, x1:x2]
            vec = compute_ability_zncc_descriptor(patch)
            hits = self.store.ability_index.search(vec, top_k=1, allowed_keys=allowed_ab_keys)
            if hits and hits[0][1] > best_ab_score:
                ab_key, sc = hits[0]
                ab = self.store.abilities_by_key.get(ab_key)
                if ab is not None:
                    best_ab_score = float(sc)
                    best_ab = ab
                    best_ab_box = Rect(roi_rect.x + x1, roi_rect.y + y1, side, side)

        best_it: Optional[ItemInfo] = None
        best_it_score = 0.0
        best_it_box: Optional[Rect] = None
        if self.store.item_index.size > 0:
            for bw, bh in ((44, 32), (56, 42), (68, 50)):
                x1, y1 = cx - bw // 2, cy - bh // 2
                x2, y2 = x1 + bw, y1 + bh
                if x1 < 0 or y1 < 0 or x2 > rw or y2 > rh:
                    continue
                patch = roi_bgr[y1:y2, x1:x2]
                if _is_empty_item_slot(patch):
                    continue
                vec = compute_item_zncc_descriptor(patch, inner_crop=0.10)
                hits = self.store.item_index.search(vec, top_k=1)
                if hits and hits[0][1] > best_it_score:
                    it_key, sc = hits[0]
                    it = self.store.items_by_short.get(it_key)
                    if it is not None:
                        best_it_score = float(sc)
                        best_it = it
                        best_it_box = Rect(roi_rect.x + x1, roi_rect.y + y1, bw, bh)

        if best_it is not None and best_it_score >= max(threshold, best_ab_score + 0.02):
            return HoverResult(
                kind="item",
                confidence=best_it_score,
                source="roi_fallback",
                anchor_rect=best_it_box,
                item=best_it,
                slot_label="装备识别",
            )
        if best_ab is not None and best_ab_score >= threshold:
            return HoverResult(
                kind="ability",
                confidence=best_ab_score,
                source="roi_fallback",
                anchor_rect=best_ab_box,
                ability=best_ab,
                hero=self.store.heroes.get(best_ab.hero_id),
                slot_label="局部识别",
            )
        return None
