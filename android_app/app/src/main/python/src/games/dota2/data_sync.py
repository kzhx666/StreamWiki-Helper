"""Official Valve Dota 2 Chinese data syncer (Heroes + Abilities + Items) & visual indexer."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional

import cv2
import httpx
import numpy as np

from src.config import get_game_data_dir
from src.core.models import AbilityInfo, FacetInfo, HeroInfo, ItemInfo, SpecialValue
from src.core.vision import (
    FeatureIndex,
    compute_ability_zncc_descriptor,
    compute_cooldown_variant,
    compute_hero_face_zncc,
    compute_item_zncc_descriptor,
    load_image_unicode,
)

HERO_LIST_URL = "https://www.dota2.com/datafeed/herolist?language=schinese"
HERO_DATA_URL = "https://www.dota2.com/datafeed/herodata?language=schinese&hero_id={hero_id}"
ITEM_LIST_URL = "https://www.dota2.com/datafeed/itemlist?language=schinese"
ITEM_DATA_URL = "https://www.dota2.com/datafeed/itemdata?language=schinese&item_id={item_id}"
ABILITY_LIST_URL = "https://www.dota2.com/datafeed/abilitylist?language=schinese"
ABILITY_DATA_URL = "https://www.dota2.com/datafeed/abilitydata?language=schinese&ability_id={ability_id}"
ABILITY_DATA_EN_URL = "https://www.dota2.com/datafeed/abilitydata?language=english&ability_id={ability_id}"

# Permanent 5/6-slot hero sub-abilities omitted by Valve's herodata endpoint:
# hero_short_name -> [(internal_name, valve_ability_id, insert_index_among_non_innate_base)]
PERMANENT_HERO_SUB_ABILITIES: dict[str, list[tuple[str, int, int]]] = {
    "puck": [("puck_ethereal_jaunt", 5070, 3)],
    "templar_assassin": [("templar_assassin_trap", 5198, 3)],
    "spectre": [("spectre_reality", 5338, 3)],
    "shadow_demon": [("shadow_demon_shadow_poison_release", 5424, 3)],
    "nevermore": [("nevermore_shadowraze2", 5060, 1), ("nevermore_shadowraze3", 5061, 2)],
    "elder_titan": [("elder_titan_return_spirit", 5592, 3)],
}

NEUTRAL_ABILITY_PREFIXES: tuple[str, ...] = (
    "kobold_",
    "forest_troll_",
    "hill_troll_",
    "vhoul_",
    "gnoll_",
    "ghost_",
    "fel_beast_",
    "harpy_",
    "centaur_khan_",
    "giant_wolf_",
    "alpha_wolf_",
    "satyr_",
    "ogre_magi_frost",
    "ogre_bruiser_",
    "mud_golem_",
    "mudgolem_",
    "dark_troll_",
    "enraged_wildkin_",
    "polar_furbolg_",
    "furbolg_",
    "warpine_raider_",
    "black_dragon_",
    "black_drake_",
    "granite_golem_",
    "ancient_rock_golem_",
    "big_thunder_lizard_",
    "spawnlord_",
    "frostbitten_golem_",
    "ice_shaman_",
    "berserker_troll_",
    "frogmen_",
    "eimermole_",
    "ogre_seal_",
    "odobenus_",
    "radigull_",
)

CDN_BASES = [
    "https://cdn.cloudflare.steamstatic.com/apps/dota2/images/dota_react",
    "https://cdn.akamai.steamstatic.com/apps/dota2/images/dota_react",
]

PRIMARY_ATTR_MAP = {0: "力量", 1: "敏捷", 2: "智力", 3: "全才"}
ATTACK_CAP_MAP = {1: "近战", 2: "远程"}
DAMAGE_TYPE_MAP = {0: "", 1: "物理", 2: "魔法", 4: "纯粹"}
IMMUNITY_MAP = {
    0: "",
    1: "是",
    2: "否",
    3: "是（无视减益免疫）",
    4: "否",
    5: "仅友方",
}
DISPELLABLE_MAP = {
    0: "",
    1: "仅强驱散",
    2: "可驱散",
    3: "不可驱散",
}

ITEM_STAT_TOKENS = {
    "$str": "力量",
    "$agi": "敏捷",
    "$int": "智力",
    "$all": "全属性",
    "$damage": "攻击力",
    "$health": "生命值",
    "$mana": "魔法值",
    "$armor": "护甲",
    "$attack": "攻击速度",
    "$move_speed": "移动速度",
    "$hp_regen": "生命恢复",
    "$mana_regen": "魔法恢复",
    "$spell_resist": "魔法抗性",
    "$evasion": "闪避",
    "$cast_range": "施法距离",
    "$selected_attrib": "所选属性",
    "$lifesteal": "吸血",
    "$spell_lifesteal": "技能吸血",
    "$spell_amp": "技能增强",
    "$status_resist": "状态抗性",
    "$attack_range": "攻击距离",
    "$attack_range_all": "攻击距离",
    "$attack_range_melee": "近战攻击距离",
    "$projectile_speed": "弹道速度",
    "$aoe_bonus": "技能作用范围",
    "$cooldown_reduction": "冷却时间减少",
    "$debuff_amp": "负面状态增强",
    "$healing_amp": "治疗增强",
    "$restoration_amp": "恢复增强",
    "$manacost_reduction": "魔法消耗降低",
    "$max_mana_percentage": "最大魔法值",
    "$primary_attribute": "主属性",
}

# Extra icon variants for items whose in-game icon changes state (e.g. Power Treads, Stonefeather Satchel)
EXTRA_ITEM_ICON_VARIANTS: dict[str, list[str]] = {
    "power_treads": ["power_treads_str", "power_treads_agi", "power_treads_int"],
    "armlet": ["armlet_active"],
    "ring_of_basilius": ["ring_of_basilius_active"],
    "buckler": ["buckler_active"],
    "radiance": ["radiance_inactive"],
    "tranquil_boots": ["tranquil_boots_active"],
    "ward_dispenser": ["ward_dispenser_sentry"],
    "stonefeather_satchel": ["stonefeather_satchel_rocks", "stonefeather_satchel_feathers"],
    "divine_regalia": ["divine_regalia_broken"],
    "vambrace": ["vambrace_str", "vambrace_agi", "vambrace_int"],
}


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-4:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _fmt_float_list(vals: list[float], suffix: str = "") -> str:
    if not vals:
        return ""
    if all(abs(v) < 1e-6 for v in vals):
        return ""
    if len(vals) > 1 and all(abs(v - vals[0]) < 1e-4 for v in vals):
        return _fmt_num(vals[0]) + suffix
    return " / ".join(_fmt_num(v) + suffix for v in vals)


def _clean_html(text: str, keep_headings: bool = False) -> str:
    if not text:
        return ""
    text = text.replace("\\n", "\n")
    if keep_headings:
        text = re.sub(r"<h1[^>]*>(.*?)</h1>", r"\n【\1】\n", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _resolve_placeholders(text: str, sv_map: dict[str, str], keep_headings: bool = False) -> str:
    if not text:
        return ""

    def repl_pct_var(match: re.Match[str]) -> str:
        key = match.group(1).lower()
        val = sv_map.get(key)
        if val is None:
            return match.group(0)
        # If followed by %% (Valve's literal '%' suffix), strip trailing '%' from val to avoid '15%%'
        if match.group(2):
            return val.rstrip("%") + "%"
        return val

    def repl_brace_var(match: re.Match[str]) -> str:
        key = match.group(1).lower()
        return sv_map.get(key, match.group(0))

    # Resolve %var_name%%% (value + literal %) and %var_name%
    out = re.sub(r"%([a-zA-Z0-9_]+)%(%%)?", repl_pct_var, text)
    out = re.sub(r"\{s:([a-zA-Z0-9_]+)\}", repl_brace_var, out)
    out = out.replace("%%", "%")
    return _clean_html(out, keep_headings=keep_headings)


def _decode_behavior(behavior_str: str | int) -> str:
    try:
        bits = int(behavior_str)
    except Exception:
        return ""
    labels = []
    if bits & 2:
        labels.append("被动")
    if bits & 4:
        labels.append("无目标")
    if bits & 8:
        labels.append("单位目标")
    if bits & 16:
        labels.append("点目标")
    if bits & 32:
        labels.append("范围效果")
    if bits & 128:
        labels.append("持续施法")
    if bits & 512:
        labels.append("切换")
    if bits & 4096:
        labels.append("自动施法")
    if bits & 2048:
        labels.append("光环")
    return " / ".join(labels[:3])


def _parse_ability(
    raw_ab: dict[str, Any],
    hero_id: int,
    hero_name: str,
    icons_dir: Path,
    hero_sv_fallback: Optional[dict[str, str]] = None,
) -> AbilityInfo:
    internal = str(raw_ab.get("name", ""))
    sv_map: dict[str, str] = dict(hero_sv_fallback or {})
    sv_map_scepter: dict[str, str] = {}
    sv_map_shard: dict[str, str] = {}
    specials: list[SpecialValue] = []

    for sv in raw_ab.get("special_values", []) or []:
        sv_name = str(sv.get("name", "")).lower()
        is_pct = bool(sv.get("is_percentage", False))
        suffix = "%" if is_pct else ""

        vals = [float(x) for x in (sv.get("values_float") or [])]
        formatted = _fmt_float_list(vals, suffix)
        if sv_name and formatted:
            sv_map[sv_name] = formatted

        # Valve stores Scepter/Shard upgrades in values_scepter / values_shard and references
        # them in scepter_loc / shard_loc as BOTH %<sv_name>% AND %bonus_<sv_name>%!
        sc_vals = [float(x) for x in (sv.get("values_scepter") or [])]
        sc_fmt = _fmt_float_list(sc_vals, suffix)
        sc_abs = _fmt_float_list([abs(v) for v in sc_vals])
        if sv_name and sc_fmt:
            sv_map_scepter[sv_name] = sc_fmt
        if sv_name and sc_abs:
            sv_map_scepter[f"bonus_{sv_name}"] = sc_abs

        sh_vals = [float(x) for x in (sv.get("values_shard") or [])]
        sh_fmt = _fmt_float_list(sh_vals, suffix)
        sh_abs = _fmt_float_list([abs(v) for v in sh_vals])
        if sv_name and sh_fmt:
            sv_map_shard[sv_name] = sh_fmt
        if sv_name and sh_abs:
            sv_map_shard[f"bonus_{sv_name}"] = sh_abs

        heading = _clean_html(str(sv.get("heading_loc", ""))).rstrip("：:").strip()
        if heading and formatted:
            specials.append(SpecialValue(label=heading, values=formatted, is_percentage=is_pct))

    # Top-level cast point / channel time fallbacks
    cp_str = _fmt_float_list([float(x) for x in (raw_ab.get("cast_points") or [])])
    if cp_str:
        sv_map.setdefault("abilitycastpoint", cp_str)
        sv_map.setdefault("castpoint_tooltip", cp_str)
    ch_str = _fmt_float_list([float(x) for x in (raw_ab.get("channel_times") or [])])
    if ch_str:
        sv_map.setdefault("abilitychanneltime", ch_str)

    # Merge maps: desc falls back to shard/scepter when base values_float is [0]; Scepter/Shard override base
    desc_sv = {**sv_map_scepter, **sv_map_shard, **sv_map}
    scepter_sv = {**sv_map, **sv_map_scepter}
    shard_sv = {**sv_map, **sv_map_shard}

    cd_str = _fmt_float_list([float(x) for x in (raw_ab.get("cooldowns") or [])])
    if not cd_str and "abilitycooldown" in sv_map:
        cd_str = sv_map["abilitycooldown"]
    mana_str = _fmt_float_list([float(x) for x in (raw_ab.get("mana_costs") or [])])
    if not mana_str and "abilitymanacost" in sv_map:
        mana_str = sv_map["abilitymanacost"]

    desc = _resolve_placeholders(str(raw_ab.get("desc_loc", "")), desc_sv)
    lore = _clean_html(str(raw_ab.get("lore_loc", "")))
    notes = [_resolve_placeholders(str(n), desc_sv) for n in (raw_ab.get("notes_loc") or []) if str(n).strip()]

    has_scepter = bool(raw_ab.get("ability_has_scepter", False)) or bool(
        raw_ab.get("ability_is_granted_by_scepter", False)
    )
    has_shard = bool(raw_ab.get("ability_has_shard", False)) or bool(
        raw_ab.get("ability_is_granted_by_shard", False)
    )
    scepter_desc = _resolve_placeholders(str(raw_ab.get("scepter_loc", "")), scepter_sv) if has_scepter else ""
    shard_desc = _resolve_placeholders(str(raw_ab.get("shard_loc", "")), shard_sv) if has_shard else ""

    icon_file = icons_dir / "abilities" / f"{internal}.png"

    return AbilityInfo(
        id=int(raw_ab.get("id", 0)),
        internal_name=internal,
        name=_clean_html(str(raw_ab.get("name_loc", ""))) or internal,
        hero_id=hero_id,
        hero_name=hero_name,
        description=desc,
        lore=lore,
        notes=notes,
        cooldowns=cd_str,
        mana_costs=mana_str,
        damage_type=DAMAGE_TYPE_MAP.get(int(raw_ab.get("damage", 0)), ""),
        pierces_immunity=IMMUNITY_MAP.get(int(raw_ab.get("immunity", 0)), ""),
        dispellable=DISPELLABLE_MAP.get(int(raw_ab.get("dispellable", 0)), ""),
        behavior=_decode_behavior(raw_ab.get("behavior", 0)),
        special_values=specials,
        scepter_desc=scepter_desc,
        shard_desc=shard_desc,
        is_innate=bool(raw_ab.get("ability_is_innate", False)),
        is_granted_by_scepter=bool(raw_ab.get("ability_is_granted_by_scepter", False)),
        is_granted_by_shard=bool(raw_ab.get("ability_is_granted_by_shard", False)),
        icon_path=str(icon_file),
    )


def _parse_hero(raw_hero: dict[str, Any], english_name: str, icons_dir: Path) -> HeroInfo:
    hid = int(raw_hero["id"])
    internal = str(raw_hero.get("name", ""))
    short = internal.replace("npc_dota_hero_", "")
    hname = _clean_html(str(raw_hero.get("name_loc", ""))) or english_name or short

    # Collect hero-wide special values fallback + talent bonuses across all hero abilities
    all_raw_abilities = list(raw_hero.get("abilities", []) or [])
    for raw_fa in raw_hero.get("facet_abilities", []) or []:
        all_raw_abilities.extend(raw_fa.get("abilities", []) or [])

    hero_sv_fallback: dict[str, str] = {}
    talent_bonus_map: dict[str, dict[str, str]] = {}
    for raw_ab in all_raw_abilities:
        for sv in raw_ab.get("special_values", []) or []:
            sv_name = str(sv.get("name", "")).lower()
            is_pct = bool(sv.get("is_percentage", False))
            vals = [float(x) for x in (sv.get("values_float") or [])]
            fmt = _fmt_float_list(vals, "%" if is_pct else "")
            if sv_name and fmt:
                hero_sv_fallback.setdefault(sv_name, fmt)
            for bonus in sv.get("bonuses", []) or []:
                b_name = str(bonus.get("name", "")).strip()
                b_val = bonus.get("value")
                if b_name and b_val is not None:
                    fmt_v = _fmt_num(abs(float(b_val)))
                    entry = talent_bonus_map.setdefault(b_name, {})
                    entry[f"bonus_{sv_name}"] = fmt_v
                    entry[sv_name] = fmt_v
                    entry.setdefault("value", fmt_v)

    abilities: list[AbilityInfo] = []
    seen_ab: set[str] = set()
    for raw_ab in all_raw_abilities:
        ab = _parse_ability(raw_ab, hid, hname, icons_dir, hero_sv_fallback=hero_sv_fallback)
        if ab.internal_name and ab.internal_name not in seen_ab:
            seen_ab.add(ab.internal_name)
            abilities.append(ab)

    talents: list[str] = []
    for raw_t in raw_hero.get("talents", []) or []:
        t_internal = str(raw_t.get("name", "")).strip()
        t_sv_map: dict[str, str] = dict(talent_bonus_map.get(t_internal, {}))
        for sv in raw_t.get("special_values", []) or []:
            vals = [float(x) for x in (sv.get("values_float") or [])]
            f = _fmt_float_list(vals)
            if sv.get("name") and f:
                sv_k = str(sv["name"]).lower()
                t_sv_map[sv_k] = f
                t_sv_map.setdefault(f"bonus_{sv_k}", f)
        t_text = _resolve_placeholders(str(raw_t.get("name_loc", "")), t_sv_map)
        if t_text:
            talents.append(t_text)

    facets: list[FacetInfo] = []
    for raw_f in raw_hero.get("facets", []) or []:
        title = _clean_html(str(raw_f.get("title_loc", "")))
        desc = _clean_html(str(raw_f.get("description_loc", "")))
        if title:
            facets.append(FacetInfo(name=str(raw_f.get("name", "")), title=title, description=desc))

    portrait_file = icons_dir / "heroes" / f"{short}.png"
    icon_file = icons_dir / "hero_icons" / f"{short}.png"

    return HeroInfo(
        id=hid,
        internal_name=internal,
        short_name=short,
        name=hname,
        english_name=english_name or short,
        primary_attr=PRIMARY_ATTR_MAP.get(int(raw_hero.get("primary_attr", 0)), "全才"),
        attack_type=ATTACK_CAP_MAP.get(int(raw_hero.get("attack_capability", 1)), "近战"),
        base_health=int(raw_hero.get("max_health", 0)),
        base_mana=int(raw_hero.get("max_mana", 0)),
        damage_min=int(raw_hero.get("damage_min", 0)),
        damage_max=int(raw_hero.get("damage_max", 0)),
        armor=round(float(raw_hero.get("armor", 0.0)), 1),
        move_speed=int(raw_hero.get("movement_speed", 0)),
        attack_range=int(raw_hero.get("attack_range", 0)),
        str_base=int(raw_hero.get("str_base", 0)),
        str_gain=round(float(raw_hero.get("str_gain", 0.0)), 1),
        agi_base=int(raw_hero.get("agi_base", 0)),
        agi_gain=round(float(raw_hero.get("agi_gain", 0.0)), 1),
        int_base=int(raw_hero.get("int_base", 0)),
        int_gain=round(float(raw_hero.get("int_gain", 0.0)), 1),
        portrait_path=str(portrait_file),
        icon_path=str(icon_file),
        abilities=abilities,
        talents=talents,
        facets=facets,
    )


def _format_item_stat(heading: str, value_str: str) -> str:
    h = heading.strip()
    if h.startswith("+$"):
        token = h[1:].lower()
        label = ITEM_STAT_TOKENS.get(token, token.lstrip("$"))
        return f"+{value_str} {label}"
    if h.startswith("+"):
        return f"+{value_str} {h[1:].strip()}"
    if h.startswith("-$"):
        token = h[1:].lower()
        label = ITEM_STAT_TOKENS.get(token, token.lstrip("$"))
        return f"-{value_str} {label}"
    return f"{h.rstrip('：:')}：{value_str}"


def _parse_item(raw_it: dict[str, Any], english_name: str, icons_dir: Path) -> ItemInfo:
    iid = int(raw_it["id"])
    internal = str(raw_it.get("name", ""))
    short = internal[5:] if internal.startswith("item_") else internal
    name_zh = _clean_html(str(raw_it.get("name_loc", ""))) or english_name or short

    sv_map: dict[str, str] = {}
    stats: list[str] = []
    for sv in raw_it.get("special_values", []) or []:
        sv_name = str(sv.get("name", "")).lower()
        is_pct = bool(sv.get("is_percentage", False))
        vals = [float(x) for x in (sv.get("values_float") or [])]
        formatted = _fmt_float_list(vals, "%" if is_pct else "")
        if sv_name and formatted:
            sv_map[sv_name] = formatted
        heading = _clean_html(str(sv.get("heading_loc", ""))).strip()
        if heading and formatted:
            stats.append(_format_item_stat(heading, formatted))

    cd_str = _fmt_float_list([float(x) for x in (raw_it.get("cooldowns") or [])])
    if not cd_str and "abilitycooldown" in sv_map:
        cd_str = sv_map["abilitycooldown"]
    mana_str = _fmt_float_list([float(x) for x in (raw_it.get("mana_costs") or [])])
    if not mana_str and "abilitymanacost" in sv_map:
        mana_str = sv_map["abilitymanacost"]

    desc = _resolve_placeholders(str(raw_it.get("desc_loc", "")), sv_map, keep_headings=True)
    lore = _clean_html(str(raw_it.get("lore_loc", "")))
    notes = [_resolve_placeholders(str(n), sv_map) for n in (raw_it.get("notes_loc") or []) if str(n).strip()]

    raw_tier = raw_it.get("item_neutral_tier", -1)
    tier_val = int(raw_tier) if raw_tier is not None else -1
    if tier_val < 0 or tier_val > 5:
        tier_val = -1

    return ItemInfo(
        id=iid,
        internal_name=internal,
        short_name=short,
        name=name_zh,
        english_name=english_name or short,
        cost=int(raw_it.get("item_cost", 0) or 0),
        neutral_tier=tier_val,
        description=desc,
        lore=lore,
        notes=notes,
        cooldowns=cd_str,
        mana_costs=mana_str,
        stats=stats,
        icon_path=str(icons_dir / "items" / f"{short}.png"),
    )


def _ability_to_dict(a: AbilityInfo) -> dict[str, Any]:
    return {
        "id": a.id,
        "internal_name": a.internal_name,
        "name": a.name,
        "hero_id": a.hero_id,
        "hero_name": a.hero_name,
        "description": a.description,
        "lore": a.lore,
        "notes": a.notes,
        "cooldowns": a.cooldowns,
        "mana_costs": a.mana_costs,
        "damage_type": a.damage_type,
        "pierces_immunity": a.pierces_immunity,
        "dispellable": a.dispellable,
        "behavior": a.behavior,
        "special_values": [
            {"label": sv.label, "values": sv.values, "is_percentage": sv.is_percentage}
            for sv in a.special_values
        ],
        "scepter_desc": a.scepter_desc,
        "shard_desc": a.shard_desc,
        "is_innate": a.is_innate,
        "is_granted_by_scepter": a.is_granted_by_scepter,
        "is_granted_by_shard": a.is_granted_by_shard,
    }


def _ability_from_dict(a: dict[str, Any], hero_id: int, hero_name: str, icons_dir: Path) -> AbilityInfo:
    return AbilityInfo(
        id=a["id"],
        internal_name=a["internal_name"],
        name=a["name"],
        hero_id=a.get("hero_id", hero_id),
        hero_name=a.get("hero_name", hero_name),
        description=a.get("description", ""),
        lore=a.get("lore", ""),
        notes=a.get("notes", []),
        cooldowns=a.get("cooldowns", ""),
        mana_costs=a.get("mana_costs", ""),
        damage_type=a.get("damage_type", ""),
        pierces_immunity=a.get("pierces_immunity", ""),
        dispellable=a.get("dispellable", ""),
        behavior=a.get("behavior", ""),
        special_values=[
            SpecialValue(sv["label"], sv["values"], sv.get("is_percentage", False))
            for sv in a.get("special_values", [])
        ],
        scepter_desc=a.get("scepter_desc", ""),
        shard_desc=a.get("shard_desc", ""),
        is_innate=a.get("is_innate", False),
        is_granted_by_scepter=a.get("is_granted_by_scepter", False),
        is_granted_by_shard=a.get("is_granted_by_shard", False),
        icon_path=str(icons_dir / "abilities" / f"{a['internal_name']}.png"),
    )


def _hero_to_dict(h: HeroInfo) -> dict[str, Any]:
    return {
        "id": h.id,
        "internal_name": h.internal_name,
        "short_name": h.short_name,
        "name": h.name,
        "english_name": h.english_name,
        "primary_attr": h.primary_attr,
        "attack_type": h.attack_type,
        "base_health": h.base_health,
        "base_mana": h.base_mana,
        "damage_min": h.damage_min,
        "damage_max": h.damage_max,
        "armor": h.armor,
        "move_speed": h.move_speed,
        "attack_range": h.attack_range,
        "str_base": h.str_base,
        "str_gain": h.str_gain,
        "agi_base": h.agi_base,
        "agi_gain": h.agi_gain,
        "int_base": h.int_base,
        "int_gain": h.int_gain,
        "talents": h.talents,
        "facets": [{"name": f.name, "title": f.title, "description": f.description} for f in h.facets],
        "abilities": [
            {
                "id": a.id,
                "internal_name": a.internal_name,
                "name": a.name,
                "hero_id": a.hero_id,
                "hero_name": a.hero_name,
                "description": a.description,
                "lore": a.lore,
                "notes": a.notes,
                "cooldowns": a.cooldowns,
                "mana_costs": a.mana_costs,
                "damage_type": a.damage_type,
                "pierces_immunity": a.pierces_immunity,
                "dispellable": a.dispellable,
                "behavior": a.behavior,
                "special_values": [
                    {"label": sv.label, "values": sv.values, "is_percentage": sv.is_percentage}
                    for sv in a.special_values
                ],
                "scepter_desc": a.scepter_desc,
                "shard_desc": a.shard_desc,
                "is_innate": a.is_innate,
                "is_granted_by_scepter": a.is_granted_by_scepter,
                "is_granted_by_shard": a.is_granted_by_shard,
            }
            for a in h.abilities
        ],
    }


def _hero_from_dict(d: dict[str, Any], icons_dir: Path) -> HeroInfo:
    short = d["short_name"]
    abilities = [
        AbilityInfo(
            id=a["id"],
            internal_name=a["internal_name"],
            name=a["name"],
            hero_id=a["hero_id"],
            hero_name=a["hero_name"],
            description=a["description"],
            lore=a.get("lore", ""),
            notes=a.get("notes", []),
            cooldowns=a.get("cooldowns", ""),
            mana_costs=a.get("mana_costs", ""),
            damage_type=a.get("damage_type", ""),
            pierces_immunity=a.get("pierces_immunity", ""),
            dispellable=a.get("dispellable", ""),
            behavior=a.get("behavior", ""),
            special_values=[
                SpecialValue(sv["label"], sv["values"], sv.get("is_percentage", False))
                for sv in a.get("special_values", [])
            ],
            scepter_desc=a.get("scepter_desc", ""),
            shard_desc=a.get("shard_desc", ""),
            is_innate=a.get("is_innate", False),
            is_granted_by_scepter=a.get("is_granted_by_scepter", False),
            is_granted_by_shard=a.get("is_granted_by_shard", False),
            icon_path=str(icons_dir / "abilities" / f"{a['internal_name']}.png"),
        )
        for a in d.get("abilities", [])
    ]
    facets = [
        FacetInfo(f.get("name", ""), f.get("title", ""), f.get("description", ""))
        for f in d.get("facets", [])
    ]
    return HeroInfo(
        id=d["id"],
        internal_name=d["internal_name"],
        short_name=short,
        name=d["name"],
        english_name=d.get("english_name", short),
        primary_attr=d.get("primary_attr", "全才"),
        attack_type=d.get("attack_type", "近战"),
        base_health=d.get("base_health", 0),
        base_mana=d.get("base_mana", 0),
        damage_min=d.get("damage_min", 0),
        damage_max=d.get("damage_max", 0),
        armor=d.get("armor", 0.0),
        move_speed=d.get("move_speed", 0),
        attack_range=d.get("attack_range", 0),
        str_base=d.get("str_base", 0),
        str_gain=d.get("str_gain", 0.0),
        agi_base=d.get("agi_base", 0),
        agi_gain=d.get("agi_gain", 0.0),
        int_base=d.get("int_base", 0),
        int_gain=d.get("int_gain", 0.0),
        portrait_path=str(icons_dir / "heroes" / f"{short}.png"),
        icon_path=str(icons_dir / "hero_icons" / f"{short}.png"),
        abilities=abilities,
        talents=d.get("talents", []),
        facets=facets,
    )


def _item_to_dict(it: ItemInfo) -> dict[str, Any]:
    return {
        "id": it.id,
        "internal_name": it.internal_name,
        "short_name": it.short_name,
        "name": it.name,
        "english_name": it.english_name,
        "cost": it.cost,
        "neutral_tier": it.neutral_tier,
        "description": it.description,
        "lore": it.lore,
        "notes": it.notes,
        "cooldowns": it.cooldowns,
        "mana_costs": it.mana_costs,
        "stats": it.stats,
    }


def _item_from_dict(d: dict[str, Any], icons_dir: Path) -> ItemInfo:
    short = d["short_name"]
    raw_tier = int(d.get("neutral_tier", -1))
    tier_val = raw_tier if 0 <= raw_tier <= 5 else -1
    return ItemInfo(
        id=d["id"],
        internal_name=d["internal_name"],
        short_name=short,
        name=d["name"],
        english_name=d.get("english_name", short),
        cost=d.get("cost", 0),
        neutral_tier=tier_val,
        description=d.get("description", ""),
        lore=d.get("lore", ""),
        notes=d.get("notes", []),
        cooldowns=d.get("cooldowns", ""),
        mana_costs=d.get("mana_costs", ""),
        stats=d.get("stats", []),
        icon_path=str(icons_dir / "items" / f"{short}.png"),
    )


class Dota2DataStore:
    """Manages local JSON cache, icon downloads, and precomputed visual indices for Dota 2."""

    def __init__(self) -> None:
        self.root = get_game_data_dir("dota2")
        self.icons_dir = self.root / "icons"
        (self.icons_dir / "heroes").mkdir(parents=True, exist_ok=True)
        (self.icons_dir / "heroes_alt").mkdir(parents=True, exist_ok=True)
        (self.icons_dir / "heroes_custom").mkdir(parents=True, exist_ok=True)
        (self.icons_dir / "hero_icons").mkdir(parents=True, exist_ok=True)
        (self.icons_dir / "abilities").mkdir(parents=True, exist_ok=True)
        (self.icons_dir / "abilities_alt").mkdir(parents=True, exist_ok=True)
        (self.icons_dir / "neutral_abilities").mkdir(parents=True, exist_ok=True)
        (self.icons_dir / "items").mkdir(parents=True, exist_ok=True)
        (self.icons_dir / "items_alt").mkdir(parents=True, exist_ok=True)

        self.db_json_path = self.root / "dota2_heroes_zh.json"
        self.items_json_path = self.root / "dota2_items_zh.json"
        self.neutral_abilities_json_path = self.root / "dota2_neutral_abilities_zh.json"
        self.sync_meta_path = self.root / "sync_meta.json"
        self.ability_index_path = self.root / "ability_index.npz"
        self.neutral_ability_index_path = self.root / "neutral_ability_index.npz"
        self.hero_index_path = self.root / "hero_index.npz"
        self.item_index_path = self.root / "item_index.npz"
        self.item_cd_index_path = self.root / "item_cd_index.npz"

        self.heroes: dict[int, HeroInfo] = {}
        self.abilities_by_key: dict[str, AbilityInfo] = {}
        self.neutral_abilities: dict[str, AbilityInfo] = {}
        self.items_by_short: dict[str, ItemInfo] = {}
        self.ability_index = FeatureIndex()
        self.neutral_ability_index = FeatureIndex()
        self.hero_index = FeatureIndex()
        self.item_index = FeatureIndex()
        # Cooldown-immune item Sobel-gradient + residual-hue index (44x32)
        self.item_cd_keys: list[str] = []
        self.item_cd_gx: Optional[np.ndarray] = None
        self.item_cd_gy: Optional[np.ndarray] = None
        self.item_cd_chr: Optional[np.ndarray] = None
        # Dedicated 40x40 circular Neutral Item templates (both full 88x64 Panorama-fit & 64x64 square crop)
        self.neutral_circ_keys: list[str] = []
        self.neutral_circ_rgb: Optional[np.ndarray] = None
        self.neutral_circ_gx: Optional[np.ndarray] = None
        self.neutral_circ_gy: Optional[np.ndarray] = None

    def is_ready(self) -> bool:
        return (
            self.db_json_path.exists()
            and self.ability_index_path.exists()
            and self.hero_index_path.exists()
        )

    def get_sync_meta(self) -> dict[str, Any]:
        if not self.sync_meta_path.exists():
            return {}
        try:
            data = json.loads(self.sync_meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_sync_meta(self) -> None:
        meta = {
            "hero_ids": sorted(int(k) for k in self.heroes.keys()),
            "item_ids": sorted(int(it.id) for it in self.items_by_short.values()),
            "last_synced_ts": int(time.time()),
            "hero_count": len(self.heroes),
            "item_count": len(self.items_by_short),
        }
        try:
            self.sync_meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def check_for_updates(self, max_age_days: float = 7.0) -> tuple[bool, str, bool]:
        """Fast (<1s) official Valve Dota 2 hero/item list check + periodic icon refresh.

        - Detects newly released heroes or newly added items immediately by comparing live ID sets.
        - Periodically (every 7 days) refreshes official icons (catches reworked ability/item icons)
          and checks Liquipedia for newly released Arcana/Persona/Immortal icons while 100% preserving
          user-learned custom portraits in icons/heroes_custom/.
        """
        meta = self.get_sync_meta()
        saved_hids = set(int(x) for x in (meta.get("hero_ids") or [])) or set(int(k) for k in self.heroes.keys())
        saved_iids = set(int(x) for x in (meta.get("item_ids") or [])) or set(
            int(it.id) for it in self.items_by_short.values()
        )
        last_ts = float(meta.get("last_synced_ts", 0) or 0)
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        try:
            with httpx.Client(headers=headers, timeout=8.0, follow_redirects=True) as client:
                rh = client.get(HERO_LIST_URL)
                rh.raise_for_status()
                live_hids = {int(h["id"]) for h in rh.json()["result"]["data"]["heroes"]}

                ri = client.get(ITEM_LIST_URL)
                ri.raise_for_status()
                raw_items = ri.json()["result"]["data"]["itemabilities"]
                live_iids = {
                    int(it["id"])
                    for it in raw_items
                    if it.get("name_loc")
                    and not str(it.get("name", "")).startswith("item_recipe_")
                    and not str(it.get("name", "")).startswith("item_river_painter")
                }
        except Exception:
            return False, "", False

        new_h = len(live_hids - saved_hids)
        new_i = len(live_iids - saved_iids)
        if new_h > 0 or new_i > 0:
            parts: list[str] = []
            if new_h > 0:
                parts.append(f"+{new_h} 新英雄")
            if new_i > 0:
                parts.append(f"+{new_i} 新装备")
            return True, f"检测到 Dota 2 官方更新（{' / '.join(parts)}）", True

        if last_ts > 0 and (time.time() - last_ts) >= max_age_days * 86400.0:
            return True, "例行检查 Dota 2 最新技能/装备图标与至宝/不朽饰品", True

        return False, "", False

    def load(self) -> bool:
        if not self.db_json_path.exists():
            return False
        try:
            raw_list = json.loads(self.db_json_path.read_text(encoding="utf-8"))
            self.heroes.clear()
            self.abilities_by_key.clear()
            for item in raw_list:
                h = _hero_from_dict(item, self.icons_dir)
                self.heroes[h.id] = h
                for ab in h.abilities:
                    self.abilities_by_key[f"{h.id}:{ab.internal_name}"] = ab

            self.items_by_short.clear()
            if self.items_json_path.exists():
                raw_items = json.loads(self.items_json_path.read_text(encoding="utf-8"))
                for d in raw_items:
                    it = _item_from_dict(d, self.icons_dir)
                    self.items_by_short[it.short_name] = it

            self.neutral_abilities.clear()
            if self.neutral_abilities_json_path.exists():
                raw_neut = json.loads(self.neutral_abilities_json_path.read_text(encoding="utf-8"))
                for d in raw_neut:
                    ab = _ability_from_dict(d, 0, "中立野怪", self.icons_dir)
                    ab.icon_path = str(self.icons_dir / "neutral_abilities" / f"{ab.internal_name}.png")
                    self.neutral_abilities[ab.internal_name] = ab

            ab_ok = self.ability_index.load_npz(self.ability_index_path)
            h_ok = self.hero_index.load_npz(self.hero_index_path)
            it_ok = self.item_index.load_npz(self.item_index_path) if self.items_by_short else True
            cd_ok = self._load_item_cd_index() if self.items_by_short else True
            na_ok = (
                self.neutral_ability_index.load_npz(self.neutral_ability_index_path)
                if self.neutral_abilities
                else True
            )
            # Verify descriptor dimensions match current engine version; auto-rebuild if stale
            dim_ok = (
                (self.hero_index.matrix is not None and self.hero_index.matrix.shape[1] == 1350)
                and (self.ability_index.matrix is not None and self.ability_index.matrix.shape[1] == 1728)
                and (
                    not self.items_by_short
                    or (self.item_index.matrix is not None and self.item_index.matrix.shape[1] == 1560)
                )
            )
            if not (ab_ok and h_ok and it_ok and dim_ok):
                self.rebuild_indices()
            elif not cd_ok:
                self.rebuild_item_cd_index_only()
            if self.neutral_abilities and (
                not na_ok
                or self.neutral_ability_index.matrix is None
                or self.neutral_ability_index.matrix.shape[1] != 1728
            ):
                self.rebuild_neutral_ability_index()
            self._build_neutral_circ_index()
            return len(self.heroes) > 0
        except Exception:
            return False

    def get_custom_icon_counts(self) -> tuple[int, int, int]:
        """Return (custom_hero_icons, custom_ability_icons, custom_item_icons) on disk."""
        h_alt = len(list((self.icons_dir / "heroes_alt").glob("*.png")))
        h_usr = len(list((self.icons_dir / "heroes_custom").glob("*.png")))
        ab_alt = len(list((self.icons_dir / "abilities_alt").glob("*.png")))
        it_alt = len(list((self.icons_dir / "items_alt").glob("*.png")))
        return h_alt + h_usr, ab_alt, it_alt

    def _collect_hero_entries(self) -> list[tuple[str, Any]]:
        hero_entries: list[tuple[str, Any]] = []
        for hero in self.heroes.values():
            p_img = load_image_unicode(hero.portrait_path)
            if p_img is not None:
                hero_entries.append((str(hero.id), compute_hero_face_zncc(p_img)))
                hero_entries.append(
                    (
                        str(hero.id),
                        compute_hero_face_zncc(compute_cooldown_variant(p_img)),
                    )
                )

        # Custom Arcana / Persona / user-learned TopBar portraits
        for subdir in ("heroes_alt", "heroes_custom"):
            d = self.icons_dir / subdir
            if not d.exists():
                continue
            for p in d.glob("*.png"):
                parts = p.stem.split("__")
                if not parts or not parts[0].isdigit():
                    continue
                hid = int(parts[0])
                if hid not in self.heroes:
                    continue
                img = load_image_unicode(p)
                if img is None:
                    continue
                hero_entries.append((str(hid), compute_hero_face_zncc(img)))
                hero_entries.append(
                    (
                        str(hid),
                        compute_hero_face_zncc(compute_cooldown_variant(img)),
                    )
                )
        return hero_entries

    def _load_item_cd_index(self) -> bool:
        if not self.item_cd_index_path.exists():
            return False
        try:
            data = np.load(self.item_cd_index_path, allow_pickle=False)
            keys = [str(k) for k in data["keys"].tolist()]
            gx = data["gx"].astype(np.float32)
            gy = data["gy"].astype(np.float32)
            ch = data["chrom"].astype(np.float32)
            if len(keys) == 0 or gx.shape != (len(keys), 1408) or gy.shape != (len(keys), 1408):
                return False
            self.item_cd_keys = keys
            self.item_cd_gx = gx
            self.item_cd_gy = gy
            self.item_cd_chr = ch
            return True
        except Exception:
            return False

    def _collect_item_paths_map(self) -> dict[str, list[Path]]:
        custom_item_files_by_short: dict[str, list[Path]] = {}
        it_alt_dir = self.icons_dir / "items_alt"
        if it_alt_dir.exists():
            for p in it_alt_dir.glob("*.png"):
                parts = p.stem.split("__")
                if len(parts) < 2:
                    continue
                sh = parts[0]
                custom_item_files_by_short.setdefault(sh, []).append(p)
                if sh == "dagon":
                    for lv in ("dagon_2", "dagon_3", "dagon_4", "dagon_5"):
                        custom_item_files_by_short.setdefault(lv, []).append(p)
                elif sh == "travel_boots":
                    custom_item_files_by_short.setdefault("travel_boots_2", []).append(p)

        out: dict[str, list[Path]] = {}
        for short, it in self.items_by_short.items():
            paths = [Path(it.icon_path)]
            for variant_name in EXTRA_ITEM_ICON_VARIANTS.get(short, []):
                vp = self.icons_dir / "items" / f"{variant_name}.png"
                if vp.exists():
                    paths.append(vp)
            paths.extend(custom_item_files_by_short.get(short, []))
            out[short] = paths
        return out

    def _build_neutral_circ_index(self) -> None:
        """Build fast in-memory 40x40 circular templates for all Dota 2 Neutral Items (< 30ms)."""
        if not self.items_by_short:
            return
        keys: list[str] = []
        rgb_list: list[np.ndarray] = []
        gx_list: list[np.ndarray] = []
        gy_list: list[np.ndarray] = []
        paths_map = self._collect_item_paths_map()
        sz = 40

        for short, it in self.items_by_short.items():
            if not (0 <= it.neutral_tier <= 5):
                continue
            for p in paths_map.get(short, [Path(it.icon_path)]):
                img = load_image_unicode(p)
                if img is None:
                    continue
                ih, iw = img.shape[:2]
                sq = img[:, (iw - ih) // 2 : (iw - ih) // 2 + ih] if iw > ih else img
                # Index BOTH full 88x64 Panorama-fit AND center 64x64 square crop!
                for base in (img, sq):
                    tr = cv2.resize(base, (sz, sz), interpolation=cv2.INTER_AREA)
                    tg = cv2.cvtColor(tr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    keys.append(short)
                    rgb_list.append(tr.astype(np.float32))
                    gx_list.append(cv2.Sobel(tg, cv2.CV_32F, 1, 0, ksize=3).ravel())
                    gy_list.append(cv2.Sobel(tg, cv2.CV_32F, 0, 1, ksize=3).ravel())

        if keys:
            self.neutral_circ_keys = keys
            self.neutral_circ_rgb = np.stack(rgb_list, axis=0).astype(np.float32)
            self.neutral_circ_gx = np.stack(gx_list, axis=0).astype(np.float32)
            self.neutral_circ_gy = np.stack(gy_list, axis=0).astype(np.float32)
        else:
            self.neutral_circ_keys = []
            self.neutral_circ_rgb = None
            self.neutral_circ_gx = None
            self.neutral_circ_gy = None

    def rebuild_item_cd_index_only(self) -> None:
        """Build & save shadow/digit-immune 44x32 Sobel + residual-hue index for cooldown items (<0.3s)."""
        keys: list[str] = []
        gx_list: list[np.ndarray] = []
        gy_list: list[np.ndarray] = []
        chr_list: list[np.ndarray] = []

        for short, paths in self._collect_item_paths_map().items():
            for p in paths:
                img = load_image_unicode(p)
                if img is None:
                    continue
                tr = cv2.resize(img, (44, 32), interpolation=cv2.INTER_AREA)
                tg = cv2.cvtColor(tr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                gx = cv2.Sobel(tg, cv2.CV_32F, 1, 0, ksize=3).ravel()
                gy = cv2.Sobel(tg, cv2.CV_32F, 0, 1, ksize=3).ravel()
                tf = tr.astype(np.float32)
                tm = tg > 30
                if int(tm.sum()) > 20:
                    c = np.array(
                        [
                            float((tf[:, :, 2] - tf[:, :, 1])[tm].mean()),
                            float((tf[:, :, 2] - tf[:, :, 0])[tm].mean()),
                            float((tf[:, :, 1] - tf[:, :, 0])[tm].mean()),
                        ],
                        dtype=np.float32,
                    )
                    cn = float(np.linalg.norm(c))
                    c = c / cn if cn > 2.0 else np.zeros(3, dtype=np.float32)
                else:
                    c = np.zeros(3, dtype=np.float32)
                keys.append(short)
                gx_list.append(gx)
                gy_list.append(gy)
                chr_list.append(c)

        if keys:
            self.item_cd_keys = keys
            self.item_cd_gx = np.stack(gx_list).astype(np.float32)
            self.item_cd_gy = np.stack(gy_list).astype(np.float32)
            self.item_cd_chr = np.stack(chr_list).astype(np.float32)
            np.savez_compressed(
                self.item_cd_index_path,
                keys=np.asarray(keys),
                gx=self.item_cd_gx.astype(np.float16),
                gy=self.item_cd_gy.astype(np.float16),
                chrom=self.item_cd_chr,
            )

    def rebuild_hero_index_only(self) -> None:
        """Fast (<150ms) rebuild of only hero_index.npz (e.g. after auto-learning a custom portrait)."""
        hero_entries = self._collect_hero_entries()
        if hero_entries:
            self.hero_index.build(hero_entries)
            self.hero_index.save_npz(self.hero_index_path)

    def save_custom_hero_portrait(
        self,
        hero_id: int,
        img_bgr: np.ndarray,
        rebuild: bool = True,
    ) -> bool:
        """Auto-learn a user-confirmed alive TopBar custom portrait (Arcana/Persona) into heroes_custom."""
        if hero_id not in self.heroes or img_bgr is None or img_bgr.size == 0:
            return False
        h, w = img_bgr.shape[:2]
        if h < 14 or w < 22:
            return False
        # Skip grayscale dead portraits so we never pollute the index with desaturated death frames
        inner = img_bgr[int(h * 0.14) : int(h * 0.76), int(w * 0.08) : int(w * 0.92)]
        if inner.size == 0:
            return False
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        if float(hsv[:, :, 1].mean()) < 35.0:
            return False

        norm_img = cv2.resize(img_bgr, (128, 72), interpolation=cv2.INTER_AREA if w > 128 else cv2.INTER_LINEAR)
        ok, buf = cv2.imencode(".png", norm_img)
        if not ok:
            return False
        raw_bytes = buf.tobytes()
        digest = hashlib.md5(raw_bytes).hexdigest()[:10]
        target = self.icons_dir / "heroes_custom" / f"{hero_id}__{digest}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw_bytes)
        if rebuild:
            self.rebuild_hero_index_only()
        return True

    def sync_custom_icons(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force: bool = False,
    ) -> tuple[int, int, int]:
        """Download all Arcana/Persona/Immortal Hero, Item, and Ability icons from Liquipedia Commons."""
        from src.games.dota2.custom_icons_sync import sync_all_custom_icons

        return sync_all_custom_icons(
            heroes=self.heroes,
            items_by_short=self.items_by_short,
            icons_dir=self.icons_dir,
            progress_cb=progress_cb,
            force=force,
        )

    def rebuild_indices(self, progress_cb: Optional[Callable[[int, int, str], None]] = None) -> None:
        """Compute anti-cooldown feature descriptors for heroes, abilities, and items (default + Arcana/Persona/Immortal)."""
        ab_entries: list[tuple[str, Any]] = []
        hero_entries = self._collect_hero_entries()
        item_entries: list[tuple[str, Any]] = []

        all_heroes = list(self.heroes.values())
        total = max(1, len(all_heroes))
        for idx, hero in enumerate(all_heroes, start=1):
            if progress_cb and (idx % 16 == 0 or idx == total):
                progress_cb(idx, total, f"构建英雄与技能视觉索引 ({idx}/{total})...")

            for ab in hero.abilities:
                a_img = load_image_unicode(ab.icon_path)
                if a_img is None:
                    continue
                key = f"{hero.id}:{ab.internal_name}"
                ab_entries.append((key, compute_ability_zncc_descriptor(a_img)))
                ab_entries.append(
                    (
                        key,
                        compute_ability_zncc_descriptor(compute_cooldown_variant(a_img)),
                    )
                )

        # Custom Arcana / Persona / Immortal ability icons
        ab_alt_dir = self.icons_dir / "abilities_alt"
        if ab_alt_dir.exists():
            alt_files = list(ab_alt_dir.glob("*.png"))
            tot_alt = len(alt_files)
            for idx_alt, p in enumerate(alt_files, start=1):
                if progress_cb and (idx_alt % 120 == 0 or idx_alt == tot_alt):
                    progress_cb(idx_alt, max(1, tot_alt), f"索引至宝/不朽替换技能图标 ({idx_alt}/{tot_alt})...")
                parts = p.stem.split("__")
                if len(parts) < 3 or not parts[0].isdigit():
                    continue
                key = f"{parts[0]}:{parts[1]}"
                if key not in self.abilities_by_key:
                    continue
                a_img = load_image_unicode(p)
                if a_img is None:
                    continue
                ab_entries.append((key, compute_ability_zncc_descriptor(a_img)))
                ab_entries.append(
                    (
                        key,
                        compute_ability_zncc_descriptor(compute_cooldown_variant(a_img)),
                    )
                )

        # Build item visual index (inner-80% RGB-ZNCC, normal + darkened cooldown + state variants + custom overrides)
        for short, paths_to_index in self._collect_item_paths_map().items():
            for p in paths_to_index:
                i_img = load_image_unicode(p)
                if i_img is None:
                    continue
                item_entries.append((short, compute_item_zncc_descriptor(i_img, inner_crop=0.10)))
                item_entries.append(
                    (
                        short,
                        compute_item_zncc_descriptor(compute_cooldown_variant(i_img), inner_crop=0.10),
                    )
                )

        self.ability_index.build(ab_entries)
        self.hero_index.build(hero_entries)
        self.item_index.build(item_entries)
        self.ability_index.save_npz(self.ability_index_path)
        self.hero_index.save_npz(self.hero_index_path)
        if item_entries:
            self.item_index.save_npz(self.item_index_path)
            self.rebuild_item_cd_index_only()
        if self.neutral_abilities:
            self.rebuild_neutral_ability_index()
        self._build_neutral_circ_index()

    def rebuild_neutral_ability_index(self) -> int:
        """Build 24x24 inner-cropped RGB-ZNCC index (normal + darkened CD) for neutral creep abilities."""
        entries: list[tuple[str, np.ndarray]] = []
        for nm, ab in self.neutral_abilities.items():
            img = load_image_unicode(ab.icon_path)
            if img is None:
                continue
            entries.append((nm, compute_ability_zncc_descriptor(img)))
            entries.append((nm, compute_ability_zncc_descriptor(compute_cooldown_variant(img))))
        self.neutral_ability_index.build(entries)
        if entries:
            self.neutral_ability_index.save_npz(self.neutral_ability_index_path)
        return len(entries)

    def sync_neutral_and_sub_abilities(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force_icons: bool = False,
    ) -> tuple[int, int]:
        """Inject permanent missing 5/6-slot hero sub-abilities & sync ALL neutral creep skills (for Doom D/F).

        Returns (injected_sub_count, neutral_ability_count).
        """
        headers = {"User-Agent": "Dota2StreamSkillHelper/1.0 (local desktop viewer overlay; polite cache)"}
        injected = 0

        def _fetch_ab_raw(aid: int, en: bool = False) -> Optional[dict[str, Any]]:
            url = (ABILITY_DATA_EN_URL if en else ABILITY_DATA_URL).format(ability_id=aid)
            try:
                with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as c:
                    r = c.get(url)
                    if r.status_code != 200:
                        return None
                    arr = r.json().get("result", {}).get("data", {}).get("abilities") or []
                    return arr[0] if arr else None
            except Exception:
                return None

        def _download_steam_icon(internal_name: str, target: Path) -> bool:
            if target.exists() and not force_icons and target.stat().st_size > 200:
                return True
            target.parent.mkdir(parents=True, exist_ok=True)
            with httpx.Client(headers=headers, timeout=12.0, follow_redirects=True) as c:
                for base in CDN_BASES:
                    try:
                        r = c.get(f"{base}/abilities/{internal_name}.png")
                        if r.status_code == 200 and len(r.content) > 200:
                            target.write_bytes(r.content)
                            return True
                    except Exception:
                        continue
            return False

        # 1) Inject missing permanent sub-abilities (e.g. Puck 灵动之翼, TA 触发陷阱, Spectre 空降, SF 影压2/3)
        by_short = {h.short_name: h for h in self.heroes.values()}
        heroes_dirty = False
        for h_short, sub_specs in PERMANENT_HERO_SUB_ABILITIES.items():
            hero = by_short.get(h_short)
            if hero is None:
                continue
            existing = {a.internal_name for a in hero.abilities}
            for ab_name, aid, ins_idx in sub_specs:
                icon_p = self.icons_dir / "abilities" / f"{ab_name}.png"
                if ab_name not in existing:
                    raw_ab = _fetch_ab_raw(aid, en=False)
                    if raw_ab is not None:
                        ab = _parse_ability(raw_ab, hero.id, hero.name, self.icons_dir)
                        # Insert at exact HUD slot position among non-innate abilities
                        non_inn_pos = [
                            i
                            for i, a in enumerate(hero.abilities)
                            if not a.is_innate and not a.is_granted_by_scepter and not a.is_granted_by_shard
                        ]
                        insert_at = non_inn_pos[ins_idx] if ins_idx < len(non_inn_pos) else len(hero.abilities)
                        hero.abilities.insert(insert_at, ab)
                        self.abilities_by_key[f"{hero.id}:{ab.internal_name}"] = ab
                        existing.add(ab.internal_name)
                        heroes_dirty = True
                        injected += 1
                _download_steam_icon(ab_name, icon_p)

        if heroes_dirty:
            self.db_json_path.write_text(
                json.dumps([_hero_to_dict(h) for h in self.heroes.values()], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        # 2) Sync ALL neutral creep abilities from Valve official Chinese abilitylist + abilitydata
        try:
            with httpx.Client(headers=headers, timeout=18.0, follow_redirects=True) as c:
                al_resp = c.get(ABILITY_LIST_URL)
                al_resp.raise_for_status()
                raw_list = al_resp.json().get("result", {}).get("data", {}).get("itemabilities") or []
        except Exception:
            raw_list = []

        neut_targets: list[tuple[int, str]] = []
        for entry in raw_list:
            nm = str(entry.get("name", ""))
            loc = str(entry.get("name_loc", "")).strip()
            if not loc or nm.startswith("special_bonus"):
                continue
            if any(nm.startswith(pref) for pref in NEUTRAL_ABILITY_PREFIXES):
                neut_targets.append((int(entry["id"]), nm))

        if neut_targets:
            parsed_neut: list[tuple[AbilityInfo, str]] = []

            def _fetch_one_neut(pair: tuple[int, str]) -> Optional[tuple[AbilityInfo, str]]:
                aid, nm = pair
                raw_zh = _fetch_ab_raw(aid, en=False)
                if raw_zh is None:
                    return None
                ab = _parse_ability(raw_zh, 0, "中立野怪", self.icons_dir)
                ab.icon_path = str(self.icons_dir / "neutral_abilities" / f"{ab.internal_name}.png")
                en_name = ""
                if not _download_steam_icon(ab.internal_name, Path(ab.icon_path)):
                    raw_en = _fetch_ab_raw(aid, en=True)
                    if raw_en:
                        en_name = _clean_html(str(raw_en.get("name_loc", ""))).strip()
                return ab, en_name

            with ThreadPoolExecutor(max_workers=12) as pool:
                futs = [pool.submit(_fetch_one_neut, pair) for pair in neut_targets]
                for i_done, fut in enumerate(as_completed(futs), start=1):
                    res = fut.result()
                    if res is not None:
                        parsed_neut.append(res)
                    if progress_cb and (i_done % 15 == 0 or i_done == len(neut_targets)):
                        progress_cb(i_done, len(neut_targets), f"同步中立野怪技能 ({i_done}/{len(neut_targets)})...")

            # Fallback for 7.31-7.38 newer neutral creep icons missing on Steam CDN via Liquipedia Commons
            missing_icon_items = [(ab, en) for ab, en in parsed_neut if not Path(ab.icon_path).exists() and en]
            if missing_icon_items:
                lq_api = "https://liquipedia.net/commons/api.php"
                with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as c:
                    for ab, en_name in missing_icon_items:
                        try:
                            sr = c.get(
                                lq_api,
                                params={
                                    "action": "query",
                                    "list": "search",
                                    "srsearch": f"Dota 2 {en_name} abilityicon",
                                    "srnamespace": 6,
                                    "srlimit": 5,
                                    "format": "json",
                                },
                            ).json()
                            hits = [x["title"] for x in sr.get("query", {}).get("search", [])]
                            # Prefer exact abilityicon png match (avoiding hero-specific spells when creep match exists)
                            en_low = en_name.lower()
                            chosen = None
                            for title in hits:
                                tl = title.lower()
                                if "abilityicon" in tl and tl.endswith(".png") and en_low in tl:
                                    # Avoid hero/item collisions (e.g. Tidehunter Tendrils, Hurricane Pike)
                                    if "tidehunter" in tl and ab.internal_name.startswith("frogmen_"):
                                        continue
                                    if "hurricane pike" in tl and ab.internal_name == "enraged_wildkin_hurricane":
                                        continue
                                    chosen = title
                                    break
                            if chosen:
                                ii = c.get(
                                    lq_api,
                                    params={
                                        "action": "query",
                                        "titles": chosen,
                                        "prop": "imageinfo",
                                        "iiprop": "url",
                                        "format": "json",
                                    },
                                ).json()
                                pages = ii.get("query", {}).get("pages", {})
                                for pv in pages.values():
                                    u = ((pv.get("imageinfo") or [{}])[0]).get("url")
                                    if u:
                                        img_r = c.get(u)
                                        if img_r.status_code == 200 and len(img_r.content) > 200:
                                            Path(ab.icon_path).write_bytes(img_r.content)
                                        break
                        except Exception:
                            continue

            self.neutral_abilities = {
                ab.internal_name: ab for ab, _ in sorted(parsed_neut, key=lambda x: x[0].name)
            }
            self.neutral_abilities_json_path.write_text(
                json.dumps([_ability_to_dict(ab) for ab in self.neutral_abilities.values()], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.rebuild_neutral_ability_index()

        if injected > 0:
            self.rebuild_indices(progress_cb=progress_cb)
        return injected, len(self.neutral_abilities)

    def sync_from_official(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force_icons: bool = False,
        sync_heroes: bool = True,
        sync_items: bool = True,
        sync_custom_icons: bool = True,
    ) -> tuple[bool, str]:
        """Download heroes, abilities, items, and icons from Valve official Chinese API."""
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        dl_tasks: dict[Path, str] = {}

        # 1. Sync Heroes & Abilities
        if sync_heroes:
            try:
                if progress_cb:
                    progress_cb(0, 100, "正在获取 Dota 2 官方英雄列表...")
                with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
                    r = client.get(HERO_LIST_URL)
                    r.raise_for_status()
                    hero_list = r.json()["result"]["data"]["heroes"]
            except Exception as exc:
                return False, f"拉取英雄列表失败: {exc}"

            total_heroes = len(hero_list)
            parsed_heroes: list[HeroInfo] = []

            def fetch_one_hero(item: dict[str, Any]) -> Optional[HeroInfo]:
                hid = int(item["id"])
                en_name = str(item.get("name_english_loc", ""))
                with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as c:
                    resp = c.get(HERO_DATA_URL.format(hero_id=hid))
                    resp.raise_for_status()
                    arr = resp.json()["result"]["data"]["heroes"]
                    if not arr:
                        return None
                    return _parse_hero(arr[0], en_name, self.icons_dir)

            done = 0
            with ThreadPoolExecutor(max_workers=14) as pool:
                futs = [pool.submit(fetch_one_hero, item) for item in hero_list]
                for fut in as_completed(futs):
                    done += 1
                    try:
                        h = fut.result()
                        if h is not None:
                            parsed_heroes.append(h)
                    except Exception:
                        pass
                    if progress_cb and (done % 8 == 0 or done == total_heroes):
                        progress_cb(done, total_heroes, f"正在同步英雄中文技能 ({done}/{total_heroes})...")

            if not parsed_heroes:
                return False, "未能解析到任何英雄数据，请检查网络连接。"

            parsed_heroes.sort(key=lambda x: x.id)
            self.heroes = {h.id: h for h in parsed_heroes}
            self.abilities_by_key = {
                f"{h.id}:{ab.internal_name}": ab
                for h in parsed_heroes
                for ab in h.abilities
            }
            self.db_json_path.write_text(
                json.dumps([_hero_to_dict(h) for h in parsed_heroes], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            for h in parsed_heroes:
                p_path = Path(h.portrait_path)
                if force_icons or not p_path.exists():
                    dl_tasks[p_path] = f"heroes/{h.short_name}.png"
                for ab in h.abilities:
                    a_path = Path(ab.icon_path)
                    if force_icons or not a_path.exists():
                        dl_tasks[a_path] = f"abilities/{ab.internal_name}.png"

        # 2. Sync Official Chinese Items
        if sync_items:
            try:
                if progress_cb:
                    progress_cb(0, 100, "正在获取 Dota 2 官方装备列表...")
                with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
                    ri = client.get(ITEM_LIST_URL)
                    ri.raise_for_status()
                    raw_item_list = ri.json()["result"]["data"]["itemabilities"]
                real_items = [
                    it
                    for it in raw_item_list
                    if it.get("name_loc")
                    and not str(it.get("name", "")).startswith("item_recipe_")
                    and not str(it.get("name", "")).startswith("item_river_painter")
                ]
            except Exception as exc:
                return False, f"拉取装备列表失败: {exc}"

            total_items = len(real_items)
            parsed_items: list[ItemInfo] = []

            def fetch_one_item(it_meta: dict[str, Any]) -> Optional[ItemInfo]:
                iid = int(it_meta["id"])
                en_name = str(it_meta.get("name_english_loc", ""))
                with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as c:
                    resp = c.get(ITEM_DATA_URL.format(item_id=iid))
                    resp.raise_for_status()
                    arr = resp.json()["result"]["data"]["items"]
                    if not arr:
                        return None
                    return _parse_item(arr[0], en_name, self.icons_dir)

            done_it = 0
            with ThreadPoolExecutor(max_workers=18) as pool:
                futs = [pool.submit(fetch_one_item, it_meta) for it_meta in real_items]
                for fut in as_completed(futs):
                    done_it += 1
                    try:
                        parsed = fut.result()
                        if parsed is not None:
                            parsed_items.append(parsed)
                    except Exception:
                        pass
                    if progress_cb and (done_it % 20 == 0 or done_it == total_items):
                        progress_cb(done_it, total_items, f"正在同步中文装备数据 ({done_it}/{total_items})...")

            # Deduplicate by short_name (keep higher cost or non-empty description)
            by_short: dict[str, ItemInfo] = {}
            for it in parsed_items:
                prev = by_short.get(it.short_name)
                if prev is None or (len(it.description) > len(prev.description)):
                    by_short[it.short_name] = it

            self.items_by_short = by_short
            self.items_json_path.write_text(
                json.dumps(
                    [_item_to_dict(x) for x in sorted(by_short.values(), key=lambda z: z.id)],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            for short, it in by_short.items():
                ip = Path(it.icon_path)
                if force_icons or not ip.exists():
                    dl_tasks[ip] = f"items/{short}.png"
                for vname in EXTRA_ITEM_ICON_VARIANTS.get(short, []):
                    vp = self.icons_dir / "items" / f"{vname}.png"
                    if force_icons or not vp.exists():
                        dl_tasks[vp] = f"items/{vname}.png"

        # 3. Download missing icons concurrently
        if dl_tasks:
            total_dl = len(dl_tasks)
            dl_done = 0

            def download_icon(item: tuple[Path, str]) -> bool:
                target, rel_url = item
                target.parent.mkdir(parents=True, exist_ok=True)
                with httpx.Client(headers=headers, timeout=12.0, follow_redirects=True) as c:
                    for base in CDN_BASES:
                        try:
                            resp = c.get(f"{base}/{rel_url}")
                            if resp.status_code == 200 and len(resp.content) > 200:
                                target.write_bytes(resp.content)
                                return True
                        except Exception:
                            continue
                return False

            with ThreadPoolExecutor(max_workers=24) as pool:
                futs = [pool.submit(download_icon, kv) for kv in dl_tasks.items()]
                for fut in as_completed(futs):
                    dl_done += 1
                    if progress_cb and (dl_done % 25 == 0 or dl_done == total_dl):
                        progress_cb(dl_done, total_dl, f"正在下载高清图标 ({dl_done}/{total_dl})...")

        # 4. Sync custom Arcana / Persona / Immortal icons (incremental: discovers new releases without re-downloading unchanged PNGs!)
        if sync_custom_icons:
            try:
                self.sync_custom_icons(progress_cb=progress_cb, force=False)
            except Exception:
                pass

        # 5. Inject permanent missing 5/6-slot sub-abilities (Puck/TA/Spectre/SF) & sync ALL neutral creep skills (Doom D/F!)
        try:
            self.sync_neutral_and_sub_abilities(progress_cb=progress_cb, force_icons=force_icons)
        except Exception:
            pass

        self.rebuild_indices(progress_cb=progress_cb)
        self._save_sync_meta()
        h_alt, ab_alt, it_alt = self.get_custom_icon_counts()
        msg = (
            f"同步完成！{len(self.heroes)} 位英雄 / {len(self.abilities_by_key)} 个技能 / "
            f"{len(self.items_by_short)} 件装备 + 至宝/身心/不朽图标({h_alt}头像/{ab_alt}技能/{it_alt}装备)。"
        )
        return True, msg
