"""Riot League of Legends detailed Chinese spell tooltip resolver using CommunityDragon bin.json.

Evaluates Riot's DataValues, mSpellCalculations (GameCalculation / GameCalculationModified),
effectBurn, and Data Dragon vars to turn template tooltips like:
  "造成{{ totalslowamount }}<status>减速</status>和每秒<magicDamage>{{ totaldamagepersecond }}魔法伤害</magicDamage>"
into exact live-patch Chinese numbers + AP/AD/HP scalings like:
  "造成 40% (+6%/100法强) 减速和每秒 45/60/75/90/105 (+60% 法强) 魔法伤害"
"""

from __future__ import annotations

import re
from typing import Any, Optional

# Riot mStat enum -> (total_zh, bonus_zh, base_zh)
STAT_NAMES_ZH: dict[int, tuple[str, str, str]] = {
    0: ("法强", "额外法强", "基础法强"),
    1: ("护甲", "额外护甲", "基础护甲"),
    2: ("攻击力", "额外攻击力", "基础攻击力"),
    3: ("攻速", "额外攻速", "基础攻速"),
    4: ("暴击伤害", "额外暴击伤害", "基础暴击伤害"),
    5: ("魔抗", "额外魔抗", "基础魔抗"),
    6: ("魔抗", "额外魔抗", "基础魔抗"),
    7: ("移速", "额外移速", "基础移速"),
    8: ("暴击几率", "暴击几率", "暴击几率"),
    9: ("穿甲", "穿甲", "穿甲"),
    11: ("最大生命值", "额外生命值", "基础生命值"),
    12: ("最大生命值", "额外生命值", "基础生命值"),
    14: ("最大法力值", "额外法力值", "基础法力值"),
    18: ("技能急速", "技能急速", "技能急速"),
    29: ("当前生命值", "当前生命值", "当前生命值"),
    30: ("已损失生命值", "已损失生命值", "已损失生命值"),
}

# Data Dragon legacy `vars[*].link` -> Chinese stat name
VAR_LINK_ZH: dict[str, str] = {
    "spelldamage": "法强",
    "attackdamage": "攻击力",
    "bonusattackdamage": "额外攻击力",
    "armor": "护甲",
    "bonusarmor": "额外护甲",
    "spellblock": "魔抗",
    "bonusspellblock": "额外魔抗",
    "health": "最大生命值",
    "bonushealth": "额外生命值",
    "mana": "法力值",
}

# CommunityDragon spell bin URL
CDRAGON_BIN_URL = "https://raw.communitydragon.org/latest/game/data/characters/{slug}/{slug}.bin.json"


def _fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-3:
        return str(int(round(v)))
    if abs(v * 10 - round(v * 10)) < 1e-2:
        return f"{v:.1f}"
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _fmt_series(vals: list[float], as_pct: bool = False, mult: float = 1.0) -> str:
    if not vals:
        return ""
    # Some Riot DataValues already store percentages as 16..100 instead of 0.16..1.0 even when mDisplayAsPercent=True
    eff_pct_scale = 1.0 if (as_pct and max(abs(v * mult) for v in vals) > 2.5) else (100.0 if as_pct else 1.0)
    scaled = [v * mult * eff_pct_scale for v in vals]
    # Deduplicate if all ranks have the exact same value
    if all(abs(x - scaled[0]) < 1e-3 for x in scaled):
        s = _fmt_num(scaled[0])
        return f"{s}%" if as_pct else s
    parts = [_fmt_num(x) for x in scaled]
    joined = "/".join(parts)
    return f"{joined}%" if as_pct else joined


def _stat_label(m_stat: Optional[int], m_formula: Optional[int]) -> str:
    sid = 0 if m_stat is None else int(m_stat)
    tot, bonus, base = STAT_NAMES_ZH.get(sid, ("属性", "额外属性", "基础属性"))
    if m_formula == 2:
        return bonus
    if m_formula == 1:
        return base
    if m_formula == 3:
        return "已损失生命值" if sid in (11, 12) else tot
    return tot


def _extract_spell_objects(bin_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map lowercase spell name -> mSpell dict from a champion's bin.json."""
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(bin_data, dict):
        return out
    for key, val in bin_data.items():
        if not isinstance(val, dict) or val.get("__type") != "SpellObject":
            continue
        sp = val.get("mSpell")
        if not isinstance(sp, dict):
            continue
        tail = key.rsplit("/", 1)[-1].lower()
        out[tail] = sp
        alt = str(sp.get("mAlternateName") or "").lower()
        if alt:
            out[alt] = sp
    return out


def _get_data_values(m_spell: dict[str, Any]) -> dict[str, list[float]]:
    dv_map: dict[str, list[float]] = {}
    for entry in (m_spell.get("DataValues") or []):
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip().lower()
        vals = entry.get("values")
        if name and isinstance(vals, list) and vals:
            dv_map[name] = [float(x) for x in vals if isinstance(x, (int, float))]
    return dv_map


def _slice_rank_vals(raw_vals: list[float], max_rank: int) -> list[float]:
    if not raw_vals:
        return []
    if len(raw_vals) >= max_rank + 1:
        return raw_vals[1 : max_rank + 1]
    return raw_vals[:max_rank]


def _eval_part_numeric(
    part: dict[str, Any],
    dv_map: dict[str, list[float]],
    effect_burn: list[Any],
    max_rank: int,
) -> Optional[list[float]]:
    """Try evaluating a pure numeric calculation part (returns rank list or 2-element [lv1, lv18] range)."""
    pt = part.get("__type")
    if pt == "NumberCalculationPart":
        num = part.get("mNumber")
        if isinstance(num, (int, float)):
            return [float(num)]
        return None
    if pt == "NamedDataValueCalculationPart" or ("DataValue" in part and "mCoefficient" not in part):
        key = str(part.get("mDataValue") or part.get("DataValue") or "").lower()
        if key in dv_map:
            return _slice_rank_vals(dv_map[key], max_rank)
        return None
    if pt == "EffectValueCalculationPart":
        eidx = part.get("mEffectIndex")
        if isinstance(eidx, int) and 0 <= eidx < len(effect_burn):
            raw = str(effect_burn[eidx] or "")
            nums = [float(x) for x in raw.split("/") if re.match(r"^-?\d+(?:\.\d+)?$", x.strip())]
            if nums:
                return nums[:max_rank]
        return None
    if pt == "ByCharLevelInterpolationCalculationPart":
        s = part.get("mStartValue")
        e = part.get("mEndValue")
        if isinstance(s, (int, float)) and isinstance(e, (int, float)):
            return [float(s), float(e)]
        return None
    if pt == "ByCharLevelBreakpointsCalculationPart":
        v1 = float(part.get("mLevel1Value", 0.0) or 0.0)
        cur = v1
        for bp in (part.get("mBreakpoints") or []):
            if isinstance(bp, dict):
                if "mAdditionalBonusAtThisLevel" in bp:
                    cur += float(bp["mAdditionalBonusAtThisLevel"] or 0.0)
                elif "mBonusPerLevelAtAndAfter" in bp:
                    cur += float(bp["mBonusPerLevelAtAndAfter"] or 0.0) * 4.0
        return [v1, cur] if abs(cur - v1) > 1e-3 else [v1]
    if pt == "ProductOfSubPartsCalculationPart":
        p1 = _eval_part_numeric(part.get("mPart1") or {}, dv_map, effect_burn, max_rank)
        p2 = _eval_part_numeric(part.get("mPart2") or {}, dv_map, effect_burn, max_rank)
        if p1 and p2:
            n = max(len(p1), len(p2))
            return [p1[min(i, len(p1) - 1)] * p2[min(i, len(p2) - 1)] for i in range(n)]
        return None
    if pt == "SumOfSubPartsCalculationPart":
        subs = [_eval_part_numeric(s, dv_map, effect_burn, max_rank) for s in (part.get("mSubparts") or []) if isinstance(s, dict)]
        subs = [s for s in subs if s]
        if subs:
            n = max(len(s) for s in subs)
            return [sum(s[min(i, len(s) - 1)] for s in subs) for i in range(n)]
        return None
    return None


def _eval_part_text(
    part: dict[str, Any],
    dv_map: dict[str, list[float]],
    effect_burn: list[Any],
    max_rank: int,
    as_pct: bool = False,
    mult: float = 1.0,
) -> tuple[Optional[str], bool]:
    """Return (formatted_str, is_stat_scaling)."""
    pt = part.get("__type")

    # Stat scaling parts
    if pt in ("StatByCoefficientCalculationPart", "StatByNamedDataValueCalculationPart", "StatBySubPartCalculationPart"):
        st_name = _stat_label(part.get("mStat"), part.get("mStatFormula"))
        coeffs: Optional[list[float]] = None
        if pt == "StatByCoefficientCalculationPart":
            c = part.get("mCoefficient")
            if isinstance(c, (int, float)):
                coeffs = [float(c)]
        elif pt == "StatByNamedDataValueCalculationPart":
            key = str(part.get("mDataValue") or "").lower()
            if key in dv_map:
                coeffs = _slice_rank_vals(dv_map[key], max_rank)
        elif pt == "StatBySubPartCalculationPart":
            coeffs = _eval_part_numeric(part.get("mSubpart") or {}, dv_map, effect_burn, max_rank)

        if not coeffs or all(abs(x) < 1e-6 for x in coeffs):
            return None, True

        # Special case: per-100-stat scaling (e.g. SlowPer100AP = 0.0006 with as_pct=True -> +6%/100法强)
        if as_pct and max(abs(x * mult) for x in coeffs) < 0.01:
            per100 = _fmt_series(coeffs, as_pct=True, mult=mult * 100.0)
            return f"{per100}/100{st_name}", True
        # Special case: flat bonus per Crit Chance (e.g. TF W blue card +23..69 based on crit chance)
        if part.get("mStat") == 8 and max(abs(x * mult) for x in coeffs) > 3.0:
            flat_s = _fmt_series(coeffs, as_pct=False, mult=mult)
            return f"{flat_s}×{st_name}", True
        ratio_str = _fmt_series(coeffs, as_pct=True, mult=mult)
        return f"{ratio_str} {st_name}", True

    # Ability resource (Max Mana) scaling part (e.g. ARAM_MindtoMatter: 50% 最大法力值)
    if pt == "AbilityResourceByCoefficientCalculationPart":
        c = part.get("mCoefficient")
        if isinstance(c, (int, float)) and abs(float(c)) > 1e-6:
            ratio_str = _fmt_series([float(c)], as_pct=True, mult=mult)
            return f"{ratio_str} 最大法力值", True
        return None, True

    # Buff-stack counter scaling part (e.g. BurstingTeeth: 每层 3)
    if pt in ("BuffCounterByCoefficientCalculationPart", "BuffCounterByNamedDataValueCalculationPart"):
        coeffs_b: Optional[list[float]] = None
        if pt == "BuffCounterByCoefficientCalculationPart":
            c = part.get("mCoefficient")
            if isinstance(c, (int, float)):
                coeffs_b = [float(c)]
        else:
            key_b = str(part.get("mDataValue") or "").lower()
            if key_b in dv_map:
                coeffs_b = _slice_rank_vals(dv_map[key_b], max_rank)
        if coeffs_b and any(abs(x) > 1e-6 for x in coeffs_b):
            val_str = _fmt_series(coeffs_b, as_pct=as_pct, mult=mult)
            return f"每层{val_str}", False
        return None, False

    # Named DataValue range interpolation (e.g. ChainReaction StartDataValue ~ EndDataValue)
    if "StartDataValue" in part and "EndDataValue" in part:
        k_s = str(part.get("StartDataValue") or "").lower()
        k_e = str(part.get("EndDataValue") or "").lower()
        vs = _slice_rank_vals(dv_map[k_s], max_rank) if k_s in dv_map else []
        ve = _slice_rank_vals(dv_map[k_e], max_rank) if k_e in dv_map else []
        if vs and ve:
            scale = mult * (100.0 if as_pct else 1.0)
            suf = "%" if as_pct else ""
            if abs(vs[0] - ve[0]) > 1e-3:
                return f"{_fmt_num(vs[0] * scale)}{suf}~{_fmt_num(ve[0] * scale)}{suf}", False
            return f"{_fmt_num(vs[0] * scale)}{suf}", False
        return None, False

    # Char-level scaling range (e.g. 10~180)
    if pt in ("ByCharLevelInterpolationCalculationPart", "ByCharLevelBreakpointsCalculationPart"):
        vals = _eval_part_numeric(part, dv_map, effect_burn, max_rank)
        if not vals:
            return None, False
        if len(vals) == 2 and abs(vals[0] - vals[1]) > 1e-3:
            v0 = _fmt_num(vals[0] * mult * (100.0 if as_pct else 1.0))
            v1 = _fmt_num(vals[1] * mult * (100.0 if as_pct else 1.0))
            suf = "%" if as_pct else ""
            return f"{v0}{suf}~{v1}{suf}", False
        return _fmt_series([vals[0]], as_pct=as_pct, mult=mult), False

    # Pure numeric / DataValue / Effect / Product / Sum
    vals = _eval_part_numeric(part, dv_map, effect_burn, max_rank)
    if vals:
        if all(abs(x) < 1e-6 for x in vals):
            return None, False
        return _fmt_series(vals, as_pct=as_pct, mult=mult), False
    return None, False


def _fnv1a_32(name: str) -> str:
    """Compute Riot bin.json 32-bit FNV-1a lowercase hash formatted as '{xxxxxxxx}'."""
    h = 0x811C9DC5
    for b in name.lower().encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return f"{{{h:08x}}}"


def _eval_game_calculation(
    calc_name: str,
    calcs: dict[str, Any],
    dv_map: dict[str, list[float]],
    effect_burn: list[Any],
    max_rank: int,
    extra_mult: float = 1.0,
    depth: int = 0,
) -> Optional[str]:
    if depth > 4:
        return None
    # Exact -> case-insensitive -> Riot FNV-1a 32-bit hash lookup (e.g. 'Calc_FlatMR' -> '{18c8b391}')
    cobj = calcs.get(calc_name)
    if cobj is None:
        cl = calc_name.lower()
        hkey = _fnv1a_32(calc_name)
        cobj = calcs.get(hkey)
        if cobj is None:
            for k, v in calcs.items():
                if k.lower() == cl:
                    cobj = v
                    break
    if not isinstance(cobj, dict):
        return None

    ctype = cobj.get("__type")
    if ctype == "GameCalculationConditional":
        ref = str(cobj.get("mDefaultGameCalculation") or "")
        return _eval_game_calculation(ref, calcs, dv_map, effect_burn, max_rank, extra_mult, depth + 1)

    if ctype == "GameCalculationModified":
        ref = str(cobj.get("mModifiedGameCalculation") or "")
        m_part = cobj.get("mMultiplier") or {}
        m_vals = _eval_part_numeric(m_part, dv_map, effect_burn, max_rank)
        mult = extra_mult * (m_vals[0] if m_vals else 1.0)
        return _eval_game_calculation(ref, calcs, dv_map, effect_burn, max_rank, mult, depth + 1)

    as_pct = bool(cobj.get("mDisplayAsPercent", False))
    base_parts: list[str] = []
    scale_parts: list[str] = []
    for part in (cobj.get("mFormulaParts") or []):
        if not isinstance(part, dict):
            continue
        txt, is_stat = _eval_part_text(part, dv_map, effect_burn, max_rank, as_pct=as_pct, mult=extra_mult)
        if not txt:
            continue
        if is_stat:
            scale_parts.append(txt)
        else:
            base_parts.append(txt)

    if not base_parts and not scale_parts:
        return None
    if base_parts and scale_parts:
        return f"{' + '.join(base_parts)} (+{' + '.join(scale_parts)})"
    if base_parts:
        return " + ".join(base_parts)
    return " + ".join(scale_parts)


def resolve_lol_spell_tooltip(
    raw_spell: dict[str, Any],
    bin_spells: dict[str, dict[str, Any]],
) -> tuple[str, list[tuple[str, str]]]:
    """Resolve Data Dragon's detailed `tooltip` using CommunityDragon bin.json + effectBurn + vars.

    Returns (clean_detailed_chinese_text, extra_special_values_list).
    Falls back cleanly to `raw_spell['description']` if tooltip resolution leaves unresolved placeholders.
    """
    short_desc = str(raw_spell.get("description") or "")
    tooltip = str(raw_spell.get("tooltip") or "")
    if not tooltip:
        return short_desc, []

    sp_id = str(raw_spell.get("id") or "").lower()
    max_rank = int(raw_spell.get("maxrank") or 5)
    effect_burn = raw_spell.get("effectBurn") or []
    vars_list = raw_spell.get("vars") or []

    # Match SpellObject in bin_spells (exact id, or prefix/substring match)
    m_spell = bin_spells.get(sp_id)
    if m_spell is None:
        for bk, bv in bin_spells.items():
            if bk == sp_id or bk.startswith(sp_id) or sp_id.startswith(bk):
                m_spell = bv
                break

    dv_map: dict[str, list[float]] = _get_data_values(m_spell) if m_spell else {}
    calcs: dict[str, Any] = (m_spell.get("mSpellCalculations") or {}) if m_spell else {}
    vars_map: dict[str, dict[str, Any]] = {
        str(v.get("key") or "").lower(): v for v in vars_list if isinstance(v, dict) and v.get("key")
    }

    unresolved = 0

    def _replace_token(m: re.Match[str]) -> str:
        nonlocal unresolved
        expr = m.group(1).strip()
        el = expr.lower()
        if el in ("spellmodifierdescriptionappend", ""):
            return ""

        # Parse optional multiplication factor like `slowpercent*100` or `value*-100`
        mult = 1.0
        base_key = el
        m_mul = re.match(r"^([a-z0-9_:.]+)\s*\*\s*(-?\d+(?:\.\d+)?)$", el)
        if m_mul:
            base_key = m_mul.group(1)
            mult = abs(float(m_mul.group(2)))

        # 1. Exact mSpellCalculations lookup
        if calcs:
            res = _eval_game_calculation(base_key, calcs, dv_map, effect_burn, max_rank, extra_mult=mult)
            if res:
                return res

        # 2. Exact DataValues lookup
        if base_key in dv_map:
            vals = _slice_rank_vals(dv_map[base_key], max_rank)
            if vals:
                return _fmt_series(vals, as_pct=False, mult=mult)

        # 3. Legacy Data Dragon e1..e10 effectBurn
        m_e = re.match(r"^e(\d+)$", base_key)
        if m_e:
            ei = int(m_e.group(1))
            if 0 <= ei < len(effect_burn) and effect_burn[ei] not in (None, "", "0"):
                if abs(mult - 1.0) > 1e-3:
                    nums = [float(x) for x in str(effect_burn[ei]).split("/") if re.match(r"^-?\d+(?:\.\d+)?$", x.strip())]
                    if nums:
                        return _fmt_series(nums, as_pct=False, mult=mult)
                return str(effect_burn[ei])

        # 4. Legacy Data Dragon vars (a1, f1, etc.)
        if base_key in vars_map:
            vobj = vars_map[base_key]
            coeff = vobj.get("coeff")
            link = VAR_LINK_ZH.get(str(vobj.get("link") or "").lower(), "")
            if isinstance(coeff, list) and coeff:
                c_str = _fmt_series([float(x) for x in coeff], as_pct=True, mult=mult)
                return f"{c_str} {link}".strip()
            if isinstance(coeff, (int, float)):
                c_str = _fmt_series([float(coeff)], as_pct=True, mult=mult)
                return f"{c_str} {link}".strip()

        # 5. Built-in simple keys
        if base_key == "cost":
            return str(raw_spell.get("costBurn") or "")
        if base_key in ("cooldown", "ammorechargetime"):
            return str(raw_spell.get("cooldownBurn") or "")
        if base_key == "maxammo":
            return str(raw_spell.get("maxammo") or "")

        # 6. Fuzzy match in DataValues / mSpellCalculations (e.g. `spell.ahriorbofdeception:totaldamage` -> `totaldamage`)
        if ":" in base_key:
            short_k = base_key.rsplit(":", 1)[-1]
            if calcs:
                res = _eval_game_calculation(short_k, calcs, dv_map, effect_burn, max_rank, extra_mult=mult)
                if res:
                    return res
            if short_k in dv_map:
                vals = _slice_rank_vals(dv_map[short_k], max_rank)
                if vals:
                    return _fmt_series(vals, as_pct=False, mult=mult)

        unresolved += 1
        return ""

    resolved = re.sub(r"\{\{\s*([^}]+?)\s*\}\}", _replace_token, tooltip)
    # Clean HTML tags & awkward empty parens/negative slow signs
    resolved = resolved.replace("<br><br>", "\n").replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
    resolved = re.sub(r"<[^>]+>", "", resolved)
    resolved = re.sub(r"-(\d+(?:\.\d+)?(?:/-\d+(?:\.\d+)?)*)%(?=减速)", lambda m: m.group(1).replace("/-", "/") + "%", resolved)
    resolved = re.sub(r"\(\s*\)", "", resolved)
    resolved = re.sub(r"（\s*）", "", resolved)
    resolved = re.sub(r"\n{3,}", "\n\n", resolved).strip()

    # Extract concise numeric special_values summary (e.g. 伤害 / 护盾 / 治疗 / 减速 / 持续时间)
    extras: list[tuple[str, str]] = []
    if calcs:
        key_labels = [
            ("totaldamage", "技能伤害"),
            ("damage", "技能伤害"),
            ("basedamage", "基础伤害"),
            ("shield", "护盾值"),
            ("totalshield", "护盾值"),
            ("heal", "治疗量"),
            ("totalheal", "治疗量"),
            ("totalslowamount", "减速幅度"),
            ("slowamount", "减速幅度"),
        ]
        seen_lbls: set[str] = set()
        for ck, lbl in key_labels:
            if lbl in seen_lbls:
                continue
            val_s = _eval_game_calculation(ck, calcs, dv_map, effect_burn, max_rank)
            if val_s and len(val_s) <= 44:
                extras.append((lbl, val_s))
                seen_lbls.add(lbl)
                if len(extras) >= 3:
                    break

    # If too many unresolved tokens or result became degenerate, fall back to clean short_desc + extras
    if unresolved >= 2 or len(resolved) < 12 or "造成魔法伤害" in resolved or "造成物理伤害" in resolved:
        # Still keep short_desc if resolved had missing damage numbers right before 魔法伤害/物理伤害
        if unresolved >= 2 or len(resolved) < 12:
            return short_desc, extras
    return resolved, extras
