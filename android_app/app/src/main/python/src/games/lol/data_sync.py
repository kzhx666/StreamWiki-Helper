"""Official Riot Data Dragon Chinese data syncer (Champions + Abilities + Summoner Spells + Items) & visual indexer."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional

import cv2
import httpx
import numpy as np

from src.config import get_game_data_dir
from src.core.models import AbilityInfo, AugmentInfo, HeroInfo, ItemInfo, SpecialValue
from src.core.vision import (
    FeatureIndex,
    compute_ability_zncc_descriptor,
    compute_cooldown_variant,
    compute_item_zncc_descriptor,
    load_image_unicode,
)
from src.games.lol.status_catalog import (
    LOL_STATUS_CATALOG,
    compute_lol_status_color_desc,
    compute_lol_status_gray_desc,
    sync_lol_status_icons,
)
from src.games.lol.spell_tooltip import (
    CDRAGON_BIN_URL,
    _eval_game_calculation,
    _extract_spell_objects,
    _fmt_num,
    _get_data_values,
    resolve_lol_spell_tooltip,
)

VERSIONS_URL = "https://ddragon.leagueoflegends.com/api/versions.json"
CDN_BASE = "https://ddragon.leagueoflegends.com/cdn/{ver}"
DDRAGON_IMG_ROOT = "https://ddragon.leagueoflegends.com/cdn/img"
CDRAGON_PERKS_ZH_URL = "https://raw.communitydragon.org/latest/plugins/rcp-be-lol-game-data/global/zh_cn/v1/perks.json"
CDRAGON_ASSETS_BASE = "https://raw.communitydragon.org/latest/plugins/rcp-be-lol-game-data/global/default"
CDRAGON_HUD_JSON_URL = "https://raw.communitydragon.org/json/latest/game/assets/characters/{slug}/hud/"
CDRAGON_HUD_RAW_URL = "https://raw.communitydragon.org/latest/game/assets/characters/{slug}/hud/{fname}"
CDRAGON_CHERRY_AUGMENTS_ZH_URL = "https://raw.communitydragon.org/latest/plugins/rcp-be-lol-game-data/global/zh_cn/v1/cherry-augments.json"
CDRAGON_ARENA_ZH_URL = "https://raw.communitydragon.org/latest/cdragon/arena/zh_cn.json"
CDRAGON_STRINGTABLE_ZH_URL = "https://raw.communitydragon.org/latest/game/zh_cn/data/menu/en_us/lol.stringtable.json"
CDRAGON_ITEMS_ZH_URL = "https://raw.communitydragon.org/latest/plugins/rcp-be-lol-game-data/global/zh_cn/v1/items.json"
CDRAGON_AUGMENT_BIN_URLS = (
    "https://raw.communitydragon.org/latest/game/maps/modespecificdata/kiwi.bin.json",
    "https://raw.communitydragon.org/latest/game/maps/modespecificdata/kiwi_jade.bin.json",
    "https://raw.communitydragon.org/latest/game/maps/modespecificdata/cherry.bin.json",
    "https://raw.communitydragon.org/latest/game/data/maps/shipping/map30/map30.bin.json",
    # Archived patches preserving rotated ARAM: Mayhem augments (e.g. SupportMain, Hubris, VoidRift, HatOnAHat, Gash)
    "https://raw.communitydragon.org/16.19/game/maps/modespecificdata/kiwi.bin.json",
    "https://raw.communitydragon.org/16.11/game/maps/modespecificdata/kiwi.bin.json",
)

# Official wiki/patch DataValue fallback for augments rotated out prior to patch 16.11 (still in cherry-augments.json)
ROTATED_AUGMENT_DV_FALLBACKS: dict[str, dict[str, list[float]]] = {
    "aram_upgrade_cutlass": {"upgradecd": [30.0], "damageamp": [0.25]},
    "upgrade_cutlass": {"upgradecd": [30.0], "damageamp": [0.25]},
}

# Official map30.bin.json text templates for Arena duo augments whose {{Cherry_*@TeamSize@_Summary}} key
# was removed from latest lol.stringtable.json (numbers are still read live from map30.bin.json DataValues!)
MISSING_ST_TEMPLATES: dict[str, str] = {
    "spiritlink": "与你的搭档建立连接：搭档承受的@DamageRedirectPercentage*100@%伤害会转移给你，并且你获得的治疗效果的@HealCopyPercentage*100@%也会治疗你的搭档。",
    "parasiticrelationship": "你获得相当于搭档所造成伤害@HealPercent*100@%的治疗效果。",
}

LOL_AUGMENT_RARITY_MAP = {
    "kSilver": "白银",
    "kGold": "黄金",
    "kPrismatic": "棱彩",
    "0": "白银",
    "1": "黄金",
    "2": "棱彩",
    "4": "黄金",
}


def compute_lol_augment_descriptor(
    gray_or_bgr: np.ndarray,
    size: int = 28,
    border_trim: float = 0.04,
) -> np.ndarray:
    """Super-Resolution Clarity-Enhanced + Gamma-Lifted Dual-Channel ZNCC (1568-dim) for LoL Hex Augments.

    Mirrors the proven DBD tiny-icon pipeline (`compute_dbd_addon_zncc`) with Riot-specific outer-motif lift:
    - Templates (RGBA): pure `max_rgb * alpha` resized to 64x64 (zero background leakage).
    - Live crops (BGR): trim outer slot frame -> 64x64 Lanczos4 super-resolution -> bilateral denoise ->
      Unsharp Mask sharpening -> rarity-invariant HSV Value with dark-slot background subtraction (`p18`).
    - Gamma lift (`x^0.55`): amplifies Riot's mid-dark outer motif (speed lines / circular arrow / 3-way arrows /
      spiky ring) relative to the bright shared center glyph so sibling augments separate cleanly even at 20x20px!
    - Dual-channel fusion: Sharpened Silhouette (75% energy) + 64x64 Sobel Contour (25% energy) at 28x28.
    """
    if gray_or_bgr.ndim == 3 and gray_or_bgr.shape[2] == 4:
        alpha = gray_or_bgr[:, :, 3].astype(np.float32) / 255.0
        max_rgb = gray_or_bgr[:, :, :3].max(axis=2).astype(np.float32)
        up = cv2.resize(max_rgb * alpha, (64, 64), interpolation=cv2.INTER_AREA)
    elif gray_or_bgr.ndim == 3:
        h, w = gray_or_bgr.shape[:2]
        m = max(1, int(round(min(h, w) * border_trim))) if border_trim > 0 else 0
        inn = gray_or_bgr[m : max(m + 4, h - m), m : max(m + 4, w - m)] if m > 0 else gray_or_bgr
        # 1. 64x64 Lanczos4 super-resolution + edge-preserving bilateral denoise + Unsharp Mask
        up_bgr = cv2.resize(inn, (64, 64), interpolation=cv2.INTER_LANCZOS4)
        up_bgr = cv2.bilateralFilter(up_bgr, d=5, sigmaColor=20, sigmaSpace=20)
        blur = cv2.GaussianBlur(up_bgr, (0, 0), 1.1)
        sharp_bgr = cv2.addWeighted(up_bgr, 1.55, blur, -0.55, 0)
        # 2. Rarity-invariant HSV V channel (Silver/Gold/Pink-Prismatic) minus dark slot floor (p18)
        hsv = cv2.cvtColor(sharp_bgr, cv2.COLOR_BGR2HSV)
        raw_w = hsv[:, :, 2].astype(np.float32)
        bg = min(55.0, float(np.percentile(raw_w, 18)))
        up = np.clip(raw_w - bg, 0.0, 255.0)
    else:
        up = cv2.resize(gray_or_bgr.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)

    # 3. Gamma=0.55 lift so mid-dark distinguishing outer motifs (speed lines, rings, arrows) carry strong weight!
    mx = float(up.max())
    if mx > 1e-3:
        up = np.power(np.clip(up / mx, 0.0, 1.0), 0.55) * 255.0

    # Channel A: Sharpened gamma-lifted silhouette (28x28 = 784 dims)
    res_l = cv2.resize(up, (size, size), interpolation=cv2.INTER_AREA)
    vl = res_l.ravel()
    vl = vl - float(vl.mean())
    nl = float(np.linalg.norm(vl))
    vl = (vl / nl) if nl > 1e-6 else np.zeros_like(vl)

    # Channel B: 64x64 Sobel gradient magnitude (captures crisp internal contours & outer rings/lines!)
    gx = cv2.Sobel(up, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(up, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    res_e = cv2.resize(mag, (size, size), interpolation=cv2.INTER_AREA)
    ve = res_e.ravel()
    ve = ve - float(ve.mean())
    ne = float(np.linalg.norm(ve))
    ve = (ve / ne) if ne > 1e-6 else np.zeros_like(ve)

    # 75% silhouette energy (sqrt(0.75)=0.866) + 25% Sobel contour energy (sqrt(0.25)=0.500)
    comb = np.concatenate([vl * 0.866, ve * 0.500]).astype(np.float32)
    nc = float(np.linalg.norm(comb))
    return (comb / nc).astype(np.float32) if nc > 1e-6 else np.zeros_like(comb)


def _render_lol_augment_scales(icon_path: str | Path, size: int = 28) -> list[np.ndarray]:
    """Render official transparent LoL Hex Augment PNG into 4 alpha-pure SR scales (1.0x, 0.88x inset, 1.10x/1.18x zoom)."""
    p = Path(icon_path)
    if not p.exists():
        return []
    try:
        raw = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        return []
    if raw is None or raw.size == 0:
        return []
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3].astype(np.float32) / 255.0
        max_rgb = raw[:, :, :3].max(axis=2).astype(np.float32)
        lum = max_rgb * alpha
    elif raw.ndim == 3:
        lum = raw[:, :, :3].max(axis=2).astype(np.float32)
    else:
        lum = raw.astype(np.float32)

    if float(lum.max()) < 22.0:
        return []
    h, w = lum.shape[:2]
    vecs: list[np.ndarray] = [compute_lol_augment_descriptor(lum, size=size, border_trim=0.0)]
    # Slight inset (0.88x) for padded slots
    pad = max(2, int(round(min(h, w) * 0.07)))
    padded = cv2.copyMakeBorder(lum, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
    vecs.append(compute_lol_augment_descriptor(padded, size=size, border_trim=0.0))
    # Slight zoom (1.10x and 1.18x) matching Riot's in-game square slot crop!
    for z in (0.05, 0.09):
        c = max(1, int(round(min(h, w) * z)))
        if h - 2 * c >= 16 and w - 2 * c >= 16:
            vecs.append(compute_lol_augment_descriptor(lum[c : h - c, c : w - c], size=size, border_trim=0.0))
    return vecs

RUNE_TREE_ORDER = {8000: 0, 8100: 1, 8200: 2, 8400: 3, 8300: 4, 5000: 5}
RUNE_TREE_COLORS = {
    "Precision": "#D8B268",
    "Domination": "#E05252",
    "Sorcery": "#8C9EFF",
    "Resolve": "#67C973",
    "Inspiration": "#4CC2D6",
    "StatShards": "#A5B8D4",
}
STAT_SHARD_ROWS: list[tuple[str, list[int]]] = [
    ("进攻属性", [5008, 5005, 5007]),
    ("灵活属性", [5008, 5010, 5001]),
    ("防御属性", [5011, 5013, 5001]),
]

# Core Summoner Spells present on Summoner's Rift / ARAM
CORE_SUMMONER_IDS = {
    "SummonerFlash",
    "SummonerTeleport",
    "SummonerDot",
    "SummonerSmite",
    "SummonerHeal",
    "SummonerBarrier",
    "SummonerExhaust",
    "SummonerHaste",
    "SummonerBoost",
    "SummonerMana",
    "SummonerSnowball",
}

TAG_MAP_ZH = {
    "Fighter": "战士",
    "Tank": "坦克",
    "Mage": "法师",
    "Assassin": "刺客",
    "Marksman": "射手",
    "Support": "辅助",
}


def _clean_lol_html(text: str) -> str:
    if not text:
        return ""
    s = text.replace("<br><br>", "\n").replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
    # Strictly match HTML <li> / <li ...>, NEVER Riot tags like <lifeSteal>!
    s = re.sub(r"<li(?:\s[^>]*)?>", "\n• ", s, flags=re.I)
    s = re.sub(r"</?(?:passive|active|unique|aura)>", lambda m: "【" if not m.group(0).startswith("</") else "】", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _parse_lol_item_desc(raw_desc: str) -> tuple[list[str], str]:
    """Extract structured stats list + cleaned Chinese description from Riot item HTML."""
    stats: list[str] = []
    if not raw_desc:
        return stats, ""

    m_stats = re.search(r"<stats>(.*?)</stats>", raw_desc, flags=re.I | re.S)
    rest = raw_desc
    if m_stats:
        stat_block = m_stats.group(1)
        rest = raw_desc.replace(m_stats.group(0), "")
        for line in re.split(r"<br\s*/?>", stat_block, flags=re.I):
            clean = _clean_lol_html(line).strip()
            if clean:
                stats.append(clean)

    desc = _clean_lol_html(rest)
    return stats, desc


def _parse_champion(
    raw_c: dict[str, Any],
    icons_dir: Path,
    bin_spells: Optional[dict[str, dict[str, Any]]] = None,
) -> HeroInfo:
    key_id = int(raw_c.get("key", 0))
    slug = str(raw_c.get("id", ""))
    short = slug.lower()
    title = str(raw_c.get("name", "")).strip()       # e.g. 卡牌大师
    person = str(raw_c.get("title", "")).strip()     # e.g. 崔斯特
    full_zh = title or person or slug

    tags = [TAG_MAP_ZH.get(t, t) for t in (raw_c.get("tags") or [])]
    role_str = " / ".join(tags[:2]) or "英雄"
    stats = raw_c.get("stats") or {}
    atk_range = int(round(float(stats.get("attackrange", 150) or 150)))
    atk_type = "远程" if atk_range >= 325 else "近战"

    abilities: list[AbilityInfo] = []

    # 1. Passive (stored with is_innate=True so adapter maps it directly to the Passive slot!)
    raw_p = raw_c.get("passive") or {}
    p_img_name = str((raw_p.get("image") or {}).get("full", ""))
    if raw_p.get("name"):
        abilities.append(
            AbilityInfo(
                id=key_id * 100,
                internal_name=f"{short}_passive",
                name=_clean_lol_html(str(raw_p.get("name", ""))),
                hero_id=key_id,
                hero_name=full_zh,
                description=_clean_lol_html(str(raw_p.get("description", ""))),
                behavior="被动技能",
                is_innate=True,
                icon_path=str(icons_dir / "abilities" / p_img_name) if p_img_name else "",
            )
        )

    # 2. Q / W / E / R abilities
    key_labels = ["Q", "W", "E", "R"]
    for idx, sp in enumerate((raw_c.get("spells") or [])[:4]):
        sp_id = str(sp.get("id", f"{slug}_{idx}"))
        sp_img = str((sp.get("image") or {}).get("full", f"{sp_id}.png"))
        cd_burn = str(sp.get("cooldownBurn", "") or "")
        if cd_burn in ("0", "0/0/0/0/0"):
            cd_burn = ""
        cost_burn = str(sp.get("costBurn", "") or "")
        if cost_burn in ("0", "0/0/0/0/0"):
            cost_burn = ""
        range_burn = str(sp.get("rangeBurn", "") or "")

        specials: list[SpecialValue] = []
        if range_burn and range_burn not in ("0", "self", "25000"):
            specials.append(SpecialValue(label="施法距离", values=range_burn))

        if bin_spells is not None:
            desc, extra_svs = resolve_lol_spell_tooltip(sp, bin_spells)
            for lbl, val in extra_svs:
                specials.append(SpecialValue(label=lbl, values=val))
        else:
            desc = _clean_lol_html(str(sp.get("description", "")))
        abilities.append(
            AbilityInfo(
                id=key_id * 100 + idx + 1,
                internal_name=sp_id,
                name=_clean_lol_html(str(sp.get("name", ""))) or sp_id,
                hero_id=key_id,
                hero_name=full_zh,
                description=desc,
                cooldowns=cd_burn.replace("/", " / "),
                mana_costs=cost_burn.replace("/", " / "),
                behavior=f"{key_labels[idx]} 技能",
                special_values=specials,
                icon_path=str(icons_dir / "abilities" / sp_img),
            )
        )

    return HeroInfo(
        id=key_id,
        internal_name=slug,
        short_name=short,
        name=full_zh,
        english_name=f"{person} · {slug}" if person else slug,
        primary_attr=role_str,
        attack_type=atk_type,
        base_health=int(round(float(stats.get("hp", 0) or 0))),
        base_mana=int(round(float(stats.get("mp", 0) or 0))),
        damage_min=int(round(float(stats.get("attackdamage", 0) or 0))),
        damage_max=int(round(float(stats.get("attackdamage", 0) or 0))),
        armor=round(float(stats.get("armor", 0.0) or 0.0), 1),
        move_speed=int(round(float(stats.get("movespeed", 0) or 0))),
        attack_range=atk_range,
        portrait_path=str(icons_dir / "heroes" / f"{slug}.png"),
        icon_path=str(icons_dir / "heroes" / f"{slug}.png"),
        abilities=abilities,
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
        "portrait_file": Path(h.portrait_path).name,
        "abilities": [
            {
                "id": a.id,
                "internal_name": a.internal_name,
                "name": a.name,
                "hero_id": a.hero_id,
                "hero_name": a.hero_name,
                "description": a.description,
                "cooldowns": a.cooldowns,
                "mana_costs": a.mana_costs,
                "behavior": a.behavior,
                "is_innate": a.is_innate,
                "icon_file": Path(a.icon_path).name if a.icon_path else "",
                "special_values": [
                    {"label": sv.label, "values": sv.values, "is_percentage": sv.is_percentage}
                    for sv in a.special_values
                ],
            }
            for a in h.abilities
        ],
    }


def _hero_from_dict(d: dict[str, Any], icons_dir: Path) -> HeroInfo:
    pfile = d.get("portrait_file") or f"{d['internal_name']}.png"
    abilities = [
        AbilityInfo(
            id=a["id"],
            internal_name=a["internal_name"],
            name=a["name"],
            hero_id=a["hero_id"],
            hero_name=a["hero_name"],
            description=a["description"],
            cooldowns=a.get("cooldowns", ""),
            mana_costs=a.get("mana_costs", ""),
            behavior=a.get("behavior", ""),
            is_innate=a.get("is_innate", False),
            special_values=[
                SpecialValue(sv["label"], sv["values"], sv.get("is_percentage", False))
                for sv in a.get("special_values", [])
            ],
            icon_path=str(icons_dir / "abilities" / a["icon_file"]) if a.get("icon_file") else "",
        )
        for a in d.get("abilities", [])
    ]
    return HeroInfo(
        id=d["id"],
        internal_name=d["internal_name"],
        short_name=d["short_name"],
        name=d["name"],
        english_name=d.get("english_name", d["internal_name"]),
        primary_attr=d.get("primary_attr", "英雄"),
        attack_type=d.get("attack_type", "近战"),
        base_health=d.get("base_health", 0),
        base_mana=d.get("base_mana", 0),
        damage_min=d.get("damage_min", 0),
        damage_max=d.get("damage_max", 0),
        armor=d.get("armor", 0.0),
        move_speed=d.get("move_speed", 0),
        attack_range=d.get("attack_range", 0),
        portrait_path=str(icons_dir / "heroes" / pfile),
        icon_path=str(icons_dir / "heroes" / pfile),
        abilities=abilities,
    )


class LoLDataStore:
    """Manages local Riot Data Dragon zh_CN cache, icons, and visual indices for League of Legends."""

    def __init__(self) -> None:
        self.root = get_game_data_dir("lol")
        self.icons_dir = self.root / "icons"
        for sub in ("heroes", "heroes_skins", "abilities", "summoners", "items", "runes", "augments", "status"):
            (self.icons_dir / sub).mkdir(parents=True, exist_ok=True)

        self.db_json_path = self.root / "lol_heroes_zh.json"
        self.items_json_path = self.root / "lol_items_zh.json"
        self.summoners_json_path = self.root / "lol_summoners_zh.json"
        self.runes_json_path = self.root / "lol_runes_zh.json"
        self.augments_json_path = self.root / "lol_augments_zh.json"
        self.status_json_path = self.root / "lol_status_buffs_zh.json"
        self.sync_meta_path = self.root / "sync_meta.json"
        self.skin_manifest_path = self.root / "skin_manifest.json"

        self.hero_index_path = self.root / "hero_index.npz"
        self.hero_default_index_path = self.root / "hero_default_index.npz"
        self.ability_index_path = self.root / "ability_index.npz"
        self.summoner_index_path = self.root / "summoner_index.npz"
        self.item_index_path = self.root / "item_index.npz"
        self.item_cd_index_path = self.root / "item_cd_index.npz"
        self.augment_index_path = self.root / "augment_index.npz"
        self.status_color_index_path = self.root / "status_color_index.npz"
        self.status_gray_index_path = self.root / "status_gray_index.npz"

        self.heroes: dict[int, HeroInfo] = {}
        self.abilities_by_key: dict[str, AbilityInfo] = {}
        self.summoners_by_id: dict[str, AbilityInfo] = {}
        self.items_by_short: dict[str, ItemInfo] = {}
        self.augments_by_id: dict[str, AugmentInfo] = {}
        self.status_info_by_key: dict[str, AbilityInfo] = {}
        self.rune_trees: list[dict[str, Any]] = []

        self.hero_index = FeatureIndex()
        self.hero_default_index = FeatureIndex()
        self.ability_index = FeatureIndex()
        self.summoner_index = FeatureIndex()
        self.item_index = FeatureIndex()
        self.augment_index = FeatureIndex()
        self.status_color_index = FeatureIndex()
        self.status_gray_index = FeatureIndex()
        self.item_cd_keys: list[str] = []
        self.item_cd_gx: Optional[np.ndarray] = None
        self.item_cd_gy: Optional[np.ndarray] = None
        self.item_cd_chr: Optional[np.ndarray] = None

    def is_ready(self) -> bool:
        return (
            self.db_json_path.exists()
            and self.hero_index_path.exists()
            and self.ability_index_path.exists()
        )

    def get_sync_meta(self) -> dict[str, Any]:
        if not self.sync_meta_path.exists():
            return {}
        try:
            data = json.loads(self.sync_meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def get_data_version(self) -> str:
        return str(self.get_sync_meta().get("ddragon_version", "") or "")

    def _save_sync_meta(self, ver: str, skin_count: int) -> None:
        meta = {
            "ddragon_version": ver,
            "last_synced_ts": int(time.time()),
            "hero_count": len(self.heroes),
            "item_count": len(self.items_by_short),
            "skin_count": int(skin_count),
        }
        try:
            self.sync_meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def check_for_updates(self, max_age_days: float = 4.0) -> tuple[bool, str, bool]:
        """Fast (<1s) official Riot patch check.

        - If Riot released a newer Data Dragon patch (e.g. 16.24.1 -> 16.25.1), triggers a refresh
          with force_icons=True so new/reworked items, skills, and champion icons are ALWAYS overwritten,
          while skin_manifest.json size-diffing incrementally fetches only new/changed skin circles!
        - If local data hasn't checked CommunityDragon skins/tooltips in `max_age_days`, schedules a
          lightweight incremental refresh (catches mid-patch skins & hotfix icons).
        """
        meta = self.get_sync_meta()
        saved_ver = str(meta.get("ddragon_version", "") or "")
        last_ts = float(meta.get("last_synced_ts", 0) or 0)
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        try:
            with httpx.Client(headers=headers, timeout=8.0, follow_redirects=True) as client:
                resp = client.get(VERSIONS_URL)
                resp.raise_for_status()
                versions = resp.json()
                latest_ver = str(versions[0]) if versions else ""
        except Exception:
            return False, "", False

        if latest_ver and latest_ver != saved_ver:
            old_lbl = saved_ver or "旧版"
            return True, f"检测到英雄联盟新版本 {latest_ver}（本地 {old_lbl}）", True

        if last_ts > 0 and (time.time() - last_ts) >= max_age_days * 86400.0:
            return True, "例行检查英雄联盟最新皮肤头像与热修图标", False

        return False, "", False

    def _load_item_cd_index(self) -> bool:
        if not self.item_cd_index_path.exists():
            return False
        try:
            data = np.load(self.item_cd_index_path, allow_pickle=False)
            keys = [str(k) for k in data["keys"].tolist()]
            gx = data["gx"].astype(np.float32)
            gy = data["gy"].astype(np.float32)
            ch = data["chrom"].astype(np.float32)
            if len(keys) == 0 or gx.shape != (len(keys), 1024) or gy.shape != (len(keys), 1024):
                return False
            self.item_cd_keys = keys
            self.item_cd_gx = gx
            self.item_cd_gy = gy
            self.item_cd_chr = ch
            return True
        except Exception:
            return False

    def load(self) -> bool:
        if not self.db_json_path.exists():
            return False
        try:
            raw_list = json.loads(self.db_json_path.read_text(encoding="utf-8"))
            self.heroes.clear()
            self.abilities_by_key.clear()
            for d in raw_list:
                h = _hero_from_dict(d, self.icons_dir)
                self.heroes[h.id] = h
                for ab in h.abilities:
                    self.abilities_by_key[f"{h.id}:{ab.internal_name}"] = ab

            self.summoners_by_id.clear()
            if self.summoners_json_path.exists():
                for s in json.loads(self.summoners_json_path.read_text(encoding="utf-8")):
                    ab = AbilityInfo(
                        id=int(s["id"]),
                        internal_name=s["internal_name"],
                        name=s["name"],
                        hero_id=-1,
                        hero_name="召唤师技能",
                        description=s["description"],
                        cooldowns=s.get("cooldowns", ""),
                        behavior="召唤师技能",
                        icon_path=str(self.icons_dir / "summoners" / s["icon_file"]),
                    )
                    self.summoners_by_id[ab.internal_name] = ab

            self.items_by_short.clear()
            if self.items_json_path.exists():
                for it_d in json.loads(self.items_json_path.read_text(encoding="utf-8")):
                    it = ItemInfo(
                        id=int(it_d["id"]),
                        internal_name=it_d["internal_name"],
                        short_name=it_d["short_name"],
                        name=it_d["name"],
                        english_name=it_d.get("english_name", ""),
                        cost=int(it_d.get("cost", 0)),
                        neutral_tier=int(it_d.get("neutral_tier", -1)),
                        description=it_d.get("description", ""),
                        stats=it_d.get("stats", []),
                        icon_path=str(self.icons_dir / "items" / it_d["icon_file"]),
                    )
                    self.items_by_short[it.short_name] = it

            self.rune_trees = []
            if self.runes_json_path.exists():
                try:
                    raw_trees = json.loads(self.runes_json_path.read_text(encoding="utf-8"))
                    if isinstance(raw_trees, list):
                        for t in raw_trees:
                            t_copy = dict(t)
                            t_copy["icon_path"] = (
                                str(self.icons_dir / "runes" / t["icon_file"]) if t.get("icon_file") else ""
                            )
                            slots_out = []
                            for sl in t.get("slots", []):
                                r_out = []
                                for r in sl.get("runes", []):
                                    rc = dict(r)
                                    rc["icon_path"] = (
                                        str(self.icons_dir / "runes" / r["icon_file"]) if r.get("icon_file") else ""
                                    )
                                    r_out.append(rc)
                                slots_out.append({"label": sl.get("label", ""), "runes": r_out})
                            t_copy["slots"] = slots_out
                            self.rune_trees.append(t_copy)
                except Exception:
                    self.rune_trees = []

            self.augments_by_id.clear()
            if self.augments_json_path.exists():
                try:
                    for ad_d in json.loads(self.augments_json_path.read_text(encoding="utf-8")):
                        aid = str(ad_d["id"])
                        ic_f = str(ad_d.get("icon_file", ""))
                        self.augments_by_id[aid] = AugmentInfo(
                            id=aid,
                            name=str(ad_d.get("name", aid)),
                            tier=str(ad_d.get("tier", "黄金")),
                            description=str(ad_d.get("description", "")),
                            icon_path=str(self.icons_dir / "augments" / ic_f) if ic_f else "",
                        )
                except Exception:
                    self.augments_by_id.clear()

            h_ok = self.hero_index.load_npz(self.hero_index_path)
            hd_ok = self.hero_default_index.load_npz(self.hero_default_index_path)
            ab_ok = self.ability_index.load_npz(self.ability_index_path)
            sm_ok = self.summoner_index.load_npz(self.summoner_index_path) if self.summoners_by_id else True
            it_ok = self.item_index.load_npz(self.item_index_path) if self.items_by_short else True
            cd_ok = self._load_item_cd_index() if self.items_by_short else True
            aug_ok = self.augment_index.load_npz(self.augment_index_path) if self.augments_by_id else True
            if not (h_ok and hd_ok and ab_ok and sm_ok and it_ok and cd_ok):
                self.rebuild_indices()
            if self.augments_by_id and (
                not aug_ok
                or self.augment_index.matrix is None
                or self.augment_index.matrix.shape[1] != 1568
            ):
                self.rebuild_augment_index()
            self._populate_status_info()
            st_c_ok = self.status_color_index.load_npz(self.status_color_index_path)
            st_g_ok = self.status_gray_index.load_npz(self.status_gray_index_path)
            if self.status_info_by_key and not (st_c_ok and st_g_ok):
                self.rebuild_status_index()
            return len(self.heroes) > 0
        except Exception:
            return False

    def _populate_status_info(self) -> None:
        """Populate unified `status_info_by_key` from official map/CC statuses + Runes + Items + Summoners."""
        self.status_info_by_key.clear()
        idx_id = 80000

        raw_st: list[dict[str, Any]] = []
        if self.status_json_path.exists():
            try:
                raw_st = json.loads(self.status_json_path.read_text(encoding="utf-8"))
            except Exception:
                raw_st = []
        if not raw_st:
            for sid, name_zh, cat_zh, desc_zh, _ in LOL_STATUS_CATALOG:
                raw_st.append(
                    {
                        "id": sid,
                        "name": name_zh,
                        "category": cat_zh,
                        "description": desc_zh,
                        "icon_file": f"{sid}.png",
                    }
                )
        for sd in raw_st:
            sid = str(sd.get("id", "")).strip()
            if not sid:
                continue
            idx_id += 1
            ic_p = str(self.icons_dir / "status" / str(sd.get("icon_file", f"{sid}.png")))
            cat = str(sd.get("category", "状态效果"))
            self.status_info_by_key[f"status:{sid}"] = AbilityInfo(
                id=idx_id,
                internal_name=f"status_{sid}",
                name=str(sd.get("name", sid)),
                hero_id=-2,
                hero_name=f"英雄联盟 · {cat}",
                description=str(sd.get("description", "")),
                behavior=f"状态图标 · {cat}",
                icon_path=ic_p,
            )

        for tree in self.rune_trees:
            t_name = str(tree.get("name", "符文"))
            for sl in tree.get("slots", []):
                for r in sl.get("runes", []):
                    rid = str(r.get("id", "")).strip()
                    if not rid:
                        continue
                    idx_id += 1
                    desc = str(r.get("long_desc") or r.get("short_desc") or "").strip()
                    self.status_info_by_key[f"rune:{rid}"] = AbilityInfo(
                        id=idx_id,
                        internal_name=f"rune_{rid}",
                        name=str(r.get("name", rid)),
                        hero_id=-2,
                        hero_name=f"符文状态 · {t_name}",
                        description=desc,
                        behavior=f"符文状态 · {t_name}",
                        icon_path=str(r.get("icon_path", "")),
                    )

        for short, it in self.items_by_short.items():
            idx_id += 1
            stats_line = "  |  ".join(it.stats) if it.stats else ""
            full_desc = f"{stats_line}\n\n{it.description}".strip() if stats_line else it.description
            self.status_info_by_key[f"item:{short}"] = AbilityInfo(
                id=idx_id,
                internal_name=f"item_{short}",
                name=it.name,
                hero_id=-2,
                hero_name="装备状态",
                description=full_desc,
                behavior="装备被动 / 冷却状态",
                icon_path=it.icon_path,
            )

        for sm_id, sm in self.summoners_by_id.items():
            self.status_info_by_key[f"sum:{sm_id}"] = sm

    def sync_status_buffs(self, force_icons: bool = False) -> tuple[int, int]:
        """Download official LoL status buff & debuff icons and rebuild dual color/gray status indices."""
        entries, downloaded = sync_lol_status_icons(self.icons_dir, force=force_icons)
        self.status_json_path.write_text(
            json.dumps(entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._populate_status_info()
        self.rebuild_status_index()
        return len(self.status_info_by_key), downloaded

    def rebuild_status_index(self) -> None:
        """Build dual stack-digit-masked color & grayscale indices for ALL LoL status buffs & debuffs."""
        c_entries: list[tuple[str, np.ndarray]] = []
        g_entries: list[tuple[str, np.ndarray]] = []
        for skey, ab in self.status_info_by_key.items():
            if not ab.icon_path:
                continue
            ic = load_image_unicode(ab.icon_path)
            if ic is None or ic.size == 0:
                continue
            c_entries.append((skey, compute_lol_status_color_desc(ic)))
            g_entries.append((skey, compute_lol_status_gray_desc(ic)))
            if skey.startswith("rune:"):
                h, w = ic.shape[:2]
                m = max(1, int(round(min(h, w) * 0.08)))
                if h - 2 * m >= 16 and w - 2 * m >= 16:
                    sub = ic[m : h - m, m : w - m]
                    c_entries.append((skey, compute_lol_status_color_desc(sub)))
                    g_entries.append((skey, compute_lol_status_gray_desc(sub)))
        self.status_color_index.build(c_entries)
        self.status_gray_index.build(g_entries)
        if c_entries:
            self.status_color_index.save_npz(self.status_color_index_path, use_fp16=True)
        if g_entries:
            self.status_gray_index.save_npz(self.status_gray_index_path, use_fp16=True)

    def sync_skin_portraits(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force: bool = False,
    ) -> tuple[int, int]:
        """Download all official in-game circular skin HUD portraits (*_circle*.png) from CommunityDragon.

        Uses skin_manifest.json ({filename: remote_size}) so newly released skins AND reworked/replaced
        skin icons (whose remote file size changed) are downloaded incrementally without re-fetching
        thousands of unchanged PNGs.
        Alpha-crops each circular PNG to its opaque bounding box and saves a compact 64x64 RGB PNG
        into icons/heroes_skins/{hero_id}__{filename} for fast, accurate bottom-left portrait matching.
        Returns (total_skin_files_present, newly_downloaded_count).
        """
        if not self.heroes:
            return 0, 0
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        skins_dir = self.icons_dir / "heroes_skins"
        skins_dir.mkdir(parents=True, exist_ok=True)

        old_manifest: dict[str, int] = {}
        if self.skin_manifest_path.exists():
            try:
                loaded = json.loads(self.skin_manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    old_manifest = {str(k): int(v) for k, v in loaded.items()}
            except Exception:
                old_manifest = {}
        new_manifest: dict[str, int] = dict(old_manifest)

        all_heroes = sorted(self.heroes.values(), key=lambda h: h.id)
        tot_h = len(all_heroes)
        dl_tasks: list[tuple[Path, str, str, int]] = []

        def _list_hero_circles(h: HeroInfo) -> list[tuple[Path, str, str, int]]:
            slug = h.internal_name.lower()
            url = CDRAGON_HUD_JSON_URL.format(slug=slug)
            found: list[tuple[Path, str, str, int]] = []
            with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as c:
                for _ in range(2):
                    try:
                        r = c.get(url)
                        if r.status_code != 200:
                            break
                        items = r.json()
                        for entry in items:
                            fname = str(entry.get("name", ""))
                            fl = fname.lower()
                            if "circle" in fl and fl.endswith(".png"):
                                key_name = f"{h.id}__{fl}"
                                out_path = skins_dir / key_name
                                raw_url = CDRAGON_HUD_RAW_URL.format(slug=slug, fname=fname)
                                r_size = int(entry.get("size", 0) or 0)
                                found.append((out_path, raw_url, key_name, r_size))
                        break
                    except Exception:
                        continue
            return found

        done_h = 0
        with ThreadPoolExecutor(max_workers=20) as pool:
            futs = [pool.submit(_list_hero_circles, h) for h in all_heroes]
            for fut in as_completed(futs):
                done_h += 1
                try:
                    entries = fut.result()
                    for out_path, raw_url, key_name, r_size in entries:
                        prev_size = old_manifest.get(key_name)
                        file_missing = (not out_path.exists()) or (out_path.stat().st_size < 120)
                        size_changed = (r_size > 0 and prev_size is not None and prev_size != r_size)
                        if force or file_missing or size_changed:
                            dl_tasks.append((out_path, raw_url, key_name, r_size))
                        elif r_size > 0 and prev_size is None:
                            # File already exists locally from an older sync without manifest; record size!
                            new_manifest[key_name] = r_size
                except Exception:
                    pass
                if progress_cb and (done_h % 20 == 0 or done_h == tot_h):
                    progress_cb(done_h, tot_h, f"正在检索英雄联盟皮肤头像目录 ({done_h}/{tot_h})...")

        downloaded = 0
        if dl_tasks:
            tot_dl = len(dl_tasks)
            done_dl = 0

            def _dl_skin(kv: tuple[Path, str, str, int]) -> tuple[bool, str, int]:
                target, url, key_name, r_size = kv
                with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as c:
                    for _ in range(3):
                        try:
                            r = c.get(url)
                            if r.status_code != 200 or len(r.content) < 120:
                                return False, key_name, r_size
                            arr = np.frombuffer(r.content, dtype=np.uint8)
                            img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
                            if img is None or img.size == 0:
                                return False, key_name, r_size
                            # Alpha-crop circular HUD PNG to exact opaque circle bounds!
                            if img.ndim == 3 and img.shape[2] == 4:
                                a = img[:, :, 3]
                                ys, xs = np.where(a > 20)
                                if len(xs) >= 16 and len(ys) >= 16:
                                    img = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1, :3]
                                else:
                                    img = img[:, :, :3]
                            elif img.ndim == 2:
                                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                            small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
                            ok, buf = cv2.imencode(".png", small)
                            if ok:
                                target.write_bytes(buf.tobytes())
                                return True, key_name, r_size
                            return False, key_name, r_size
                        except Exception:
                            continue
                return False, key_name, r_size

            with ThreadPoolExecutor(max_workers=24) as pool:
                futs = [pool.submit(_dl_skin, kv) for kv in dl_tasks]
                for fut in as_completed(futs):
                    done_dl += 1
                    try:
                        ok, key_name, r_size = fut.result()
                        if ok:
                            downloaded += 1
                            if r_size > 0:
                                new_manifest[key_name] = r_size
                    except Exception:
                        pass
                    if progress_cb and (done_dl % 60 == 0 or done_dl == tot_dl):
                        progress_cb(done_dl, tot_dl, f"正在更新英雄联盟皮肤头像 ({done_dl}/{tot_dl})...")

        try:
            self.skin_manifest_path.write_text(
                json.dumps(new_manifest, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
        except Exception:
            pass

        present = sum(1 for _ in skins_dir.glob("*__*.png"))
        return present, downloaded

    def rebuild_indices(self, progress_cb: Optional[Callable[[int, int, str], None]] = None) -> None:
        """Build square RGB-ZNCC visual indices for LoL champions (+ all skin HUD circles), abilities, summoners, items."""
        hero_default_entries: list[tuple[str, Any]] = []
        hero_entries: list[tuple[str, Any]] = []
        ab_entries: list[tuple[str, Any]] = []
        sm_entries: list[tuple[str, Any]] = []
        item_entries: list[tuple[str, Any]] = []

        all_heroes = list(self.heroes.values())
        tot = max(1, len(all_heroes))
        for idx, h in enumerate(all_heroes, start=1):
            if progress_cb and (idx % 20 == 0 or idx == tot):
                progress_cb(idx, tot, f"构建英雄联盟视觉索引 ({idx}/{tot})...")
            p_img = load_image_unicode(h.portrait_path)
            if p_img is not None:
                # Inner 75% square RGB-ZNCC fits cleanly inside LoL's circular portrait frame!
                v_norm = compute_ability_zncc_descriptor(p_img)
                v_cd = compute_ability_zncc_descriptor(compute_cooldown_variant(p_img))
                hero_default_entries.append((str(h.id), v_norm))
                hero_default_entries.append((str(h.id), v_cd))
                hero_entries.append((str(h.id), v_norm))
                hero_entries.append((str(h.id), v_cd))

            for ab in h.abilities:
                a_img = load_image_unicode(ab.icon_path)
                if a_img is None:
                    continue
                key = f"{h.id}:{ab.internal_name}"
                ab_entries.append((key, compute_ability_zncc_descriptor(a_img)))
                ab_entries.append((key, compute_ability_zncc_descriptor(compute_cooldown_variant(a_img))))

        # Index ALL official skin circular HUD portraits into hero_index (for bottom-left champion portrait!),
        # AND index every champion's BASE HUD circle (*_circle_0.png / *_circle.png) into hero_default_index
        # because the 4 teammate circles above the minimap use Riot's base circular HUD crop (NOT square DDragon)!
        skins_dir = self.icons_dir / "heroes_skins"
        if skins_dir.exists():
            skin_files = sorted(skins_dir.glob("*__*.png"))
            tot_sk = len(skin_files)
            for s_idx, sf in enumerate(skin_files, start=1):
                if progress_cb and (s_idx % 250 == 0 or s_idx == tot_sk):
                    progress_cb(s_idx, tot_sk, f"索引英雄皮肤头像 ({s_idx}/{tot_sk})...")
                parts = sf.name.split("__", 1)
                prefix = parts[0]
                if not prefix.isdigit() or int(prefix) not in self.heroes:
                    continue
                s_img = load_image_unicode(sf)
                if s_img is None:
                    continue
                v_sn = compute_ability_zncc_descriptor(s_img)
                v_sc = compute_ability_zncc_descriptor(compute_cooldown_variant(s_img))
                hero_entries.append((prefix, v_sn))
                hero_entries.append((prefix, v_sc))
                fname_l = parts[1].lower() if len(parts) > 1 else ""
                if fname_l.endswith(("_circle_0.png", "_circle.png", "circle_0.png", "_circle_default.png")):
                    hero_default_entries.append((prefix, v_sn))
                    hero_default_entries.append((prefix, v_sc))

        for sm_id, sm in self.summoners_by_id.items():
            s_img = load_image_unicode(sm.icon_path)
            if s_img is None:
                continue
            sm_entries.append((sm_id, compute_ability_zncc_descriptor(s_img)))
            sm_entries.append((sm_id, compute_ability_zncc_descriptor(compute_cooldown_variant(s_img))))

        # LoL items are SQUARE 1:1 (64x64)! Build both RGB-ZNCC and 32x32 Sobel+Hue CD index
        cd_keys: list[str] = []
        cd_gx: list[np.ndarray] = []
        cd_gy: list[np.ndarray] = []
        cd_chr: list[np.ndarray] = []

        for short, it in self.items_by_short.items():
            i_img = load_image_unicode(it.icon_path)
            if i_img is None:
                continue
            item_entries.append((short, compute_ability_zncc_descriptor(i_img)))
            item_entries.append((short, compute_ability_zncc_descriptor(compute_cooldown_variant(i_img))))
            if it.neutral_tier >= 0:
                gray_bgr = cv2.cvtColor(cv2.cvtColor(i_img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                item_entries.append((short, compute_ability_zncc_descriptor(gray_bgr)))

            tr = cv2.resize(i_img, (32, 32), interpolation=cv2.INTER_AREA)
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
            cd_keys.append(short)
            cd_gx.append(gx)
            cd_gy.append(gy)
            cd_chr.append(c)

        self.hero_default_index.build(hero_default_entries)
        self.hero_index.build(hero_entries)
        self.ability_index.build(ab_entries)
        self.summoner_index.build(sm_entries)
        self.item_index.build(item_entries)

        self.hero_default_index.save_npz(self.hero_default_index_path)
        self.hero_index.save_npz(self.hero_index_path, use_fp16=True)
        self.ability_index.save_npz(self.ability_index_path)
        if sm_entries:
            self.summoner_index.save_npz(self.summoner_index_path)
        if item_entries:
            self.item_index.save_npz(self.item_index_path)
        if cd_keys:
            self.item_cd_keys = cd_keys
            self.item_cd_gx = np.stack(cd_gx).astype(np.float32)
            self.item_cd_gy = np.stack(cd_gy).astype(np.float32)
            self.item_cd_chr = np.stack(cd_chr).astype(np.float32)
            np.savez_compressed(
                self.item_cd_index_path,
                keys=np.asarray(cd_keys),
                gx=self.item_cd_gx.astype(np.float16),
                gy=self.item_cd_gy.astype(np.float16),
                chrom=self.item_cd_chr,
            )

    def sync_from_official(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force_icons: bool = False,
    ) -> tuple[bool, str]:
        """Download all League of Legends champions, spells, summoners, items & icons from Riot Data Dragon."""
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        dl_tasks: dict[Path, str] = {}

        try:
            if progress_cb:
                progress_cb(0, 100, "正在获取英雄联盟最新版本...")
            with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
                ver = str(client.get(VERSIONS_URL).json()[0])
                base = CDN_BASE.format(ver=ver)
                champ_summary = client.get(f"{base}/data/zh_CN/champion.json").json()["data"]
                summ_raw = client.get(f"{base}/data/zh_CN/summoner.json").json()["data"]
                item_raw = client.get(f"{base}/data/zh_CN/item.json").json()["data"]
                try:
                    runes_raw = client.get(f"{base}/data/zh_CN/runesReforged.json").json()
                except Exception:
                    runes_raw = []
                try:
                    cdragon_perks = client.get(CDRAGON_PERKS_ZH_URL, timeout=15.0).json()
                except Exception:
                    cdragon_perks = []
        except Exception as exc:
            return False, f"拉取英雄联盟官方数据失败: {exc}"

        # 1. Fetch detailed champion zh_CN data concurrently
        champ_slugs = sorted(champ_summary.keys())
        tot_c = len(champ_slugs)
        parsed_heroes: list[HeroInfo] = []

        def _fetch_champ(slug: str) -> Optional[HeroInfo]:
            with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as c:
                r = c.get(f"{base}/data/zh_CN/champion/{slug}.json")
                r.raise_for_status()
                obj = r.json()["data"].get(slug)
                if not obj:
                    return None
                bin_spells: dict[str, dict[str, Any]] = {}
                try:
                    rb = c.get(CDRAGON_BIN_URL.format(slug=slug.lower()), timeout=12.0)
                    if rb.status_code == 200:
                        bin_spells = _extract_spell_objects(rb.json())
                except Exception:
                    pass
                return _parse_champion(obj, self.icons_dir, bin_spells=bin_spells)

        done_c = 0
        with ThreadPoolExecutor(max_workers=18) as pool:
            futs = [pool.submit(_fetch_champ, slug) for slug in champ_slugs]
            for fut in as_completed(futs):
                done_c += 1
                try:
                    h = fut.result()
                    if h is not None:
                        parsed_heroes.append(h)
                except Exception:
                    pass
                if progress_cb and (done_c % 12 == 0 or done_c == tot_c):
                    progress_cb(done_c, tot_c, f"正在同步英雄联盟中文技能 ({done_c}/{tot_c})...")

        if not parsed_heroes:
            return False, "未能解析到英雄联盟英雄数据。"

        parsed_heroes.sort(key=lambda x: x.id)
        self.heroes = {h.id: h for h in parsed_heroes}
        self.abilities_by_key = {
            f"{h.id}:{ab.internal_name}": ab for h in parsed_heroes for ab in h.abilities
        }
        self.db_json_path.write_text(
            json.dumps([_hero_to_dict(h) for h in parsed_heroes], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Queue champion & spell icons
        for h in parsed_heroes:
            hp = Path(h.portrait_path)
            if force_icons or not hp.exists():
                dl_tasks[hp] = f"{base}/img/champion/{hp.name}"
            for ab in h.abilities:
                if not ab.icon_path:
                    continue
                ap = Path(ab.icon_path)
                if force_icons or not ap.exists():
                    kind_dir = "passive" if ab.is_innate else "spell"
                    dl_tasks[ap] = f"{base}/img/{kind_dir}/{ap.name}"

        # 2. Parse Summoner Spells
        summ_list: list[dict[str, Any]] = []
        self.summoners_by_id.clear()
        for sid, sdata in summ_raw.items():
            if sid not in CORE_SUMMONER_IDS:
                continue
            img_name = str((sdata.get("image") or {}).get("full", f"{sid}.png"))
            ab = AbilityInfo(
                id=int(sdata.get("key", 0) or 0),
                internal_name=sid,
                name=_clean_lol_html(str(sdata.get("name", sid))),
                hero_id=-1,
                hero_name="召唤师技能",
                description=_clean_lol_html(str(sdata.get("description", ""))),
                cooldowns=str(sdata.get("cooldownBurn", "")),
                behavior="召唤师技能",
                icon_path=str(self.icons_dir / "summoners" / img_name),
            )
            self.summoners_by_id[sid] = ab
            summ_list.append(
                {
                    "id": ab.id,
                    "internal_name": ab.internal_name,
                    "name": ab.name,
                    "description": ab.description,
                    "cooldowns": ab.cooldowns,
                    "icon_file": img_name,
                }
            )
            sp = Path(ab.icon_path)
            if force_icons or not sp.exists():
                dl_tasks[sp] = f"{base}/img/spell/{img_name}"
        self.summoners_json_path.write_text(
            json.dumps(summ_list, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # 3. Parse ALL Summoner's Rift / ARAM items (automatically includes future rune/quest/evolved/new-season items!)
        # Note: 2055 (Control Ward) sits in MAIN inventory slots, NOT the Trinket slot!
        TRINKET_IDS = {"2052", "220013", "3330", "3340", "3348", "3363", "3364"}
        KEEP_CHAMP_ITEMS = {"3330", "3599"}
        # Exclude internal turret plating/fortification buffs (1500..1599), Recall (2001/2007), GP shop-only ults, dummies
        IGNORE_ITEM_IDS = {"2001", "2007", "2403", "3901", "3902", "3903", "7050"}
        by_name: dict[str, tuple[int, ItemInfo, str]] = {}
        for iid_str, idata in item_raw.items():
            if not iid_str.isdigit():
                continue
            iid = int(iid_str)
            # Skip Arena/Swarm/Ornn special mode IDs (>= 10000) and turret internal buff IDs (1500..1599)
            if iid < 1000 or iid >= 10000 or (1500 <= iid < 1600) or iid_str in IGNORE_ITEM_IDS:
                continue
            maps = idata.get("maps") or {}
            in_sr = bool(maps.get("11", False))
            in_aram = bool(maps.get("12", False))
            if not (in_sr or in_aram) and iid_str not in TRINKET_IDS:
                continue
            if idata.get("requiredChampion") and iid_str not in KEEP_CHAMP_ITEMS:
                continue
            if idata.get("requiredAlly"):
                continue
            name_zh = _clean_lol_html(str(idata.get("name", "")))
            if not name_zh:
                continue
            gold = int((idata.get("gold") or {}).get("total", 0) or 0)
            stats, desc = _parse_lol_item_desc(str(idata.get("description", "")))
            img_name = str((idata.get("image") or {}).get("full", f"{iid_str}.png"))
            is_trinket = iid_str in TRINKET_IDS or ("Trinket" in (idata.get("tags") or []))
            it = ItemInfo(
                id=iid,
                internal_name=f"lol_item_{iid_str}",
                short_name=iid_str,
                name=name_zh,
                english_name=f"LOL #{iid_str}",
                cost=gold,
                neutral_tier=0 if is_trinket else -1,  # reuse neutral_tier=0 to mark Trinket wards!
                description=desc,
                stats=stats,
                icon_path=str(self.icons_dir / "items" / img_name),
            )
            prio = (2 if in_sr else 1, len(desc))
            prev = by_name.get(name_zh)
            if prev is None or prio > (prev[0], len(prev[1].description)):
                by_name[name_zh] = (prio[0], it, img_name)

        self.items_by_short.clear()
        items_out: list[dict[str, Any]] = []
        for _, it, img_name in sorted(by_name.values(), key=lambda x: x[1].id):
            self.items_by_short[it.short_name] = it
            items_out.append(
                {
                    "id": it.id,
                    "internal_name": it.internal_name,
                    "short_name": it.short_name,
                    "name": it.name,
                    "english_name": it.english_name,
                    "cost": it.cost,
                    "neutral_tier": it.neutral_tier,
                    "description": it.description,
                    "stats": it.stats,
                    "icon_file": img_name,
                }
            )
            ip = Path(it.icon_path)
            if force_icons or not ip.exists():
                dl_tasks[ip] = f"{base}/img/item/{img_name}"

        self.items_json_path.write_text(
            json.dumps(items_out, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # 3b. Parse Official Latest Runes Reforged (5 Rune Trees + 3 rows of live Stat Shards!)
        if runes_raw:
            runes_dir = self.icons_dir / "runes"
            runes_dir.mkdir(parents=True, exist_ok=True)
            tier_labels = ["基石符文", "第 1 层符文", "第 2 层符文", "第 3 层符文"]
            parsed_trees: list[dict[str, Any]] = []
            for t in sorted(runes_raw, key=lambda x: RUNE_TREE_ORDER.get(int(x.get("id", 9999)), 99)):
                tid = int(t.get("id", 0))
                tkey = str(t.get("key", ""))
                tname = _clean_lol_html(str(t.get("name", tkey)))
                t_icon_rel = str(t.get("icon", "")).lstrip("/")
                t_icon_file = f"tree_{tid}.png"
                if t_icon_rel:
                    tp = runes_dir / t_icon_file
                    if force_icons or not tp.exists():
                        dl_tasks[tp] = f"{DDRAGON_IMG_ROOT}/{t_icon_rel}"

                slots_parsed: list[dict[str, Any]] = []
                for s_idx, sl in enumerate(t.get("slots") or []):
                    lbl = tier_labels[s_idx] if s_idx < len(tier_labels) else f"第 {s_idx} 层符文"
                    r_list: list[dict[str, Any]] = []
                    for r in sl.get("runes") or []:
                        rid = int(r.get("id", 0))
                        r_icon_rel = str(r.get("icon", "")).lstrip("/")
                        r_icon_file = f"rune_{rid}.png"
                        if r_icon_rel:
                            rp = runes_dir / r_icon_file
                            if force_icons or not rp.exists():
                                dl_tasks[rp] = f"{DDRAGON_IMG_ROOT}/{r_icon_rel}"
                        r_list.append(
                            {
                                "id": rid,
                                "key": str(r.get("key", "")),
                                "name": _clean_lol_html(str(r.get("name", ""))),
                                "short_desc": _clean_lol_html(str(r.get("shortDesc", ""))),
                                "long_desc": _clean_lol_html(str(r.get("longDesc", ""))),
                                "icon_file": r_icon_file,
                                "is_keystone": s_idx == 0,
                            }
                        )
                    slots_parsed.append({"label": lbl, "runes": r_list})

                parsed_trees.append(
                    {
                        "id": tid,
                        "key": tkey,
                        "name": tname,
                        "color": RUNE_TREE_COLORS.get(tkey, "#D8B268"),
                        "icon_file": t_icon_file,
                        "slots": slots_parsed,
                    }
                )

            # Append live Stat Shards (属性碎片) from CommunityDragon perks.json
            if isinstance(cdragon_perks, list) and cdragon_perks:
                perk_by_id = {int(p.get("id", 0)): p for p in cdragon_perks if isinstance(p, dict)}
                shard_slots: list[dict[str, Any]] = []
                for row_lbl, pids in STAT_SHARD_ROWS:
                    row_runes: list[dict[str, Any]] = []
                    for pid in pids:
                        p = perk_by_id.get(pid)
                        if not p:
                            continue
                        raw_ip = str(p.get("iconPath", "")).replace("/lol-game-data/assets/", "").lstrip("/")
                        s_file = f"shard_{pid}.png"
                        if raw_ip:
                            sp = runes_dir / s_file
                            if force_icons or not sp.exists():
                                dl_tasks[sp] = f"{CDRAGON_ASSETS_BASE}/{raw_ip.lower()}"
                        s_short = _clean_lol_html(str(p.get("shortDesc", "")))
                        s_long = _clean_lol_html(str(p.get("longDesc", ""))) or s_short
                        row_runes.append(
                            {
                                "id": pid,
                                "key": f"StatShard_{pid}",
                                "name": _clean_lol_html(str(p.get("name", ""))),
                                "short_desc": s_short,
                                "long_desc": s_long,
                                "icon_file": s_file,
                                "is_keystone": False,
                            }
                        )
                    if row_runes:
                        shard_slots.append({"label": row_lbl, "runes": row_runes})
                if shard_slots:
                    parsed_trees.append(
                        {
                            "id": 5000,
                            "key": "StatShards",
                            "name": "属性碎片",
                            "color": RUNE_TREE_COLORS["StatShards"],
                            "icon_file": "shard_5008.png",
                            "slots": shard_slots,
                        }
                    )

            self.runes_json_path.write_text(
                json.dumps(parsed_trees, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            # Refresh in-memory rune_trees with resolved absolute icon_path
            self.rune_trees = []
            for t in parsed_trees:
                tc = dict(t)
                tc["icon_path"] = str(runes_dir / t["icon_file"]) if t.get("icon_file") else ""
                tc["slots"] = [
                    {
                        "label": sl["label"],
                        "runes": [
                            dict(r, icon_path=str(runes_dir / r["icon_file"]) if r.get("icon_file") else "")
                            for r in sl["runes"]
                        ],
                    }
                    for sl in t["slots"]
                ]
                self.rune_trees.append(tc)

        # 4. Download missing icons concurrently
        if dl_tasks:
            tot_dl = len(dl_tasks)
            done_dl = 0

            def _dl_one(kv: tuple[Path, str]) -> bool:
                target, url = kv
                target.parent.mkdir(parents=True, exist_ok=True)
                with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as c:
                    for _ in range(3):
                        try:
                            r = c.get(url)
                            if r.status_code == 200 and len(r.content) > 120:
                                target.write_bytes(r.content)
                                return True
                            return False
                        except Exception:
                            continue
                return False

            with ThreadPoolExecutor(max_workers=24) as pool:
                futs = [pool.submit(_dl_one, kv) for kv in dl_tasks.items()]
                for fut in as_completed(futs):
                    done_dl += 1
                    if progress_cb and (done_dl % 35 == 0 or done_dl == tot_dl):
                        progress_cb(done_dl, tot_dl, f"正在下载英雄联盟图标 ({done_dl}/{tot_dl})...")

        # Skin sync always uses skin_manifest.json size-diffing (downloads ONLY missing or resized/reworked skins!)
        skin_present, skin_new = self.sync_skin_portraits(progress_cb=progress_cb, force=False)
        try:
            self.sync_aram_augments_and_items(progress_cb=progress_cb, force_icons=force_icons)
        except Exception:
            pass
        self.rebuild_indices(progress_cb=progress_cb)
        self._save_sync_meta(ver=ver, skin_count=skin_present)
        skin_note = f"含 {skin_present} 皮肤头像" + (f"，新增/更新 {skin_new}" if skin_new else "")
        aug_note = f" / {len(self.augments_by_id)} 海克斯强化" if self.augments_by_id else ""
        msg = (
            f"英雄联盟 ({ver}) 同步完成！{len(self.heroes)} 位英雄（{skin_note}）/ "
            f"{len(self.abilities_by_key)} 个技能 / {len(self.summoners_by_id)} 个召唤师技能 / "
            f"{len(self.items_by_short)} 件装备{aug_note}。"
        )
        return True, msg

    def rebuild_augment_index(self) -> int:
        """Build 4-scale alpha-pure 64x64 SR visual index (1568-dim) for ARAM: Mayhem & Arena Hex Augments."""
        entries: list[tuple[str, np.ndarray]] = []
        for aid, aug in self.augments_by_id.items():
            for vec in _render_lol_augment_scales(aug.icon_path, size=28):
                entries.append((aid, vec))
        self.augment_index.build(entries)
        if entries:
            self.augment_index.save_npz(self.augment_index_path, use_fp16=True)
        return len(entries)

    def sync_aram_augments_and_items(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force_icons: bool = False,
    ) -> tuple[int, int]:
        """Sync ALL LoL 海克斯大乱斗 (ARAM: Mayhem) & Arena Hex Augments + ARAM-exclusive items from CommunityDragon.

        Returns (augment_count, added_item_count).
        """
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        aug_dir = self.icons_dir / "augments"
        aug_dir.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb(0, 100, "正在同步英雄联盟海克斯大乱斗强化符文与专属装备...")

        with httpx.Client(headers=headers, timeout=30.0, follow_redirects=True) as client:
            ca_raw = client.get(CDRAGON_CHERRY_AUGMENTS_ZH_URL).json()
            try:
                arena_raw = client.get(CDRAGON_ARENA_ZH_URL).json().get("augments", [])
            except Exception:
                arena_raw = []
            try:
                st_raw = client.get(CDRAGON_STRINGTABLE_ZH_URL).json()
                st_entries: dict[str, str] = st_raw.get("entries", st_raw) if isinstance(st_raw, dict) else {}
            except Exception:
                st_entries = {}
            try:
                cd_items = client.get(CDRAGON_ITEMS_ZH_URL).json()
            except Exception:
                cd_items = []
            # Fetch official ARAM: Mayhem (kiwi / kiwi_jade) & Arena (cherry / map30) bin.json files
            # so every augment gets exact live-patch numeric DataValues & mSpellCalculations!
            bin_blobs: list[dict[str, Any]] = []
            for b_url in CDRAGON_AUGMENT_BIN_URLS:
                try:
                    rb = client.get(b_url)
                    if rb.status_code == 200:
                        bdata = rb.json()
                        if isinstance(bdata, dict):
                            bin_blobs.append(bdata)
                except Exception:
                    continue

        # Build fast description lookups from arena/zh_cn.json + official bin.json + lol.stringtable.json
        st_low = {k.lower(): str(v) for k, v in st_entries.items()}
        # Reverse index: exact Chinese name -> prefix (e.g. '泰坦的坚决' -> 'kiwi_augment_imthejuggernaut')
        st_prefix_by_name: dict[str, list[str]] = {}
        for k_l, v_s in st_low.items():
            if k_l.endswith("_name") and any(tag in k_l for tag in ("kiwi", "cherry", "aram", "augment")):
                nm_clean = v_s.strip()
                if nm_clean:
                    st_prefix_by_name.setdefault(nm_clean, []).append(k_l[:-5])

        # Extract all official AugmentData + SpellObject DataValues & mSpellCalculations from bin files
        all_bin_spells: dict[str, dict[str, Any]] = {}
        all_bin_quests: dict[str, int] = {}
        aug_bin_map: dict[str, dict[str, Any]] = {}
        for bdata in bin_blobs:
            for k, obj in bdata.items():
                if not isinstance(obj, dict):
                    continue
                kl = k.lower()
                if obj.get("__type") == "SpellObject" and isinstance(obj.get("mSpell"), dict):
                    all_bin_spells.setdefault(kl, obj["mSpell"])
                    sn = str(obj.get("mScriptName") or "").lower()
                    if sn:
                        all_bin_spells.setdefault(sn, obj["mSpell"])
                elif isinstance(obj.get("Milestones"), list) and obj["Milestones"]:
                    m0 = obj["Milestones"][0]
                    if isinstance(m0, dict):
                        for mk, mv in m0.items():
                            if isinstance(mv, (int, float)) and mv > 0:
                                all_bin_quests.setdefault(kl, int(round(mv)))
                                break
        for bdata in bin_blobs:
            for k, obj in bdata.items():
                if not isinstance(obj, dict) or obj.get("__type") != "AugmentData":
                    continue
                aid_b = str(obj.get("AugmentNameId") or "").strip()
                if not aid_b:
                    continue
                al = aid_b.lower()
                root_sp = str(obj.get("RootSpell") or "").lower()
                m_sp = all_bin_spells.get(root_sp) or all_bin_spells.get(root_sp.rsplit("/", 1)[-1])
                entry_b = aug_bin_map.get(al)
                if entry_b is None:
                    entry_b = {
                        "tooltip_tra": str(obj.get("AugmentTooltipTra") or "").lower(),
                        "desc_tra": str(obj.get("DescriptionTra") or "").lower(),
                        "m_spell": m_sp,
                        "extra_dvs": {},
                        "extra_calcs": {},
                    }
                    aug_bin_map[al] = entry_b
                else:
                    if not entry_b["tooltip_tra"]:
                        entry_b["tooltip_tra"] = str(obj.get("AugmentTooltipTra") or "").lower()
                    if not entry_b["desc_tra"]:
                        entry_b["desc_tra"] = str(obj.get("DescriptionTra") or "").lower()
                    if entry_b["m_spell"] is None and m_sp is not None:
                        entry_b["m_spell"] = m_sp
                # Extract quest requirement milestone if linked via QuestData (or hashed quest field like '{3ed971bd}')
                for qv in obj.values():
                    if isinstance(qv, dict) and isinstance(qv.get("Quest"), str):
                        q_ref = qv["Quest"].lower()
                        if q_ref in all_bin_quests:
                            entry_b["extra_dvs"].setdefault("questrequirement", [float(all_bin_quests[q_ref])])
                            break
                # Merge sub-spell DataValues & Calculations from the same augment folder
                folder = k.lower() + "/"
                for sk, sp_d in all_bin_spells.items():
                    if sk.startswith(folder):
                        for dvk, dvv in _get_data_values(sp_d).items():
                            entry_b["extra_dvs"].setdefault(dvk, dvv)
                        for ck, cv in (sp_d.get("mSpellCalculations") or {}).items():
                            entry_b["extra_calcs"].setdefault(ck, cv)

        def _fmt_dv(val: Any, mult: float) -> str:
            if isinstance(val, list):
                nums = [float(x) for x in val if isinstance(x, (int, float))]
                non_zero = [x for x in nums if abs(x) > 1e-9]
                if not non_zero:
                    return "0"
                # Use representative value (or clean min~max range if scaling across levels)
                lo, hi = min(non_zero) * mult, max(non_zero) * mult
                if abs(hi - lo) < 1e-3:
                    fv = lo
                    return str(int(round(fv))) if abs(fv - round(fv)) < 1e-3 else f"{fv:.1f}".rstrip("0").rstrip(".")
                f_lo = str(int(round(lo))) if abs(lo - round(lo)) < 1e-3 else f"{lo:.1f}".rstrip("0").rstrip(".")
                f_hi = str(int(round(hi))) if abs(hi - round(hi)) < 1e-3 else f"{hi:.1f}".rstrip("0").rstrip(".")
                return f"{f_lo}~{f_hi}"
            fv = float(val) * mult
            if abs(fv - round(fv)) < 1e-3:
                return str(int(round(fv)))
            return f"{fv:.1f}".rstrip("0").rstrip(".")

        def _resolve_arena_desc(entry: dict[str, Any]) -> str:
            raw_d = str(entry.get("desc") or entry.get("tooltip") or "")
            # Expand {{ Cherry_X_Summary }} references from stringtable first
            if "{{" in raw_d:
                raw_d = re.sub(
                    r"\{\{\s*([^}\s]+)\s*\}\}",
                    lambda mm: st_low.get(mm.group(1).lower(), ""),
                    raw_d,
                )
            dvals = entry.get("dataValues") or {}
            if isinstance(dvals, dict) and raw_d:
                dv_low = {str(k).lower(): v for k, v in dvals.items()}

                def _rep(m: re.Match) -> str:
                    expr = m.group(1).strip()
                    mult = 1.0
                    if "*" in expr:
                        parts = expr.split("*", 1)
                        expr = parts[0].strip()
                        try:
                            mult = float(parts[1].strip())
                        except Exception:
                            mult = 1.0
                    val = dv_low.get(expr.lower())
                    if val is None:
                        return ""
                    try:
                        return _fmt_dv(val, mult)
                    except Exception:
                        return ""

                raw_d = re.sub(r"@([^@]+)@", _rep, raw_d)
            cleaned = _clean_lol_html(raw_d)
            cleaned = re.sub(r"%i:[^%]+%", "", cleaned)
            cleaned = re.sub(r"@[^@]+@", "一定数值", cleaned)
            cleaned = re.sub(r"\{\{[^}]+\}\}", "", cleaned)
            return re.sub(r"\n{3,}", "\n\n", cleaned).strip()

        arena_by_name: dict[str, str] = {}
        arena_by_api: dict[str, str] = {}
        arena_dvs_by_key: dict[str, dict[str, Any]] = {}
        for a in arena_raw:
            nm = str(a.get("name", "")).strip()
            api = str(a.get("apiName", "")).strip().lower()
            desc = _resolve_arena_desc(a)
            if nm and desc:
                arena_by_name[nm] = desc
            if api and desc:
                arena_by_api[api] = desc
            dvals = a.get("dataValues") or {}
            if isinstance(dvals, dict) and dvals:
                dv_l = {str(k).lower(): v for k, v in dvals.items()}
                if api:
                    arena_dvs_by_key[api] = dv_l
                if nm:
                    arena_dvs_by_key[nm] = dv_l

        UI_TOKEN_MAP = {
            "spellname": "指定",
            "spell1keybind": "Q",
            "spell2keybind": "W",
            "spell3keybind": "E",
            "spell4keybind": "R",
            "teamsize": "2",
        }
        TRACKER_KEYWORDS = (
            "已造成", "已治疗", "已格挡", "已获得", "已触发", "已减少", "已偷取",
            "已吸收", "已回复", "已叠加", "已击杀", "已消耗", "本局", "总计", "累计",
            "当前提供", "当前层数", "已提供", "已生效", "已反弹", "已闪避", "已护盾",
        )

        def _resolve_template_with_bin(
            raw_t: str,
            dvs: dict[str, list[float]],
            calcs: dict[str, Any],
            m_sp: dict[str, Any],
        ) -> tuple[str, int]:
            """Resolve a single Riot augment template string, returning (clean_text, unresolved_count)."""
            if not raw_t:
                return "", 999
            s = raw_t
            # Expand {{ ... }} references (resolve @TeamSize@ inside keys first so Cherry_SpiritLink@TeamSize@_Summary expands!)
            for _ in range(3):
                s = re.sub(r"@TeamSize@", "2", s, flags=re.I)
                if "{{" not in s:
                    break
                s = s.replace("{{SpellName}}", "指定").replace("{{spellname}}", "指定")
                s = re.sub(
                    r"\{\{\s*([^}\s@]+)\s*\}\}",
                    lambda mm: st_low.get(mm.group(1).lower(), ""),
                    s,
                )
            # Drop live-match tracker lines displaying @f1@/@f1.1*100@ or @QuestProgress@ counters
            kept_segs: list[str] = []
            for seg in re.split(r"<br\s*/?>", s, flags=re.I):
                if re.search(r"@(?:f\d+(?:\.\d+)?(?:\*[^@]+)?|QuestProgress)@", seg, flags=re.I) and (
                    "：" in seg or ":" in seg or any(w in seg for w in TRACKER_KEYWORDS)
                ):
                    continue
                kept_segs.append(seg)
            s = "<br>".join(kept_segs)

            unres_cnt = 0

            def _rep_tok(m: re.Match) -> str:
                nonlocal unres_cnt
                expr = m.group(1).strip()
                ec = re.sub(r":[^*]+$", "", expr)
                mult = 1.0
                if "*" in ec:
                    p0, p1 = ec.split("*", 1)
                    ec = p0.strip()
                    try:
                        mult = float(p1.strip())
                    except Exception:
                        mult = 1.0
                el = ec.lower()
                if el in UI_TOKEN_MAP:
                    return UI_TOKEN_MAP[el]
                c_txt = _eval_game_calculation(ec, calcs, dvs, [], max_rank=1, extra_mult=mult)
                if c_txt:
                    return c_txt
                if el in dvs and dvs[el]:
                    vals = dvs[el]
                    nz = [x for x in vals if abs(x) > 1e-9]
                    v = nz[0] if nz else vals[0]
                    return _fmt_num(v * mult)
                if el in ("cooldown", "spellcooldown"):
                    cds = m_sp.get("cooldownTime") or []
                    nz = [float(x) for x in cds if isinstance(x, (int, float)) and x > 0]
                    if nz:
                        return _fmt_num(nz[0] * mult)
                unres_cnt += 1
                return f"@{expr}@"

            resolved = re.sub(r"@([^@]+)@", _rep_tok, s)
            t = _clean_lol_html(resolved)
            t = re.sub(r"%i:[^%]+%", "", t)
            t = re.sub(r"@f\d+(?:\.\d+)?(?:\*[^@]+)?@", "", t, flags=re.I)
            t = re.sub(r"@[^@]+@", "一定数值", t)
            t = re.sub(r"\{\{[^}]+\}\}", "", t)
            t = re.sub(r"\n+已(?:造成|治疗|格挡|获得|触发|减少|回复|吸收|提供)[^。\n]*$", "", t)
            t = re.sub(r"\n{3,}", "\n\n", t).strip()
            return t, unres_cnt + t.count("一定数值")

        def _resolve_bin_desc(api_raw: str, bare: str, name_zh: str) -> str:
            binfo = aug_bin_map.get(api_raw.lower()) or aug_bin_map.get(bare)
            m_sp = (binfo.get("m_spell") or {}) if binfo else {}
            dvs: dict[str, list[float]] = dict(binfo.get("extra_dvs") or {}) if binfo else {}
            # Pull rotated-out augment fallback DataValues (e.g. ARAM_Upgrade_Cutlass)
            for fb_k in (api_raw.lower(), bare):
                for dk, dv in (ROTATED_AUGMENT_DV_FALLBACKS.get(fb_k) or {}).items():
                    dvs.setdefault(dk, dv)
            # Pull sibling bare/non-ARAM bin spells if available
            sib = aug_bin_map.get(bare)
            if sib and sib is not binfo:
                for dk, dv in (sib.get("extra_dvs") or {}).items():
                    dvs.setdefault(dk, dv)
                if isinstance(sib.get("m_spell"), dict):
                    for dk, dv in _get_data_values(sib["m_spell"]).items():
                        dvs.setdefault(dk, dv)
            dvs.update(_get_data_values(m_sp))
            # Pull arena dataValues as numeric backup
            for adv in (arena_dvs_by_key.get(bare), arena_dvs_by_key.get(name_zh)):
                if not adv:
                    continue
                for dk, dv in adv.items():
                    if dk not in dvs:
                        if isinstance(dv, list):
                            nums = [float(v) for v in dv if isinstance(v, (int, float))]
                            if nums:
                                dvs[dk] = nums
                        elif isinstance(dv, (int, float)):
                            dvs[dk] = [float(dv)]

            calcs: dict[str, Any] = dict(binfo.get("extra_calcs") or {}) if binfo else {}
            if sib and sib is not binfo:
                for ck, cv in (sib.get("extra_calcs") or {}).items():
                    calcs.setdefault(ck, cv)
                if isinstance(sib.get("m_spell"), dict):
                    for ck, cv in (sib["m_spell"].get("mSpellCalculations") or {}).items():
                        calcs.setdefault(ck, cv)
            calcs.update(m_sp.get("mSpellCalculations") or {})

            # Gather candidate raw templates (tooltip + summary + stringtable key variants + missing-ST templates)
            raw_cands: list[str] = []
            for mk in (api_raw.lower(), bare):
                if mk in MISSING_ST_TEMPLATES:
                    raw_cands.append(MISSING_ST_TEMPLATES[mk])
            if binfo:
                if binfo.get("tooltip_tra") and binfo["tooltip_tra"] in st_low:
                    raw_cands.append(st_low[binfo["tooltip_tra"]])
                if binfo.get("desc_tra") and binfo["desc_tra"] in st_low:
                    raw_cands.append(st_low[binfo["desc_tra"]])
            for ck in (
                f"kiwi_{bare}_summary",
                f"kiwi_{bare}_tooltip",
                f"kiwi_augment_{bare}_summary",
                f"kiwi_augment_{bare}_tooltip",
                f"augment_{bare}_summary",
                f"augment_{bare}_tooltip",
                f"cherry_{bare}_summary",
                f"cherry_{bare}_tooltip",
            ):
                if ck in st_low and st_low[ck] not in raw_cands:
                    raw_cands.append(st_low[ck])

            best_txt = ""
            best_key = (999, 0)
            for rt in raw_cands:
                txt, err_n = _resolve_template_with_bin(rt, dvs, calcs, m_sp)
                if not txt:
                    continue
                # Prefer FEWEST unresolved tokens, then richest/longest clean description
                score_k = (err_n, -len(txt))
                if score_k < best_key:
                    best_key = score_k
                    best_txt = txt
            return best_txt

        def _clean_st_desc(s: str) -> str:
            t = str(s)
            for _ in range(2):
                if "{{" not in t:
                    break
                t = t.replace("{{SpellName}}", "指定").replace("{{spellname}}", "指定")
                t = re.sub(
                    r"\{\{\s*([^}\s@]+)\s*\}\}",
                    lambda mm: st_low.get(mm.group(1).lower(), ""),
                    t,
                )
            t = _clean_lol_html(t)
            t = re.sub(r"%i:[^%]+%", "", t)
            t = re.sub(r"@SpellName@", "指定", t, flags=re.I)
            t = re.sub(r"@[^@]+@", "一定数值", t)
            t = re.sub(r"\{\{[^}]+\}\}", "", t)
            t = re.sub(r"\n+已(?:造成|治疗|格挡|获得|触发|减少)[^。\n]*$", "", t)
            return re.sub(r"\n{3,}", "\n\n", t).strip()

        # Sort ARAM_* entries FIRST so 海克斯大乱斗 augments take priority over duplicate Arena IDs
        sorted_ca = sorted(
            [x for x in ca_raw if isinstance(x, dict) and str(x.get("nameTRA", "")).strip()],
            key=lambda x: (0 if str(x.get("augmentNameId", "")).startswith("ARAM_") else 1, int(x.get("id", 0))),
        )

        aug_out: list[dict[str, Any]] = []
        seen_sig: set[tuple[str, str]] = set()
        dl_aug_tasks: dict[Path, str] = {}
        new_augs: dict[str, AugmentInfo] = {}

        for x in sorted_ca:
            name_zh = str(x.get("nameTRA", "")).strip()
            api_raw = str(x.get("augmentNameId", "")).strip()
            if not name_zh or not api_raw:
                continue
            tier = LOL_AUGMENT_RARITY_MAP.get(str(x.get("rarity", "")), "黄金")
            is_aram = api_raw.startswith("ARAM_")
            bare = api_raw[5:].lower() if is_aram else api_raw.lower()
            sig = (name_zh, tier)
            if sig in seen_sig:
                continue
            seen_sig.add(sig)

            # Resolve best Chinese description: compare official bin.json resolved tooltip vs arena/zh_cn.json
            # and pick whichever has FEWER unresolved '一定数值' placeholders (preferring live bin numbers on tie!)
            bin_desc = _resolve_bin_desc(api_raw, bare, name_zh)
            arena_desc = arena_by_api.get(bare) or arena_by_name.get(name_zh) or ""
            cands_desc = [d for d in (bin_desc, arena_desc) if d]
            if cands_desc:
                cands_desc.sort(key=lambda d: (d.count("一定数值"), -len(d)))
                desc = cands_desc[0]
            else:
                desc = ""
            if not desc:
                cand_keys = [
                    f"kiwi_{bare}_tooltip",
                    f"kiwi_augment_{bare}_tooltip",
                    f"kiwi_aram_{bare}_tooltip",
                    f"augment_{bare}_tooltip",
                    f"cherry_{bare}_tooltip",
                    f"kiwi_{bare}_summary",
                    f"kiwi_augment_{bare}_summary",
                    f"kiwi_aram_{bare}_summary",
                    f"augment_{bare}_summary",
                    f"cherry_{bare}_summary",
                ]
                for pref in st_prefix_by_name.get(name_zh, []):
                    cand_keys.append(f"{pref}_tooltip")
                    cand_keys.append(f"{pref}_summary")
                for cand_k in cand_keys:
                    raw_s = st_low.get(cand_k)
                    if raw_s:
                        desc = _clean_st_desc(raw_s)
                        if desc:
                            break
            if not desc:
                raw_sum = str(x.get("summaryDescription", "")).strip()
                if raw_sum:
                    desc = _clean_st_desc(raw_sum)
            if not desc:
                desc = f"海克斯大乱斗 / 竞技场{tier}级强化符文。"

            rel_ic = str(x.get("augmentSmallIconPath") or x.get("augmentLargeIconPath") or "")
            rel_ic = rel_ic.replace("/lol-game-data/assets/", "").lstrip("/")
            ic_file = f"{api_raw.lower()}.png"
            ic_path = aug_dir / ic_file
            if rel_ic and (force_icons or not ic_path.exists() or ic_path.stat().st_size < 120):
                dl_aug_tasks[ic_path] = f"{CDRAGON_ASSETS_BASE}/{rel_ic.lower()}"

            aid = api_raw
            new_augs[aid] = AugmentInfo(
                id=aid,
                name=name_zh,
                tier=tier,
                description=desc,
                icon_path=str(ic_path),
            )
            aug_out.append(
                {
                    "id": aid,
                    "name": name_zh,
                    "tier": tier,
                    "description": desc,
                    "icon_file": ic_file,
                    "is_aram": is_aram,
                }
            )

        # Also add ARAM/Mayhem exclusive items missing from Summoner's Rift Data Dragon (e.g. 魄罗佳肴 2052/220013 & Prismatic items!)
        ARAM_TRINKET_IDS = {2052, 220013, 3348}
        added_items = 0
        items_dirty = False
        if isinstance(cd_items, list) and cd_items:
            existing_names = {it.name for it in self.items_by_short.values()}
            for ci in cd_items:
                if not isinstance(ci, dict):
                    continue
                iid = int(ci.get("id", 0) or 0)
                if iid <= 0 or str(iid) in self.items_by_short:
                    continue
                nm = _clean_lol_html(str(ci.get("name", ""))).strip()
                # Allow 220013 (2026 ARAM: Mayhem snack-pouch Poro-Snax) alongside classic 2052 Poro-Snax!
                if not nm or (nm in existing_names and iid != 220013):
                    continue
                # Include Poro-Snax (2052 / 220013), Arcane Sweeper (3348), ARAM Guardian/Kiwi items, & Prismatic items (44xxxx)
                is_special_aram = (
                    (iid in ARAM_TRINKET_IDS)
                    or (440000 <= iid <= 449999)
                    or (iid in (2051, 3112, 3177, 3184, 3185, 222141, 223069, 226668))
                )
                if not is_special_aram:
                    continue
                raw_desc = str(ci.get("description", ""))
                st_m = re.search(r"<stats>(.*?)</stats>", raw_desc, flags=re.I | re.S)
                stats = (
                    [ln.strip() for ln in _clean_lol_html(st_m.group(1)).splitlines() if ln.strip()]
                    if st_m
                    else []
                )
                desc = _clean_lol_html(re.sub(r"<stats>.*?</stats>", "", raw_desc, flags=re.I | re.S))
                rel_ip = str(ci.get("iconPath", "")).replace("/lol-game-data/assets/", "").lstrip("/")
                ic_file = f"{iid}.png"
                ic_p = self.icons_dir / "items" / ic_file
                if rel_ip and (force_icons or not ic_p.exists() or ic_p.stat().st_size < 120):
                    dl_aug_tasks[ic_p] = f"{CDRAGON_ASSETS_BASE}/{rel_ip.lower()}"
                it_obj = ItemInfo(
                    id=iid,
                    internal_name=f"lol_item_{iid}",
                    short_name=str(iid),
                    name=nm,
                    english_name=f"ARAM #{iid}",
                    cost=int(ci.get("priceTotal", 0) or 0),
                    neutral_tier=0 if iid in ARAM_TRINKET_IDS else -1,
                    description=desc,
                    stats=stats,
                    icon_path=str(ic_p),
                )
                self.items_by_short[str(iid)] = it_obj
                existing_names.add(nm)
                added_items += 1
                items_dirty = True

        # Download augment & ARAM item icons concurrently
        if dl_aug_tasks:
            tot_dl = len(dl_aug_tasks)
            done_dl = 0

            def _dl_one(kv: tuple[Path, str]) -> bool:
                target, url = kv
                target.parent.mkdir(parents=True, exist_ok=True)
                with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as c:
                    for _ in range(2):
                        try:
                            r = c.get(url)
                            if r.status_code == 200 and len(r.content) > 120:
                                target.write_bytes(r.content)
                                return True
                            return False
                        except Exception:
                            continue
                return False

            with ThreadPoolExecutor(max_workers=24) as pool:
                futs = [pool.submit(_dl_one, kv) for kv in dl_aug_tasks.items()]
                for fut in as_completed(futs):
                    done_dl += 1
                    if progress_cb and (done_dl % 40 == 0 or done_dl == tot_dl):
                        progress_cb(done_dl, tot_dl, f"正在下载海克斯大乱斗图标 ({done_dl}/{tot_dl})...")

        self.augments_by_id = new_augs
        self.augments_json_path.write_text(
            json.dumps(aug_out, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.rebuild_augment_index()
        self.sync_status_buffs(force_icons=force_icons)

        if items_dirty:
            items_out = [
                {
                    "id": it.id,
                    "internal_name": it.internal_name,
                    "short_name": it.short_name,
                    "name": it.name,
                    "english_name": it.english_name,
                    "cost": it.cost,
                    "neutral_tier": it.neutral_tier,
                    "description": it.description,
                    "stats": it.stats,
                    "icon_file": Path(it.icon_path).name,
                }
                for it in self.items_by_short.values()
            ]
            self.items_json_path.write_text(
                json.dumps(items_out, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.rebuild_indices(progress_cb=progress_cb)

        return len(self.augments_by_id), added_items
