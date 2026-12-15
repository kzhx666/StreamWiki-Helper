"""Liquipedia Commons syncer for ALL Dota 2 custom Arcana, Persona, & Immortal icons.

Covers:
  - Category:Dota_2_custom_hero_icons     (~61 Arcana & Persona TopBar portraits)
  - Category:Dota_2_custom_item_icons     (~43 custom Immortal/Arcana item icons)
  - Category:Dota_2_custom_ability_icons  (~1,023 custom Arcana/Persona/Immortal skill icons)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Callable, Optional

import httpx

from src.core.models import HeroInfo, ItemInfo

LIQUIPEDIA_API = "https://liquipedia.net/commons/api.php"
VALVE_HERO_EN_URL = "https://www.dota2.com/datafeed/herodata?language=english&hero_id={hero_id}"
USER_AGENT = "Dota2StreamSkillHelper/1.0 (local desktop viewer overlay; polite cache)"

# Extra Wiki English name aliases -> Valve short_name
WIKI_HERO_ALIASES: dict[str, str] = {
    "zeus": "zuus",
    "wraith king": "skeleton_king",
    "io": "wisp",
    "nature's prophet": "furion",
    "outworld destroyer": "obsidian_destroyer",
    "outworld devourer": "obsidian_destroyer",
    "shadow fiend": "nevermore",
    "clockwerk": "rattletrap",
    "lifestealer": "life_stealer",
    "timbersaw": "shredder",
    "treant protector": "treant",
    "underlord": "abyssal_underlord",
    "windranger": "windrunner",
    "magnus": "magnataur",
    "necrophos": "necrolyte",
    "queen of pain": "queenofpain",
    "centaur warrunner": "centaur",
    "doom": "doom_bringer",
    "vengeful spirit": "vengefulspirit",
    "slyrak": "dragon_knight",
}

WIKI_ITEM_ALIASES: dict[str, str] = {
    "aghanim's scepter": "ultimate_scepter",
    "blink dagger": "blink",
    "boots of travel": "travel_boots",
    "boots of travel 2": "travel_boots_2",
    "blade mail": "blade_mail",
    "manta style": "manta",
    "shadow blade": "invis_sword",
    "silver edge": "silver_edge",
    "force staff": "force_staff",
    "black king bar": "black_king_bar",
    "heart of tarrasque": "heart",
    "skull basher": "basher",
    "abyssal blade": "abyssal_blade",
    "desolator": "desolator",
    "phase boots": "phase_boots",
    "power treads": "power_treads",
    "arcane boots": "arcane_boots",
    "diffusal blade": "diffusal_blade",
    "dagon": "dagon",
    "radiance": "radiance",
    "satanic": "satanic",
    "scythe of vyse": "sheepstick",
    "shiva's guard": "shivas_guard",
    "linken's sphere": "sphere",
    "eul's scepter of divinity": "cyclone",
    "daedalus": "greater_crit",
    "butterfly": "butterfly",
    "monkey king bar": "monkey_king_bar",
    "battle fury": "bfury",
    "eye of skadi": "skadi",
    "assault cuirass": "assault",
    "hand of midas": "hand_of_midas",
    "helm of the dominator": "helm_of_the_dominator",
    "mask of madness": "mask_of_madness",
    "vanguard": "vanguard",
    "crimson guard": "crimson_guard",
    "pipe of insight": "pipe",
    "mekansm": "mekansm",
    "guardian greaves": "guardian_greaves",
    "glimmer cape": "glimmer_cape",
    "lotus orb": "lotus_orb",
    "octarine core": "octarine_core",
    "refresher orb": "refresher",
    "bloodstone": "bloodstone",
    "orchid malevolence": "orchid",
    "bloodthorn": "bloodthorn",
    "ethereal blade": "ethereal_blade",
    "kaya and sange": "kaya_and_sange",
    "sange and yasha": "sange_and_yasha",
    "yasha and kaya": "yasha_and_kaya",
    "bottle": "bottle",
    "town portal scroll": "tpscroll",
}


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _slug(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:10]


def _fetch_category_image_urls(
    client: httpx.Client,
    category_title: str,
) -> list[tuple[str, str]]:
    """Return list of (page_title, direct_image_url) for all files in a Liquipedia category."""
    results: list[tuple[str, str]] = []
    gcmcontinue: Optional[str] = None

    while True:
        params: dict[str, str | int] = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": category_title,
            "gcmlimit": 50,
            "prop": "imageinfo",
            "iiprop": "url",
            "format": "json",
        }
        if gcmcontinue:
            params["gcmcontinue"] = gcmcontinue

        # Polite retry on transient 429/5xx
        data = None
        for attempt in range(4):
            try:
                resp = client.get(LIQUIPEDIA_API, params=params)
                if resp.status_code == 429:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception:
                time.sleep(0.8 * (attempt + 1))
        if not data:
            break

        pages = data.get("query", {}).get("pages", {})
        for p in pages.values():
            title = str(p.get("title", ""))
            ii = (p.get("imageinfo") or [{}])[0]
            url = str(ii.get("url", ""))
            if title and url:
                results.append((title, url))

        gcmcontinue = data.get("continue", {}).get("gcmcontinue")
        if not gcmcontinue:
            break
        time.sleep(0.18)  # Stay polite to Liquipedia API
    return results


def _fetch_or_load_ability_en_map(
    heroes: dict[int, HeroInfo],
    cache_path: Path,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict[str, dict[str, list[str]]]:
    """Return {str(hero_id): {norm_en_ability_name: [internal_name, ...]}} using Valve English herodata."""
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and len(cached) >= max(1, len(heroes) - 5):
                return cached
        except Exception:
            pass

    if progress_cb:
        progress_cb(22, 100, "正在构建英文技能名映射表（精准匹配至宝/不朽技能）...")

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    out: dict[str, dict[str, list[str]]] = {}

    def _fetch_one(hid: int) -> tuple[int, dict[str, list[str]]]:
        mapping: dict[str, list[str]] = {}
        try:
            with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as c:
                r = c.get(VALVE_HERO_EN_URL.format(hero_id=hid))
                if r.status_code != 200:
                    return hid, mapping
                arr = r.json().get("result", {}).get("data", {}).get("heroes", [])
                if not arr:
                    return hid, mapping
                raw_h = arr[0]
                raw_abs = list(raw_h.get("abilities", []) or [])
                for fa in raw_h.get("facet_abilities", []) or []:
                    raw_abs.extend(fa.get("abilities", []) or [])
                for ab in raw_abs:
                    internal = str(ab.get("name", "")).strip()
                    en_loc = re.sub(r"<[^>]+>", "", str(ab.get("name_loc", ""))).strip()
                    if not internal or not en_loc:
                        continue
                    nt = _norm_token(en_loc)
                    if nt:
                        lst = mapping.setdefault(nt, [])
                        if internal not in lst:
                            lst.append(internal)
                    # Also strip parenthetical suffix like "Adaptive Strike (Agility)" -> "adaptivestrike"
                    base_en = re.sub(r"\s*\([^)]*\)\s*", " ", en_loc).strip()
                    nt_base = _norm_token(base_en)
                    if nt_base and nt_base != nt:
                        lst2 = mapping.setdefault(nt_base, [])
                        if internal not in lst2:
                            lst2.append(internal)
        except Exception:
            pass
        return hid, mapping

    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_fetch_one, hid) for hid in heroes.keys()]
        for fut in as_completed(futs):
            hid, mp = fut.result()
            if mp:
                out[str(hid)] = mp

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return out


def _match_abilities_for_hero(
    hero: HeroInfo,
    wiki_ability_en: str,
    en_map_for_hero: Optional[dict[str, list[str]]] = None,
) -> list[str]:
    """Match an English ability title like 'Earth Spike' or 'Shadowraze' to hero's internal ability name(s)."""
    target = _norm_token(wiki_ability_en)
    if not target:
        return []

    valid_internals = {ab.internal_name for ab in hero.abilities}

    # 1. Exact match via Valve official English ability display name map
    if en_map_for_hero:
        exact = [x for x in en_map_for_hero.get(target, []) if x in valid_internals]
        if exact:
            return exact
        # Substring/prefix match in English map (e.g. "Shadowraze" -> Shadowraze Near/Med/Far)
        best_en_hits: list[str] = []
        best_en_sc = 0.0
        for en_tok, internals in en_map_for_hero.items():
            if target in en_tok or en_tok in target:
                sc = min(len(target), len(en_tok)) / max(1, max(len(target), len(en_tok)))
                valid = [x for x in internals if x in valid_internals]
                if not valid:
                    continue
                if sc > best_en_sc and sc >= 0.55:
                    best_en_sc = sc
                    best_en_hits = valid
        if best_en_hits:
            return best_en_hits

    # 2. Fallback: match against Valve internal ability names
    short_prefix = hero.short_name.lower() + "_"
    best_ab: Optional[str] = None
    best_score = 0.0
    for ab in hero.abilities:
        internal = ab.internal_name.lower()
        stripped = internal[len(short_prefix) :] if internal.startswith(short_prefix) else internal
        norm_full = _norm_token(internal)
        norm_strip = _norm_token(stripped)

        if target == norm_strip or target == norm_full:
            return [ab.internal_name]
        if target in norm_strip or norm_strip in target:
            sc = min(len(target), len(norm_strip)) / max(1, max(len(target), len(norm_strip)))
            if sc > best_score and sc >= 0.55:
                best_score = sc
                best_ab = ab.internal_name
    return [best_ab] if best_ab else []


def sync_all_custom_icons(
    heroes: dict[int, HeroInfo],
    items_by_short: dict[str, ItemInfo],
    icons_dir: Path,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    force: bool = False,
) -> tuple[int, int, int]:
    """Download all Arcana/Persona/Immortal Hero, Item, and Ability icons from Liquipedia Commons.

    Returns (heroes_alt_count, items_alt_count, abilities_alt_count) of mapped local icon files.
    """
    heroes_alt_dir = icons_dir / "heroes_alt"
    items_alt_dir = icons_dir / "items_alt"
    abilities_alt_dir = icons_dir / "abilities_alt"
    heroes_alt_dir.mkdir(parents=True, exist_ok=True)
    items_alt_dir.mkdir(parents=True, exist_ok=True)
    abilities_alt_dir.mkdir(parents=True, exist_ok=True)

    # Lookup tables
    hero_by_short = {h.short_name.lower(): h for h in heroes.values()}
    hero_by_en: dict[str, HeroInfo] = {h.english_name.lower(): h for h in heroes.values()}
    for wk, sh in WIKI_HERO_ALIASES.items():
        if sh in hero_by_short:
            hero_by_en[wk] = hero_by_short[sh]

    item_by_en: dict[str, ItemInfo] = {it.english_name.lower(): it for it in items_by_short.values() if it.english_name}
    for wk, sh in WIKI_ITEM_ALIASES.items():
        if sh in items_by_short:
            item_by_en[wk] = items_by_short[sh]

    # Sort hero English names longest-first for prefix matching on ability titles
    hero_en_sorted = sorted(hero_by_en.items(), key=lambda kv: -len(kv[0]))

    dl_queue: dict[Path, str] = {}
    hero_mapped = 0
    item_mapped = 0
    ab_mapped = 0

    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
        # 1. Custom Hero Portraits (Arcanas & Personas)
        if progress_cb:
            progress_cb(0, 100, "正在查询至宝/身心替换英雄头像列表...")
        hero_files = _fetch_category_image_urls(client, "Category:Dota_2_custom_hero_icons")
        for title, url in hero_files:
            if " old " in title.lower():
                continue
            m = re.match(r"^File:(.+?)\s*\((.+?)\)\s*icon dota2 (?:game|wiki)asset\.png$", title, re.I)
            if not m:
                continue
            h_en = m.group(1).strip().lower()
            h = hero_by_en.get(h_en)
            if h is None:
                continue
            target = heroes_alt_dir / f"{h.id}__{_slug(title)}.png"
            hero_mapped += 1
            if force or not target.exists():
                dl_queue[target] = url

        # 2. Custom Item Icons (Immortal & Arcana item overrides)
        if progress_cb:
            progress_cb(15, 100, "正在查询至宝/不朽替换装备图标列表...")
        item_files = _fetch_category_image_urls(client, "Category:Dota_2_custom_item_icons")
        for title, url in item_files:
            if " old " in title.lower():
                continue
            m = re.match(r"^File:(.+?)\s*\((.+?)\)\s*itemicon dota2 (?:game|wiki)asset\.png$", title, re.I)
            if not m:
                continue
            it_en = m.group(1).strip().lower()
            it = item_by_en.get(it_en)
            if it is None:
                # Normalized match fallback
                nt = _norm_token(it_en)
                for k_en, cand in item_by_en.items():
                    if _norm_token(k_en) == nt:
                        it = cand
                        break
            if it is None:
                continue
            target = items_alt_dir / f"{it.short_name}__{_slug(title)}.png"
            item_mapped += 1
            if force or not target.exists():
                dl_queue[target] = url

        # 3. Custom Ability Icons (Arcana, Persona, & Immortal skill icons)
        ability_en_map = _fetch_or_load_ability_en_map(
            heroes,
            cache_path=icons_dir.parent / "ability_en_map.json",
            progress_cb=progress_cb,
        )
        if progress_cb:
            progress_cb(30, 100, "正在查询至宝/不朽替换技能图标列表 (约1000张)...")
        ab_files = _fetch_category_image_urls(client, "Category:Dota_2_custom_ability_icons")
        for title, url in ab_files:
            if " old " in title.lower():
                continue
            m = re.match(r"^File:(.+?)\s*\((.+?)\)\s*abilityicon dota2 (?:game|wiki)asset\.png$", title, re.I)
            if not m:
                continue
            prefix_str = m.group(1).strip()
            prefix_low = prefix_str.lower()

            matched_hero: Optional[HeroInfo] = None
            ab_en_part = ""
            for h_en, h_obj in hero_en_sorted:
                if prefix_low.startswith(h_en + " "):
                    matched_hero = h_obj
                    ab_en_part = prefix_str[len(h_en) :].strip()
                    break
            if matched_hero is None or not ab_en_part:
                continue

            internal_abs = _match_abilities_for_hero(
                matched_hero,
                ab_en_part,
                ability_en_map.get(str(matched_hero.id)),
            )
            if not internal_abs:
                continue

            # Save once per matched internal ability (e.g. Shadowraze maps cleanly to raze 1/2/3)
            for internal_ab in internal_abs:
                target = abilities_alt_dir / f"{matched_hero.id}__{internal_ab}__{_slug(title)}.png"
                ab_mapped += 1
                if force or not target.exists():
                    dl_queue[target] = url

    # Download missing icons politely with bounded concurrency & 429 retry
    if dl_queue:
        total = len(dl_queue)
        done = 0

        def _download_one(kv: tuple[Path, str]) -> bool:
            target, url = kv
            target.parent.mkdir(parents=True, exist_ok=True)
            with httpx.Client(headers=headers, timeout=18.0, follow_redirects=True) as c:
                for attempt in range(4):
                    try:
                        r = c.get(url)
                        if r.status_code == 429:
                            time.sleep(1.2 * (attempt + 1))
                            continue
                        if r.status_code == 200 and len(r.content) > 150:
                            target.write_bytes(r.content)
                            return True
                        return False
                    except Exception:
                        time.sleep(0.6 * (attempt + 1))
            return False

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_download_one, kv) for kv in dl_queue.items()]
            for fut in as_completed(futs):
                done += 1
                if progress_cb and (done % 25 == 0 or done == total):
                    progress_cb(done, total, f"正在下载至宝/身心/不朽替换图标 ({done}/{total})...")

    return hero_mapped, item_mapped, ab_mapped
