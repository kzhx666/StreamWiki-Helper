"""Independent official Tencent JCC (金铲铲之战) multi-season & returning-event data sync.

Completely separated from 云顶之弈 (TFT PC) (`data/tft/` vs `data/jcc/`):
- Live season & active returning/event mode discovery from:
  1. `https://jcc.qq.com/data-js/basicConfig.js` (exact currently active main season + live returning/event tabs!)
  2. `https://game.gtimg.cn/images/lol/act/jkzlk/js/config/versiondataconfig.js` (all 40+ official JCC seasons & returning modes!)
- Stores each synced season independently in `data/jcc/seasons/<mode>_<season>/` so switching between
  the current main season (e.g. 棱彩音乐盛典) and any returning/event season (e.g. 大橘大利 / 天选福星 / 画之灵 / 强音对决 / 时空裂痕)
  is instant once cached, and automatically syncs on demand when a new returning event drops!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional

import httpx

from src.config import get_game_data_dir
from src.games.tft.data_sync import (
    HEX_TIER_LABELS,
    TftDataStore,
    _safe_float,
    _safe_int,
    clean_tft_text,
)

JCC_VERSION_CFG_URL = "https://game.gtimg.cn/images/lol/act/jkzlk/js/config/versiondataconfig.js"
JCC_BASIC_CFG_URL = "https://jcc.qq.com/data-js/basicConfig.js"
JCC_DATA_BASE = "https://game.gtimg.cn/images/lol/act/jkzlk/js"


@dataclass
class JccSeasonEntry:
    """One official JCC season or returning/event mode."""

    key: str  # e.g. "19_S20", "16_S400001", "4_S18"
    mode: str
    season: str
    version: str
    name: str
    start_time: str
    is_live_tab: bool  # True if currently featured in basicConfig.js season_tabs
    is_main_season: bool  # True if basicConfig.js default live mode+season
    is_newest: bool
    herourl: str
    raceurl: str
    joburl: str
    equipurl: str
    hexurl: str

    def display_label(self) -> str:
        if self.is_main_season:
            tag = "★当前主赛季"
        elif self.is_live_tab:
            tag = "🔥当前活动/返场"
        elif self.mode == "1":
            tag = "📌经典常驻"
        else:
            tag = "🔁历史/返场"
        ver_str = f" v{self.version}" if self.version else ""
        return f"[{tag}] {self.name} ({self.season}{ver_str})"


def _parse_basic_config(js_text: str) -> tuple[str, list[dict[str, str]]]:
    """Extract live default key (mode_season) and active uncommented season_tabs from basicConfig.js."""
    m_mode = re.search(r"var\s+mode\s*=\s*['\"]([^'\"]+)['\"]", js_text)
    m_season = re.search(r"var\s+season\s*=\s*['\"]([^'\"]+)['\"]", js_text)
    main_key = f"{m_mode.group(1)}_{m_season.group(1)}" if (m_mode and m_season) else ""

    live_tabs: list[dict[str, str]] = []
    idx = js_text.find("season_tabs:")
    if idx != -1:
        start_b = js_text.find("[", idx)
        end_idx = len(js_text)
        if start_b != -1:
            depth = 0
            for pos in range(start_b, min(len(js_text), start_b + 30000)):
                ch = js_text[pos]
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        end_idx = pos + 1
                        break
        block = js_text[idx:end_idx]
        for line in block.splitlines():
            s = line.strip()
            if not s or s.startswith("//") or s.startswith("/*") or s.startswith("*"):
                continue
            mm = re.search(r'mode\s*:\s*["\']([^"\']+)["\']', s)
            ms = re.search(r'season\s*:\s*["\']([^"\']+)["\']', s)
            mn = re.search(r'set_name\s*:\s*["\']([^"\']+)["\']', s) or re.search(r'name\s*:\s*["\']([^"\']+)["\']', s)
            if mm and ms:
                live_tabs.append(
                    {
                        "key": f"{mm.group(1)}_{ms.group(1)}",
                        "mode": mm.group(1),
                        "season": ms.group(1),
                        "name": (mn.group(1).replace("\\n", " ").strip() if mn else ""),
                    }
                )
    return main_key, live_tabs


def fetch_jcc_season_catalog(timeout: float = 10.0) -> list[JccSeasonEntry]:
    """Fetch live + returning/event JCC season catalog directly from Tencent official servers."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    main_key = ""
    live_tabs: dict[str, str] = {}
    with httpx.Client(headers=headers, timeout=timeout, follow_redirects=True) as client:
        try:
            r_bc = client.get(JCC_BASIC_CFG_URL)
            if r_bc.status_code == 200:
                main_key, tabs = _parse_basic_config(r_bc.text)
                for t in tabs:
                    live_tabs[t["key"]] = t["name"]
        except Exception:
            pass

        r_vc = client.get(JCC_VERSION_CFG_URL)
        r_vc.raise_for_status()
        vcfg = r_vc.json()

    # Keep the newest version entry per unique (mode, season)
    by_key: dict[str, dict[str, Any]] = {}
    for row in vcfg:
        mode = str(row.get("mode", "")).strip()
        season = str(row.get("season", "")).strip()
        if not mode or not season or not row.get("herourl"):
            continue
        key = f"{mode}_{season}"
        prev = by_key.get(key)
        t_cur = str(row.get("version_start_time") or "")
        t_prev = str(prev.get("version_start_time") or "") if prev else ""
        if prev is None or int(row.get("is_newest_version") or 0) == 1 or t_cur >= t_prev:
            by_key[key] = row

    entries: list[JccSeasonEntry] = []
    for key, row in by_key.items():
        mode = str(row.get("mode", "")).strip()
        season = str(row.get("season", "")).strip()
        live_name = live_tabs.get(key, "")
        raw_name = str(row.get("name") or "").strip()
        name = live_name or raw_name or key
        entries.append(
            JccSeasonEntry(
                key=key,
                mode=mode,
                season=season,
                version=str(row.get("version") or "").strip(),
                name=name,
                start_time=str(row.get("version_start_time") or "").strip(),
                is_live_tab=(key in live_tabs),
                is_main_season=(key == main_key),
                is_newest=(int(row.get("is_newest_version") or 0) == 1),
                herourl=str(row.get("herourl") or ""),
                raceurl=str(row.get("raceurl") or ""),
                joburl=str(row.get("joburl") or ""),
                equipurl=str(row.get("equipurl") or ""),
                hexurl=str(row.get("hexurl") or ""),
            )
        )

    # Sort: Main Season first -> Active Event/Returning Tabs -> Newest official -> Recent start_time descending
    entries.sort(
        key=lambda e: (
            1 if e.is_main_season else 0,
            1 if e.is_live_tab else 0,
            1 if e.is_newest else 0,
            e.start_time,
        ),
        reverse=True,
    )
    if entries and not any(e.is_main_season for e in entries):
        entries[0].is_main_season = True
    return entries


def _split_ids(raw: Any) -> list[str]:
    if raw is None:
        return []
    s = str(raw).strip()
    if not s:
        return []
    return [tok.strip() for tok in re.split(r"[,|;\s]+", s) if tok.strip() and tok.strip() != "0"]


def _parse_jcc_desc2_levels(desc2: str, num_list: str) -> list[tuple[str, str]]:
    """Parse JCC `desc2` like `(2)12%法术加成|(4)18%法术加成|(6)30%法术加成` into [(tier, text)]."""
    levels: list[tuple[str, str]] = []
    if not desc2:
        return levels
    parts = [p.strip() for p in str(desc2).split("|") if p.strip()]
    nums = [n.strip() for n in str(num_list or "").split("|") if n.strip()]
    for idx, part in enumerate(parts):
        cleaned = clean_tft_text(part)
        m = re.match(r"^\(?(\d+)\)?\s*(.*)$", cleaned)
        if m:
            levels.append((m.group(1), m.group(2).strip() or cleaned))
        else:
            tier = nums[idx] if idx < len(nums) else str(idx + 1)
            levels.append((tier, cleaned))
    return levels


class JccDataStore(TftDataStore):
    """Independent 金铲铲之战 (JCC) database with multi-season & returning-event support."""

    _jcc_shared_instance: Optional["JccDataStore"] = None

    @classmethod
    def get_shared(cls) -> "JccDataStore":  # type: ignore[override]
        if cls._jcc_shared_instance is None:
            cls._jcc_shared_instance = cls()
        return cls._jcc_shared_instance

    def __init__(self) -> None:
        # Do NOT reuse data/tft/ — store strictly under data/jcc/!
        self.base_root = get_game_data_dir("jcc")
        self.seasons_root = self.base_root / "seasons"
        self.seasons_root.mkdir(parents=True, exist_ok=True)
        self.catalog_path = self.base_root / "catalog.json"

        self.catalog: list[JccSeasonEntry] = []
        self.active_season_key: str = ""
        self.season_display_name: str = ""

        # Initialize containers (same structure as TftDataStore)
        super().__init__()
        self._load_catalog_local()
        self._select_initial_season_paths()

    def _set_season_paths(self, season_key: str) -> None:
        safe_key = re.sub(r"[^A-Za-z0-9_\-]", "_", season_key or "default")
        self.active_season_key = season_key
        self.root = self.seasons_root / safe_key
        self.root.mkdir(parents=True, exist_ok=True)
        self.icons_dir = self.root / "icons"
        for sub in ("champions", "skills", "traits", "items", "hex"):
            (self.icons_dir / sub).mkdir(parents=True, exist_ok=True)

        self.db_json_path = self.root / "tft_db_zh.json"
        self.sync_meta_path = self.root / "sync_meta.json"
        self.hero_index_path = self.root / "hero_index.npz"
        self.item_index_path = self.root / "item_index.npz"
        self.trait_index_path = self.root / "trait_index.npz"
        self.hex_index_path = self.root / "hex_index.npz"

    def _load_catalog_local(self) -> None:
        if not self.catalog_path.exists():
            return
        try:
            raw = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self.catalog = [JccSeasonEntry(**item) for item in raw if isinstance(item, dict) and item.get("key")]
        except Exception:
            self.catalog = []

    def _save_catalog_local(self) -> None:
        try:
            self.catalog_path.write_text(
                json.dumps([asdict(e) for e in self.catalog], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _select_initial_season_paths(self) -> None:
        # Prefer cached main season from catalog, else first synced subfolder, else "19_S20"
        if self.catalog:
            # First check if main season is already synced locally
            for e in self.catalog:
                if e.is_main_season and (self.seasons_root / e.key / "tft_db_zh.json").exists():
                    self.season_display_name = e.name
                    self._set_season_paths(e.key)
                    return
            # Else pick any locally synced season
            for e in self.catalog:
                if (self.seasons_root / e.key / "tft_db_zh.json").exists():
                    self.season_display_name = e.name
                    self._set_season_paths(e.key)
                    return
            self.season_display_name = self.catalog[0].name
            self._set_season_paths(self.catalog[0].key)
            return

        # Scan existing season folders
        for sub in sorted(self.seasons_root.iterdir()):
            if sub.is_dir() and (sub / "tft_db_zh.json").exists():
                self._set_season_paths(sub.name)
                return
        self._set_season_paths("19_S20")

    def refresh_catalog(self) -> list[JccSeasonEntry]:
        """Refresh the live JCC main + returning/event season catalog from Tencent."""
        try:
            entries = fetch_jcc_season_catalog(timeout=10.0)
            if entries:
                self.catalog = entries
                self._save_catalog_local()
        except Exception:
            pass
        return self.catalog

    def list_seasons(self, limit: int = 24) -> list[JccSeasonEntry]:
        if not self.catalog:
            self._load_catalog_local()
        return self.catalog[:limit]

    def get_season_entry(self, key: str) -> Optional[JccSeasonEntry]:
        for e in self.catalog:
            if e.key == key:
                return e
        return None

    def is_season_cached(self, key: str) -> bool:
        return (self.seasons_root / key / "tft_db_zh.json").exists()

    def select_season(self, season_key: str) -> bool:
        """Switch active JCC season/returning mode. Returns True if local data loaded immediately."""
        if not season_key:
            if self.catalog:
                season_key = self.catalog[0].key
            else:
                return self.load()
        entry = self.get_season_entry(season_key)
        self.season_display_name = entry.name if entry else season_key
        self._set_season_paths(season_key)
        self.heroes.clear()
        self.traits_by_id.clear()
        self.traits_by_name.clear()
        self.items_by_short.clear()
        self.augments_by_id.clear()
        return self.load()

    def check_for_updates(self, max_age_days: float = 3.0) -> tuple[bool, str, bool]:
        """Real-time check for JCC main season patch, NEW returning/event seasons, or active season updates."""
        prev_live_keys = {e.key for e in self.catalog if e.is_live_tab}
        prev_main = next((e.key for e in self.catalog if e.is_main_season), "")

        try:
            fresh = fetch_jcc_season_catalog(timeout=8.0)
        except Exception:
            return False, "", False
        if not fresh:
            return False, "", False

        self.catalog = fresh
        self._save_catalog_local()

        new_live_keys = {e.key for e in fresh if e.is_live_tab}
        new_main = next((e.key for e in fresh if e.is_main_season), fresh[0].key)

        # Check active season version update
        active_entry = self.get_season_entry(self.active_season_key) or fresh[0]
        meta = self.get_sync_meta()
        saved_ver = str(meta.get("version", ""))
        last_ts = float(meta.get("last_synced_ts", 0) or 0)

        if prev_main and new_main != prev_main and self.active_season_key == prev_main:
            self._set_season_paths(new_main)
            self.season_display_name = fresh[0].name
            return True, f"检测到金铲铲新主赛季（{fresh[0].name} {fresh[0].season}）", True

        if active_entry.version and saved_ver and active_entry.version != saved_ver:
            return True, f"检测到金铲铲「{active_entry.name}」版本更新（{saved_ver} → {active_entry.version}）", False

        added_events = new_live_keys - prev_live_keys
        if prev_live_keys and added_events:
            ev_names = [e.name for e in fresh if e.key in added_events]
            return True, f"检测到金铲铲新返场/活动赛季（{'、'.join(ev_names)}），正在刷新数据", False

        if last_ts > 0 and (time.time() - last_ts) >= max_age_days * 86400.0:
            return True, f"例行更新金铲铲「{active_entry.name}」棋子/羁绊/装备数据", False

        return False, "", False

    def sync_from_official(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force_icons: bool = False,
        season_key: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Sync the active (or specified) JCC main or returning/event season from Tencent's official jkzlk CDN."""
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        try:
            if progress_cb:
                progress_cb(3, 100, "正在拉取金铲铲官方最新赛季与返场活动目录...")
            self.refresh_catalog()
        except Exception:
            pass

        if not self.catalog:
            return False, "拉取金铲铲官方赛季目录失败，请检查网络连接。"

        target_key = season_key or self.active_season_key
        entry = self.get_season_entry(target_key) if target_key else None
        if entry is None:
            entry = self.catalog[0]

        self.season_display_name = entry.name
        self._set_season_paths(entry.key)

        try:
            if progress_cb:
                progress_cb(8, 100, f"正在拉取金铲铲「{entry.name}」({entry.season}) 官方数据...")
            with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
                r_ch = client.get(JCC_DATA_BASE + entry.herourl)
                r_ch.raise_for_status()
                j_ch = r_ch.json()

                r_ra = client.get(JCC_DATA_BASE + entry.raceurl)
                r_ra.raise_for_status()
                j_ra = r_ra.json()

                r_jo = client.get(JCC_DATA_BASE + entry.joburl)
                r_jo.raise_for_status()
                j_jo = r_jo.json()

                r_eq = client.get(JCC_DATA_BASE + entry.equipurl)
                r_eq.raise_for_status()
                j_eq = r_eq.json()

                raw_hex: list[dict[str, Any]] = []
                if entry.hexurl:
                    try:
                        r_hx = client.get(JCC_DATA_BASE + entry.hexurl)
                        if r_hx.status_code == 200:
                            hd = r_hx.json().get("data") or {}
                            raw_hex = list(hd.values()) if isinstance(hd, dict) else list(hd)
                    except Exception:
                        raw_hex = []
        except Exception as exc:
            return False, f"拉取金铲铲「{entry.name}」官方数据失败: {exc}"

        def _vals(obj: Any) -> list[dict[str, Any]]:
            d = obj.get("data") if isinstance(obj, dict) else obj
            if isinstance(d, dict):
                return [v for v in d.values() if isinstance(v, dict)]
            if isinstance(d, list):
                return [v for v in d if isinstance(v, dict)]
            return []

        raw_chess = _vals(j_ch)
        raw_races = _vals(j_ra)
        raw_jobs = _vals(j_jo)
        raw_equips = _vals(j_eq)

        version = str(entry.version or j_ch.get("version") or "")
        season_tag = f"{entry.name}·{entry.season}"
        dl_tasks: dict[Path, str] = {}

        # 1. Parse Traits (races + jobs)
        race_by_id: dict[str, dict[str, Any]] = {}
        job_by_id: dict[str, dict[str, Any]] = {}
        traits_out: list[dict[str, Any]] = []
        seen_tids: set[str] = set()

        for kind_lbl, prefix_id, arr, id_map in (
            ("特质", "r_", raw_races, race_by_id),
            ("职业", "j_", raw_jobs, job_by_id),
        ):
            for row in arr:
                name = clean_tft_text(str(row.get("name") or ""))
                if not name:
                    continue
                raw_id = str(row.get("id") or row.get("raceId") or row.get("jobId") or name).strip()
                tid = f"{prefix_id}{raw_id}"
                if tid in seen_tids:
                    continue
                seen_tids.add(tid)
                intro = clean_tft_text(str(row.get("prefix") or row.get("introduce") or ""))
                levels = _parse_jcc_desc2_levels(
                    str(row.get("desc2") or row.get("desc") or ""),
                    str(row.get("numList") or ""),
                )
                t_obj = {
                    "id": tid,
                    "internal_name": str(row.get("ename") or raw_id),
                    "name": name,
                    "kind": kind_lbl,
                    "description": intro,
                    "levels": levels,
                    "champions": [],
                }
                traits_out.append(t_obj)
                id_map[raw_id] = t_obj
                img_url = str(row.get("picture") or row.get("imagePath") or "")
                if img_url.startswith("//"):
                    img_url = "https:" + img_url
                if img_url.startswith("http"):
                    tp = self.icons_dir / "traits" / f"{tid}.png"
                    if force_icons or not tp.exists():
                        dl_tasks[tp] = img_url

        # 2. Parse Champions (group star levels 1★/2★/3★/4★ by canonical name!)
        has_show_tag = any(str(v.get("showHeroTag", "")) == "1" for v in raw_chess)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in raw_chess:
            name = clean_tft_text(str(row.get("name") or ""))
            if not name:
                continue
            price = _safe_int(row.get("price", 0), 0)
            if has_show_tag:
                if str(row.get("showHeroTag", "0")) != "1":
                    continue
            elif price <= 0:
                continue
            if price <= 0 and not (_split_ids(row.get("species")) or _split_ids(row.get("class"))):
                continue
            grouped.setdefault(name, []).append(row)

        heroes_out: list[dict[str, Any]] = []
        seen_hids: set[int] = set()
        for idx, (name, rows) in enumerate(grouped.items()):
            rows.sort(key=lambda r: _safe_int(r.get("id", 0), 0))
            base = rows[0]
            hid = _safe_int(base.get("id") or (200000 + idx), 200000 + idx)
            if hid in seen_hids:
                hid = 950000 + idx
            seen_hids.add(hid)

            short = str(base.get("heroPaint") or f"jcc_{hid}").strip()
            cost = max(1, _safe_int(base.get("price", 1), 1))

            t_names: list[str] = []
            matched_trait_objs: list[dict[str, Any]] = []
            for tok in _split_ids(base.get("species") or base.get("race")):
                tobj = race_by_id.get(tok)
                if tobj and tobj["name"] not in t_names:
                    t_names.append(tobj["name"])
                    matched_trait_objs.append(tobj)
            for tok in _split_ids(base.get("class") or base.get("job")):
                tobj = job_by_id.get(tok)
                if tobj and tobj["name"] not in t_names:
                    t_names.append(tobj["name"])
                    matched_trait_objs.append(tobj)

            skill_name = clean_tft_text(str(base.get("skillName") or "技能"))
            skill_desc = clean_tft_text(str(base.get("skillDesc") or ""))
            val_desc = clean_tft_text(str(base.get("skillValueDesc") or ""))
            if val_desc and val_desc not in skill_desc:
                skill_desc = f"{skill_desc}\n{val_desc}".strip()

            hp_stars = [str(_safe_int(r.get("initHP", 0))) for r in rows[:3] if _safe_int(r.get("initHP", 0)) > 0]
            ad_stars = [
                str(_safe_int(r.get("initAttackDamage", 0)))
                for r in rows[:3]
                if _safe_int(r.get("initAttackDamage", 0)) > 0
            ]
            life = _safe_int(base.get("initHP", 0))
            life_data = " / ".join(hp_stars) if hp_stars else (str(life) if life else "")
            attack = _safe_int(base.get("initAttackDamage", 0))
            attack_data = " / ".join(ad_stars) if ad_stars else (str(attack) if attack else "")
            magic = _safe_int(base.get("maxMP", 0))
            start_magic = _safe_int(base.get("initMP", 0))
            armor = _safe_float(base.get("armor", 0))
            spell_block = _safe_int(base.get("magicResist", 0))
            atk_spd = _safe_float(base.get("attackSpeed", 0.7), 0.7)
            atk_rng = _safe_int(base.get("attackRange", 1), 1)

            specials: list[dict[str, str]] = []
            if life_data:
                specials.append({"label": "1/2/3★生命", "values": life_data})
            if attack_data:
                specials.append({"label": "1/2/3★攻击", "values": attack_data})
            if magic > 0:
                specials.append({"label": "法力值", "values": f"{start_magic} / {magic}"})
            specials.append({"label": "双抗", "values": f"护甲 {int(armor)} / 魔抗 {spell_block}"})
            specials.append({"label": "攻速 / 射程", "values": f"{atk_spd:.2f} / {atk_rng}格"})

            heroes_out.append(
                {
                    "id": hid,
                    "internal_name": short,
                    "short_name": short,
                    "name": name,
                    "english_name": short,
                    "cost": cost,
                    "trait_names": t_names,
                    "role": "",
                    "life": life,
                    "life_data": life_data,
                    "magic": magic,
                    "start_magic": start_magic,
                    "attack": attack,
                    "attack_data": attack_data,
                    "armor": armor,
                    "spell_block": spell_block,
                    "attack_speed": atk_spd,
                    "attack_range": atk_rng,
                    "ability": {
                        "name": skill_name,
                        "skill_type": "主动",
                        "description": skill_desc,
                        "mana": f"{start_magic}/{magic}" if magic > 0 else "",
                        "special_values": specials,
                    },
                }
            )

            champ_summary = {"name": name, "cost": str(cost), "skill": skill_name, "role": ""}
            for tobj in matched_trait_objs:
                if not any(c["name"] == name for c in tobj["champions"]):
                    tobj["champions"].append(champ_summary)

            p_url = str(base.get("picture") or base.get("picture_little") or "")
            if p_url.startswith("//"):
                p_url = "https:" + p_url
            if p_url.startswith("http"):
                cp = self.icons_dir / "champions" / f"{short}.png"
                if force_icons or not cp.exists():
                    dl_tasks[cp] = p_url

            sk_url = str(base.get("skillIcon") or "")
            if sk_url.startswith("//"):
                sk_url = "https:" + sk_url
            if sk_url.startswith("http"):
                sp = self.icons_dir / "skills" / f"{short}.png"
                if force_icons or not sp.exists():
                    dl_tasks[sp] = sk_url

        # Fallback for unique upgraded traits (e.g. 明日新星 -> 萨勒芬妮)
        for tobj in traits_out:
            if not tobj["champions"]:
                intro = tobj.get("description", "")
                for h_d in heroes_out:
                    if f"【{h_d['name']}】" in intro:
                        tobj["champions"].append(
                            {"name": h_d["name"], "cost": str(h_d["cost"]), "skill": h_d["ability"]["name"], "role": ""}
                        )
            tobj["champions"].sort(key=lambda c: (_safe_int(c.get("cost", 1), 1), c.get("name", "")))

        # 3. Parse Equipment + synthesis recipes
        eq_name_by_id: dict[str, str] = {}
        for row in raw_equips:
            eid = str(row.get("id") or "").strip()
            ename = clean_tft_text(str(row.get("name") or ""))
            if eid and ename:
                eq_name_by_id[eid] = ename

        builds_into: dict[str, list[str]] = {}
        parsed_equips: list[dict[str, Any]] = []
        seen_eids: set[str] = set()
        for idx, row in enumerate(raw_equips):
            ename = clean_tft_text(str(row.get("name") or ""))
            if not ename:
                continue
            eid_str = str(row.get("id") or (60000 + idx)).strip()
            if eid_str in seen_eids:
                continue
            seen_eids.add(eid_str)

            raw_type = clean_tft_text(str(row.get("type") or ""))
            type_lbl = raw_type or "装备"
            # Normalize numeric sort type
            if "基础" in type_lbl or "散件" in type_lbl:
                etype_code = "1"
            elif "成型" in type_lbl or "标准" in type_lbl:
                etype_code = "2"
            elif "光明" in type_lbl:
                etype_code = "3"
            elif "纹章" in type_lbl or "转职" in type_lbl:
                etype_code = "5"
            elif "神器" in type_lbl or "奥恩" in type_lbl:
                etype_code = "6"
            else:
                etype_code = "4"

            f_names: list[str] = []
            for sk in ("synthesis1", "synthesis2"):
                sid = str(row.get(sk) or "").strip()
                if sid and sid != "0" and sid in eq_name_by_id:
                    f_names.append(eq_name_by_id[sid])
            if etype_code == "2" and len(f_names) >= 2:
                for fn in set(f_names):
                    builds_into.setdefault(fn, []).append(ename)

            basic_desc = clean_tft_text(str(row.get("basicDesc") or ""))
            main_desc = clean_tft_text(str(row.get("desc") or ""))
            effect = f"{basic_desc}\n{main_desc}".strip() if (basic_desc and main_desc) else (basic_desc or main_desc)

            stats = [f"分类：{type_lbl}"]
            if f_names:
                stats.append(f"合成公式：{' + '.join(f_names)}")
            parsed_equips.append(
                {
                    "id": _safe_int(eid_str, 60000 + idx),
                    "internal_name": eid_str,
                    "short_name": eid_str,
                    "name": ename,
                    "english_name": "",
                    "cost": 0,
                    "equip_type": etype_code,
                    "formula_names": f_names,
                    "stats": stats,
                    "description": effect,
                    "lore": "",
                    "notes": [],
                }
            )
            e_url = str(row.get("picture") or row.get("picture_little") or "")
            if e_url.startswith("//"):
                e_url = "https:" + e_url
            if e_url.startswith("http"):
                ep = self.icons_dir / "items" / f"{eid_str}.png"
                if force_icons or not ep.exists():
                    dl_tasks[ep] = e_url

        for it_d in parsed_equips:
            if it_d["equip_type"] == "1":
                targets = builds_into.get(it_d["name"], [])
                if targets:
                    it_d["notes"] = [f"可合成：{'、'.join(targets[:10])}"]

        # 4. Parse Hex Augments
        augments_out: list[dict[str, Any]] = []
        seen_aids: set[str] = set()
        for idx, row in enumerate(raw_hex):
            aname = clean_tft_text(str(row.get("name") or ""))
            if not aname:
                continue
            aid = str(row.get("id") or (85000 + idx)).strip()
            if aid in seen_aids:
                continue
            seen_aids.add(aid)
            tier = HEX_TIER_LABELS.get(str(row.get("level") or row.get("type") or "2"), "黄金")
            desc = clean_tft_text(str(row.get("desc") or row.get("description") or ""))
            augments_out.append({"id": aid, "name": aname, "tier": tier, "description": desc})
            h_url = str(row.get("icon") or row.get("picture_little") or "")
            if h_url.startswith("//"):
                h_url = "https:" + h_url
            if h_url.startswith("http"):
                hp = self.icons_dir / "hex" / f"{aid}.png"
                if force_icons or not hp.exists():
                    dl_tasks[hp] = h_url

        # 5. Concurrent icon download
        if dl_tasks:
            total_dl = len(dl_tasks)
            done_dl = 0

            def _dl_one(pair: tuple[Path, str]) -> bool:
                target, url = pair
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with httpx.Client(headers=headers, timeout=12.0, follow_redirects=True) as c:
                        resp = c.get(url)
                        if resp.status_code == 200 and len(resp.content) > 120:
                            target.write_bytes(resp.content)
                            return True
                except Exception:
                    return False
                return False

            with ThreadPoolExecutor(max_workers=24) as pool:
                futs = [pool.submit(_dl_one, kv) for kv in dl_tasks.items()]
                for fut in as_completed(futs):
                    done_dl += 1
                    if progress_cb and (done_dl % 25 == 0 or done_dl == total_dl):
                        progress_cb(
                            15 + int(65 * done_dl / max(1, total_dl)),
                            100,
                            f"正在下载金铲铲「{entry.name}」图标 ({done_dl}/{total_dl})...",
                        )

        db_dict = {
            "version": version,
            "season": season_tag,
            "season_key": entry.key,
            "traits": traits_out,
            "heroes": heroes_out,
            "items": parsed_equips,
            "augments": augments_out,
        }
        self.version = version
        self.season = season_tag
        self.db_json_path.write_text(json.dumps(db_dict, ensure_ascii=False, indent=2), encoding="utf-8")
        self._populate_from_db_dict(db_dict)
        self.rebuild_indices(progress_cb=progress_cb)
        self._save_sync_meta()

        msg = (
            f"金铲铲「{entry.name}」({entry.season} v{version}) 同步完成！"
            f"{len(self.heroes)} 位棋子 / {len(self.traits_by_id)} 个羁绊 / "
            f"{len(self.items_by_short)} 件装备 / {len(self.augments_by_id)} 个海克斯。"
        )
        return True, msg
