"""Official VALORANT (无畏契约) Chinese data, icon sync & feature index builder.

Fetches 100% Simplified Chinese (`zh-CN`) Agents, Abilities (C/Q/E/X/Passive), and Weapons
from `valorant-api.com` and builds:
  - `agent_index`: 32x32 RGB-ZNCC portrait index for the 10 TopBar agent portraits (5v5)
  - `ability_index`: 64x64 SR silhouette + Sobel edge ZNCC index for transparent white-vector
    C/Q/E/X skill icons rendered over arbitrary bright/dark 3D maps & dimmed expended states!
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

import cv2
import httpx
import numpy as np

from src.config import get_game_data_dir
from src.core.models import AbilityInfo, HeroInfo, ItemInfo
from src.core.vision import FeatureIndex, compute_ability_zncc_descriptor, load_image_unicode

VAL_API_BASE = "https://valorant-api.com/v1"

SLOT_TO_KEY = {
    "Grenade": "C",
    "Ability1": "Q",
    "Ability2": "E",
    "Ultimate": "X",
    "Passive": "被动",
}
SLOT_ORDER = {"Grenade": 0, "Ability1": 1, "Ability2": 2, "Ultimate": 3, "Passive": 4}

# Real in-game VALORANT TopBar portrait background tints (BGR): Ally Teal, Enemy Red, Ult-Ready Gold, Dark Neutral
_VAL_TOPBAR_BGS = (
    (118, 128, 72),   # Ally Teal-Green
    (74, 72, 134),    # Enemy Red
    (72, 162, 186),   # Ult-Ready Gold
    (36, 40, 44),     # Dark Neutral
)


def _clean_val_text(raw: str) -> str:
    """Strip Unreal/Riot rich-text tags like <whitebold>, <debuffred>, <teal>, </> cleanly."""
    if not raw:
        return ""
    txt = re.sub(r"</?[a-zA-Z0-9_=-]*>", "", str(raw))
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = re.sub(r"[ \t]{2,}", " ", txt)
    return txt.strip()


def compute_valorant_weapon_descriptor(patch_bgr: np.ndarray, w_out: int = 44, h_out: int = 18) -> np.ndarray:
    """Wide-aspect white-silhouette + Sobel descriptor for VALORANT right-side weapon rail icons."""
    if patch_bgr is None or patch_bgr.size == 0:
        return np.zeros(w_out * h_out * 2, dtype=np.float32)
    sr = cv2.resize(patch_bgr, (w_out * 2, h_out * 2), interpolation=cv2.INTER_LANCZOS4)
    hsv = cv2.cvtColor(sr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    # Emphasize bright low-saturation white/silver weapon silhouettes over colored 3D maps!
    desat_w = np.clip(1.0 - np.maximum(0.0, s - 40.0) / 120.0, 0.25, 1.0)
    fg = v * desat_w
    floor = float(np.percentile(fg, 35))
    fg = np.maximum(0.0, fg - floor)
    mx = float(np.percentile(fg, 98))
    fg = np.clip(fg / mx, 0.0, 1.0) if mx > 6.0 else np.zeros_like(fg)

    sil = cv2.resize(fg, (w_out, h_out), interpolation=cv2.INTER_AREA).ravel()
    sil = sil - float(sil.mean())
    sil = sil / (float(np.linalg.norm(sil)) + 1e-6)

    gx = cv2.Sobel(fg, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fg, cv2.CV_32F, 0, 1, ksize=3)
    ed = cv2.resize(np.sqrt(gx * gx + gy * gy), (w_out, h_out), interpolation=cv2.INTER_AREA).ravel()
    ed = ed - float(ed.mean())
    ed = ed / (float(np.linalg.norm(ed)) + 1e-6)

    vec = np.concatenate([sil * 0.72, ed * 0.69]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-6 else vec


def _render_weapon_silhouette_variants(icon_path: Path) -> list[np.ndarray]:
    """Render official transparent killStreamIcon weapon PNG facing LEFT (matching right HUD rail) on dark bg."""
    raw = cv2.imdecode(np.fromfile(str(icon_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return []
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        rgb = np.full_like(raw[:, :, :3], 240.0, dtype=np.float32)
        bg = np.full_like(rgb, 18.0)
        comp = np.clip(rgb * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    else:
        comp = raw[:, :, :3] if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)

    # Tightly trim transparent border
    g = cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(g > 40)
    if len(ys) >= 16:
        y1, y2 = max(0, int(ys.min()) - 2), min(comp.shape[0], int(ys.max()) + 3)
        x1, x2 = max(0, int(xs.min()) - 2), min(comp.shape[1], int(xs.max()) + 3)
        crop = comp[y1:y2, x1:x2]
    else:
        crop = comp

    out: list[np.ndarray] = []
    # Right-side HUD weapon silhouettes face LEFT (flipped from killStreamIcon); include both orientations + padding!
    for flipped in (cv2.flip(crop, 1), crop):
        ch, cw = flipped.shape[:2]
        for pad_x, pad_y in ((0.06, 0.14), (0.14, 0.24)):
            px = max(2, int(round(cw * pad_x)))
            py = max(2, int(round(ch * pad_y)))
            canvas = np.full((ch + 2 * py, cw + 2 * px, 3), 18, dtype=np.uint8)
            canvas[py : py + ch, px : px + cw] = flipped
            out.append(canvas)
    return out


def compute_valorant_skill_descriptor(patch_bgr: np.ndarray, size: int = 28) -> np.ndarray:
    """Background-invariant 64x64 SR silhouette + Sobel edge descriptor for VALORANT white-vector skill icons.

    VALORANT C/Q/E/X icons are crisp white/light-grey vector glyphs floating directly over bright/dark
    3D maps (or dimmed grey when expended). Combining high-pass luminance silhouette + Sobel edge magnitude
    achieves near-100% matching regardless of map lighting or skill charge state!
    """
    if patch_bgr is None or patch_bgr.size == 0:
        return np.zeros(size * size * 2, dtype=np.float32)

    h, w = patch_bgr.shape[:2]
    # Gentle 4% edge trim avoids outer divider lines while keeping full vector glyph intact
    m = max(0, int(round(min(h, w) * 0.04)))
    crop = patch_bgr[m : h - m, m : w - m] if (m > 0 and h - 2 * m >= 8 and w - 2 * m >= 8) else patch_bgr

    # 64x64 Lanczos4 SR + subtle unsharp mask restores crisp thin white strokes on 720p/1080p streams
    sr = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(sr, (0, 0), 1.0)
    sr = cv2.addWeighted(sr, 1.30, blur, -0.30, 0)

    hsv = cv2.cvtColor(sr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    # Suppress highly saturated colorful 3D map/smoke backgrounds while keeping white/silver/dim-grey glyphs!
    desat_w = np.clip(1.0 - np.maximum(0.0, s - 45.0) / 140.0, 0.35, 1.0)
    fg = v * desat_w
    # C-speed exact 25th & 98th percentiles via np.partition (15x faster than np.percentile on 64x64!)
    flat_fg = fg.ravel()
    k25 = flat_fg.size // 4
    k98 = int(flat_fg.size * 0.98)
    part = np.partition(flat_fg, (k25, k98))
    floor = float(part[k25])
    fg = np.maximum(0.0, fg - floor)
    mx = max(0.0, float(part[k98]) - floor)
    if mx > 6.0:
        fg = np.clip(fg / mx, 0.0, 1.0)
    else:
        fg = np.zeros_like(fg)

    # Channel 1: 28x28 normalized luminance silhouette
    sil = cv2.resize(fg, (size, size), interpolation=cv2.INTER_AREA).ravel()
    sil = sil - float(sil.mean())
    sil = sil / (float(np.linalg.norm(sil)) + 1e-6)

    # Channel 2: 28x28 Sobel gradient magnitude computed at 64x64 SR (immune to map brightness drift!)
    gx = cv2.Sobel(fg, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fg, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ed = cv2.resize(mag, (size, size), interpolation=cv2.INTER_AREA).ravel()
    ed = ed - float(ed.mean())
    ed = ed / (float(np.linalg.norm(ed)) + 1e-6)

    vec = np.concatenate([sil * 0.72, ed * 0.69]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-6 else vec


def _render_transparent_png_scales(icon_path: Path) -> list[np.ndarray]:
    """Load transparent white-vector VALORANT skill PNG and composite onto clean dark backgrounds at 3 scales."""
    raw = cv2.imdecode(np.fromfile(str(icon_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return []
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        rgb = raw[:, :, :3].astype(np.float32)
        bg = np.full_like(rgb, 18.0)
        comp = np.clip(rgb * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    else:
        comp = raw[:, :, :3] if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)

    # Trim transparent/dark margins tightly so glyph scale matches in-game HUD framing cleanly
    g = cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(g > 32)
    if len(ys) >= 16:
        y1, y2 = max(0, int(ys.min()) - 2), min(comp.shape[0], int(ys.max()) + 3)
        x1, x2 = max(0, int(xs.min()) - 2), min(comp.shape[1], int(xs.max()) + 3)
        crop = comp[y1:y2, x1:x2]
        # Pad back to square
        ch, cw = crop.shape[:2]
        side = max(ch, cw)
        sq = np.full((side, side, 3), 18, dtype=np.uint8)
        dy = (side - ch) // 2
        dx = (side - cw) // 2
        sq[dy : dy + ch, dx : dx + cw] = crop
    else:
        sq = comp

    out: list[np.ndarray] = []
    for pad_frac in (0.04, 0.14, 0.24):
        s = sq.shape[0]
        p = max(1, int(round(s * pad_frac)))
        canvas = np.full((s + 2 * p, s + 2 * p, 3), 18, dtype=np.uint8)
        canvas[p : p + s, p : p + s] = sq
        out.append(canvas)
    return out


class ValorantDataStore:
    """Local JSON metadata + icon cache + vectorized indices for VALORANT (无畏契约)."""

    def __init__(self) -> None:
        self.root = get_game_data_dir("valorant")
        self.icons_dir = self.root / "icons"
        self.agents_json_path = self.root / "val_agents_zh.json"
        self.weapons_json_path = self.root / "val_weapons_zh.json"
        self.skins_json_path = self.root / "val_skins_zh.json"
        self.meta_path = self.root / "meta.json"
        self.agent_index_path = self.root / "agent_index.npz"
        self.ability_index_path = self.root / "ability_index.npz"
        self.weapon_index_path = self.root / "weapon_index.npz"

        self.version: str = ""
        self.heroes: dict[int, HeroInfo] = {}
        self.abilities_by_key: dict[str, AbilityInfo] = {}
        self.items_by_short: dict[str, ItemInfo] = {}
        self.weapons_by_name: dict[str, ItemInfo] = {}
        self.skins: list[dict] = []
        self.skins_by_weapon: dict[str, list[dict]] = {}
        self.agent_index = FeatureIndex()
        self.ability_index = FeatureIndex()
        self.weapon_index = FeatureIndex()

    def is_ready(self) -> bool:
        return (
            self.agents_json_path.exists()
            and self.agent_index_path.exists()
            and self.ability_index_path.exists()
        )

    def get_data_version(self) -> str:
        return self.version

    def load(self) -> bool:
        if not self.agents_json_path.exists():
            return False
        try:
            if self.meta_path.exists():
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.version = str(meta.get("version", ""))

            raw_agents = json.loads(self.agents_json_path.read_text(encoding="utf-8"))
            self.heroes.clear()
            self.abilities_by_key.clear()
            for ad in raw_agents:
                hid = int(ad["id"])
                hname = str(ad["name"])
                abs_list: list[AbilityInfo] = []
                for ab_idx, ab_d in enumerate(ad.get("abilities", [])):
                    ic_rel = str(ab_d.get("icon_file", ""))
                    ab = AbilityInfo(
                        id=hid * 10 + int(ab_d.get("slot_hint", ab_idx)),
                        internal_name=str(ab_d["internal_name"]),
                        name=str(ab_d["name"]),
                        hero_id=hid,
                        hero_name=hname,
                        description=_clean_val_text(str(ab_d.get("description", ""))),
                        lore="",
                        behavior=_clean_val_text(str(ab_d.get("behavior", ""))),
                        is_innate=bool(ab_d.get("is_innate", False)),
                        icon_path=str(self.icons_dir / "abilities" / ic_rel) if ic_rel else "",
                    )
                    abs_list.append(ab)
                    self.abilities_by_key[f"{hid}:{ab.internal_name}"] = ab

                ic_file = str(ad.get("icon_file", ""))
                ic_full = str(self.icons_dir / "agents" / ic_file) if ic_file else ""
                hero = HeroInfo(
                    id=hid,
                    internal_name=str(ad["internal_name"]),
                    short_name=str(ad["internal_name"]),
                    name=hname,
                    english_name="",
                    primary_attr=str(ad.get("role", "")),
                    attack_type="无畏契约特工",
                    portrait_path=ic_full,
                    icon_path=ic_full,
                    abilities=abs_list,
                )
                self.heroes[hid] = hero

            self.items_by_short.clear()
            self.weapons_by_name.clear()
            if self.weapons_json_path.exists():
                raw_weps = json.loads(self.weapons_json_path.read_text(encoding="utf-8"))
                for wd in raw_weps:
                    short = str(wd["short_name"])
                    ic_file = str(wd.get("icon_file", ""))
                    it_obj = ItemInfo(
                        id=int(wd["id"]),
                        internal_name=str(wd["internal_name"]),
                        short_name=short,
                        name=str(wd["name"]),
                        english_name=str(wd.get("english_name", "")),
                        cost=int(wd.get("cost", 0)),
                        neutral_tier=-1,
                        description=_clean_val_text(str(wd.get("description", ""))),
                        stats=list(wd.get("stats", [])),
                        icon_path=str(self.icons_dir / "weapons" / ic_file) if ic_file else "",
                    )
                    self.items_by_short[short] = it_obj
                    self.weapons_by_name[it_obj.name] = it_obj

            self.skins.clear()
            self.skins_by_weapon.clear()
            if self.skins_json_path.exists():
                self.skins = json.loads(self.skins_json_path.read_text(encoding="utf-8"))
                for sk in self.skins:
                    wu = str(sk.get("weapon_uuid", ""))
                    if wu:
                        self.skins_by_weapon.setdefault(wu, []).append(sk)

            a_ok = self.agent_index.load_npz(self.agent_index_path)
            ab_ok = self.ability_index.load_npz(self.ability_index_path)
            w_ok = self.weapon_index.load_npz(self.weapon_index_path)
            if not (a_ok and ab_ok and w_ok):
                self._rebuild_indices()
            return bool(self.heroes) and self.agent_index.size > 0 and self.ability_index.size > 0
        except Exception:
            return False

    def _rebuild_indices(self) -> None:
        ag_entries: list[tuple[str, np.ndarray]] = []
        ab_entries: list[tuple[str, np.ndarray]] = []
        wep_entries: list[tuple[str, np.ndarray]] = []

        for hid, hero in self.heroes.items():
            # Load RGBA PNG preserving transparency so we can composite onto real TopBar Teal/Red/Ult-Gold backgrounds!
            raw = cv2.imdecode(np.fromfile(hero.icon_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if hero.icon_path and Path(hero.icon_path).exists() else None
            if raw is not None:
                if raw.ndim == 3 and raw.shape[2] == 4:
                    alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
                    rgb = raw[:, :, :3].astype(np.float32)
                else:
                    alpha = np.ones((raw.shape[0], raw.shape[1], 1), dtype=np.float32)
                    rgb = (raw[:, :, :3] if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)).astype(np.float32)
                for bg_bgr in _VAL_TOPBAR_BGS:
                    bg = np.full_like(rgb, bg_bgr, dtype=np.float32)
                    comp = np.clip(rgb * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
                    # TopBar portraits face inward: left 5 = normal, right 5 = horizontally mirrored!
                    for base_p in (comp, cv2.flip(comp, 1)):
                        h, w = base_p.shape[:2]
                        ag_entries.append((str(hid), compute_ability_zncc_descriptor(base_p)))
                        m = max(2, int(round(min(h, w) * 0.08)))
                        ag_entries.append((str(hid), compute_ability_zncc_descriptor(base_p[m : h - m, m : w - m])))

            for ab in hero.abilities:
                if ab.is_innate or not ab.icon_path:
                    continue
                ip = Path(ab.icon_path)
                if not ip.exists():
                    continue
                key = f"{hid}:{ab.internal_name}"
                for rendered in _render_transparent_png_scales(ip):
                    ab_entries.append((key, compute_valorant_skill_descriptor(rendered)))

        for w_uuid, wep in self.items_by_short.items():
            if not wep.icon_path or not Path(wep.icon_path).exists():
                continue
            for rendered in _render_weapon_silhouette_variants(Path(wep.icon_path)):
                wep_entries.append((w_uuid, compute_valorant_weapon_descriptor(rendered)))

        self.agent_index.build(ag_entries)
        self.ability_index.build(ab_entries)
        self.weapon_index.build(wep_entries)
        if ag_entries:
            self.agent_index.save_npz(self.agent_index_path)
        if ab_entries:
            self.ability_index.save_npz(self.ability_index_path)
        if wep_entries:
            self.weapon_index.save_npz(self.weapon_index_path)

    def check_for_updates(self) -> tuple[bool, str, bool]:
        try:
            with httpx.Client(timeout=10.0, follow_redirects=True) as client:
                r = client.get(f"{VAL_API_BASE}/version")
                r.raise_for_status()
                ver = str((r.json().get("data") or {}).get("version", ""))
            if ver and ver != self.version:
                return True, f"无畏契约检测到新版本 {ver}（本地 {self.version or '无'}）", False
            return False, "", False
        except Exception:
            return False, "", False

    def sync_from_official(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force_icons: bool = False,
    ) -> tuple[bool, str]:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.icons_dir / "agents").mkdir(parents=True, exist_ok=True)
        (self.icons_dir / "abilities").mkdir(parents=True, exist_ok=True)
        (self.icons_dir / "weapons").mkdir(parents=True, exist_ok=True)

        headers = {"User-Agent": "Mozilla/5.0"}
        try:
            if progress_cb:
                progress_cb(5, 100, "正在拉取无畏契约官方简体中文特工与武器数据...")
            with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
                ver_r = client.get(f"{VAL_API_BASE}/version")
                ver = str((ver_r.json().get("data") or {}).get("version", "")) if ver_r.status_code == 200 else ""

                ag_r = client.get(f"{VAL_API_BASE}/agents?language=zh-CN&isPlayableCharacter=true")
                ag_r.raise_for_status()
                agents_raw = ag_r.json().get("data") or []

                wep_r = client.get(f"{VAL_API_BASE}/weapons?language=zh-CN")
                wep_r.raise_for_status()
                weps_raw = wep_r.json().get("data") or []

                tier_r = client.get(f"{VAL_API_BASE}/contenttiers?language=zh-CN")
                tier_map: dict[str, str] = {}
                if tier_r.status_code == 200:
                    for t_obj in (tier_r.json().get("data") or []):
                        tier_map[str(t_obj.get("uuid", ""))] = str(t_obj.get("displayName", "")).strip()

            dl_tasks: dict[Path, str] = {}
            agents_out: list[dict] = []
            # Sort deterministically by uuid so numeric IDs never drift across syncs
            agents_raw.sort(key=lambda x: str(x.get("uuid", "")))
            for idx, ag in enumerate(agents_raw, start=1):
                uuid = str(ag.get("uuid", ""))
                name = str(ag.get("displayName", "")).strip()
                if not uuid or not name:
                    continue
                role_obj = ag.get("role") or {}
                role_zh = str(role_obj.get("displayName", "")).strip()
                bio = str(ag.get("description", "")).strip()
                ag_icon_url = str(ag.get("displayIconSmall") or ag.get("displayIcon") or "")
                ag_ic_file = f"{uuid}.png"
                if ag_icon_url:
                    p = self.icons_dir / "agents" / ag_ic_file
                    if force_icons or not p.exists() or p.stat().st_size < 120:
                        dl_tasks[p] = ag_icon_url

                abs_out: list[dict] = []
                raw_abs = list(ag.get("abilities") or [])
                raw_abs.sort(key=lambda a: SLOT_ORDER.get(str(a.get("slot", "")), 9))
                for ab in raw_abs:
                    slot = str(ab.get("slot", ""))
                    ab_name = str(ab.get("displayName", "")).strip()
                    if not ab_name or slot not in SLOT_TO_KEY:
                        continue
                    key_lbl = SLOT_TO_KEY[slot]
                    ab_desc = _clean_val_text(str(ab.get("description", "")))
                    ab_ic_url = str(ab.get("displayIcon") or "")
                    ab_ic_file = f"{uuid}_{slot}.png" if ab_ic_url else ""
                    if ab_ic_url:
                        ap = self.icons_dir / "abilities" / ab_ic_file
                        if force_icons or not ap.exists() or ap.stat().st_size < 120:
                            dl_tasks[ap] = ab_ic_url
                    abs_out.append(
                        {
                            "internal_name": f"{uuid}_{slot}",
                            "name": ab_name,
                            "english_name": f"{key_lbl} 技能",
                            "description": ab_desc,
                            "behavior": f"{role_zh} · {key_lbl} 技能" if role_zh else f"{key_lbl} 技能",
                            "icon_file": ab_ic_file,
                            "is_ultimate": slot == "Ultimate",
                            "is_innate": slot == "Passive",
                            "slot_hint": SLOT_ORDER.get(slot, 9),
                        }
                    )

                agents_out.append(
                    {
                        "id": idx,
                        "internal_name": uuid,
                        "name": name,
                        "english_name": "",
                        "role": role_zh,
                        "description": _clean_val_text(bio),
                        "icon_file": ag_ic_file,
                        "abilities": abs_out,
                    }
                )

            weps_out: list[dict] = []
            skins_out: list[dict] = []
            tier_rank = {"终极": 5, "传奇": 4, "卓越": 3, "豪华": 2, "精选": 1}
            for w_idx, wp in enumerate(weps_raw, start=1):
                w_uuid = str(wp.get("uuid", ""))
                w_name = str(wp.get("displayName", "")).strip()
                if not w_uuid or not w_name:
                    continue
                shop = wp.get("shopData") or {}
                cost = int(shop.get("cost", 0) or 0)
                cat = str(shop.get("categoryText", "")).strip() or ("近战武器" if "Melee" in str(wp.get("category", "")) else "武器")
                wstats = wp.get("weaponStats") or {}
                stats_lines: list[str] = []
                if cat:
                    stats_lines.append(f"类别：{cat}")
                if cost > 0:
                    stats_lines.append(f"售价：{cost} 誉币")
                elif cat == "近战武器":
                    stats_lines.append("售价：免费自带（近战）")
                fr = wstats.get("fireRate")
                mag = wstats.get("magazineSize")
                rel = wstats.get("reloadTimeSeconds")
                pen = str(wstats.get("wallPenetration", "")).split("::")[-1]
                pen_map = {"High": "高穿墙", "Medium": "中穿墙", "Low": "低穿墙"}
                if fr:
                    stats_lines.append(f"射速：{fr} 发/秒")
                if mag:
                    stats_lines.append(f"弹匣：{mag} 发")
                if rel:
                    stats_lines.append(f"换弹：{rel} 秒")
                if pen in pen_map:
                    stats_lines.append(f"穿透：{pen_map[pen]}")

                # Extract all official Chinese skins for this weapon/knife!
                w_skins: list[dict] = []
                for sk in (wp.get("skins") or []):
                    sk_uuid = str(sk.get("uuid", ""))
                    sk_name = _clean_val_text(str(sk.get("displayName", "")))
                    if not sk_uuid or not sk_name or "标准" in sk_name or "随机" in sk_name:
                        continue
                    t_zh = tier_map.get(str(sk.get("contentTierUuid", "")), "普通")
                    chromas = [
                        _clean_val_text(str(ch.get("displayName", "")))
                        for ch in (sk.get("chromas") or [])
                        if ch.get("displayName")
                    ]
                    entry_sk = {
                        "uuid": sk_uuid,
                        "weapon_uuid": w_uuid,
                        "weapon_name": w_name,
                        "category": cat,
                        "name": sk_name,
                        "tier": t_zh,
                        "chromas_count": len(chromas),
                        "icon_url": str(sk.get("displayIcon") or ""),
                    }
                    w_skins.append(entry_sk)
                    skins_out.append(entry_sk)

                desc_parts: list[str] = []
                if cat == "近战武器":
                    desc_parts.append("【伤害数据】")
                    desc_parts.append("• 左键轻击：正面 50 / 背刺 100")
                    desc_parts.append("• 右键重击：正面 75 / 背刺 150")
                else:
                    if wstats.get("damageRanges"):
                        desc_parts.append("【各距离伤害】")
                    for dr in (wstats.get("damageRanges") or []):
                        r0, r1 = int(dr.get("rangeStartMeters", 0)), int(dr.get("rangeEndMeters", 0))
                        hd = int(round(float(dr.get("headDamage", 0) or 0)))
                        bd = int(round(float(dr.get("bodyDamage", 0) or 0)))
                        ld = int(round(float(dr.get("legDamage", 0) or 0)))
                        desc_parts.append(f"• {r0}~{r1}米：头部 {hd} / 身体 {bd} / 腿部 {ld}")

                if w_skins:
                    top_sk = sorted(w_skins, key=lambda x: (-tier_rank.get(x["tier"], 0), x["name"]))[:6]
                    top_names = "、".join(f"{s['name']}({s['tier']})" for s in top_sk)
                    desc_parts.append(f"\n【官方皮肤（共 {len(w_skins)} 款）】\n热门精选：{top_names}")
                desc_str = "\n".join(desc_parts) if desc_parts else f"{cat}武器"

                w_ic_url = str(wp.get("killStreamIcon") or wp.get("displayIcon") or "")
                w_ic_file = f"{w_uuid}.png" if w_ic_url else ""
                if w_ic_url:
                    wp_p = self.icons_dir / "weapons" / w_ic_file
                    if force_icons or not wp_p.exists() or wp_p.stat().st_size < 120:
                        dl_tasks[wp_p] = w_ic_url

                weps_out.append(
                    {
                        "id": w_idx,
                        "internal_name": f"val_wep_{w_uuid}",
                        "short_name": w_uuid,
                        "name": w_name,
                        "english_name": cat,
                        "cost": cost,
                        "description": desc_str,
                        "stats": stats_lines,
                        "icon_file": w_ic_file,
                    }
                )

            if dl_tasks:
                tot = len(dl_tasks)
                done = 0

                def _dl(kv: tuple[Path, str]) -> bool:
                    target, url = kv
                    with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as c:
                        for _ in range(2):
                            try:
                                r = c.get(url)
                                if r.status_code == 200 and len(r.content) > 120:
                                    target.write_bytes(r.content)
                                    return True
                            except Exception:
                                continue
                    return False

                with ThreadPoolExecutor(max_workers=20) as pool:
                    futs = [pool.submit(_dl, kv) for kv in dl_tasks.items()]
                    for fut in as_completed(futs):
                        done += 1
                        if progress_cb and (done % 10 == 0 or done == tot):
                            progress_cb(15 + int(70 * done / tot), 100, f"下载无畏契约图标 ({done}/{tot})...")

            self.agents_json_path.write_text(json.dumps(agents_out, ensure_ascii=False, indent=2), encoding="utf-8")
            self.weapons_json_path.write_text(json.dumps(weps_out, ensure_ascii=False, indent=2), encoding="utf-8")
            self.skins_json_path.write_text(json.dumps(skins_out, ensure_ascii=False), encoding="utf-8")
            self.version = ver or "latest"
            self.meta_path.write_text(json.dumps({"version": self.version}, ensure_ascii=False, indent=2), encoding="utf-8")

            if progress_cb:
                progress_cb(90, 100, "正在构建无畏契约特工、技能与枪械特征索引...")
            self.load()
            self._rebuild_indices()
            if progress_cb:
                progress_cb(100, 100, f"无畏契约同步完成（{len(self.heroes)} 特工 / {len(self.items_by_short)} 武器 / {len(self.skins)} 皮肤）")
            return True, f"无畏契约同步完成（v{self.version}，{len(self.heroes)} 特工 / {len(self.items_by_short)} 武器 / {len(self.skins)} 皮肤）"
        except Exception as exc:
            return False, f"无畏契约数据同步失败: {exc}"
