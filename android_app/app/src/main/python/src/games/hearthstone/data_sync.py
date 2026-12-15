"""Official Hearthstone (炉石传说 — 酒馆战棋 + 传统对战/竞技场) Chinese data sync & oval-art index builder.

Uses HearthstoneJSON (`api.hearthstonejson.com/v1/latest/zhCN/cards.json`) and official 256x256
card artwork (`art.hearthstonejson.com/v1/256x/<cardId>.jpg`) to build:
  - `bg_board_index`: Battlegrounds minions (with golden triple text!), tavern spells, trinkets & quests
  - `bg_hero_index`: Battlegrounds heroes & hero powers
  - `cons_board_index`: Constructed (Standard + Wild + Arena) collectible minions, locations & weapons
  - `cons_hp_index`: Constructed basic & hero-card hero powers
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import httpx
import numpy as np

from src.config import get_game_data_dir
from src.core.models import AbilityInfo, HeroInfo, ItemInfo
from src.core.vision import FeatureIndex, load_image_unicode

HS_CARDS_URL = "https://api.hearthstonejson.com/v1/latest/zhCN/cards.json"
HS_ART_BASE = "https://art.hearthstonejson.com/v1/256x"

RACE_ZH = {
    "BEAST": "野兽",
    "DEMON": "恶魔",
    "DRAGON": "龙",
    "ELEMENTAL": "元素",
    "MECHANICAL": "机械",
    "MURLOC": "鱼人",
    "NAGA": "纳迦",
    "PIRATE": "海盗",
    "QUILBOAR": "野猪人",
    "UNDEAD": "亡灵",
    "ALL": "全部",
    "TOTEM": "图腾",
    "DRAENEI": "德莱尼",
}

CLASS_ZH = {
    "DEATHKNIGHT": "死亡骑士",
    "DEMONHUNTER": "恶魔猎手",
    "DRUID": "德鲁伊",
    "HUNTER": "猎人",
    "MAGE": "法师",
    "PALADIN": "圣骑士",
    "PRIEST": "牧师",
    "ROGUE": "潜行者",
    "SHAMAN": "萨满祭司",
    "WARLOCK": "术士",
    "WARRIOR": "战士",
    "NEUTRAL": "中立",
}

TYPE_ZH = {
    "MINION": "随从",
    "SPELL": "法术",
    "WEAPON": "武器",
    "LOCATION": "地标",
    "HERO": "英雄",
    "HERO_POWER": "英雄技能",
    "BATTLEGROUND_SPELL": "酒馆法术",
    "BATTLEGROUND_TRINKET": "饰品",
    "BATTLEGROUND_QUEST_REWARD": "任务奖励",
}

# Precomputed 24x24 upper-center oval mask: ignores bottom Attack/Health badges & outer Taunt/Divine-Shield borders!
_OVAL_SZ = 24
_YY, _XX = np.mgrid[0:_OVAL_SZ, 0:_OVAL_SZ]
_OVAL_MASK = (
    (((_XX - (_OVAL_SZ - 1) * 0.5) / (_OVAL_SZ * 0.41)) ** 2
     + ((_YY - (_OVAL_SZ - 1) * 0.45) / (_OVAL_SZ * 0.39)) ** 2) <= 1.0
) & (_YY <= int(_OVAL_SZ * 0.76))
_OVAL_IDX = np.flatnonzero(_OVAL_MASK)
_OVAL_DIM = int(len(_OVAL_IDX))


def _clean_hs_text(raw: str) -> str:
    if not raw:
        return ""
    txt = str(raw)
    txt = txt.replace("[x]", "").replace("\r\n", "\n").replace("\r", "\n")
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = txt.replace("$", "").replace("#", "")
    txt = re.sub(r"\s*\n\s*", "\n", txt)
    txt = re.sub(r"[ \t]{2,}", " ", txt)
    return txt.strip()


def compute_hs_oval_art_descriptor(patch_bgr: np.ndarray) -> np.ndarray:
    """Oval-masked RGB-ZNCC (65%) + Sobel-edge ZNCC (35%) strictly over the upper-center card artwork.

    Immune to Hearthstone's bottom Attack/Health badges, Taunt shields, golden Divine Shield bubbles,
    Reborn cyan frames, and Poisonous/Deathrattle icons!
    """
    dim_out = _OVAL_DIM * 4
    if patch_bgr is None or patch_bgr.size == 0:
        return np.zeros(dim_out, dtype=np.float32)

    # Resize to 48x48 first for clean Sobel gradients, then downsample to 24x24
    r48 = cv2.resize(patch_bgr, (48, 48), interpolation=cv2.INTER_AREA)
    g48 = cv2.cvtColor(r48, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g48, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g48, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.resize(np.sqrt(gx * gx + gy * gy), (_OVAL_SZ, _OVAL_SZ), interpolation=cv2.INTER_AREA)

    r24 = cv2.resize(r48, (_OVAL_SZ, _OVAL_SZ), interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb = r24.reshape(-1, 3)[_OVAL_IDX].ravel()
    rgb = rgb - float(rgb.mean())
    rgb = rgb / (float(np.linalg.norm(rgb)) + 1e-6)

    ed = mag.ravel()[_OVAL_IDX]
    ed = ed - float(ed.mean())
    ed = ed / (float(np.linalg.norm(ed)) + 1e-6)

    vec = np.concatenate([rgb * 0.78, ed * 0.62]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-6 else vec


def compute_hs_gray_sobel_oval_descriptor(patch_bgr: np.ndarray) -> np.ndarray:
    """Color-immune Grayscale + Sobel ZNCC over the upper-center oval (immune to Golden Divine Shield & Cyan Reborn!)."""
    dim_out = _OVAL_DIM * 2
    if patch_bgr is None or patch_bgr.size == 0:
        return np.zeros(dim_out, dtype=np.float32)
    r48 = cv2.resize(patch_bgr, (48, 48), interpolation=cv2.INTER_AREA)
    g48 = cv2.cvtColor(r48, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g48, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g48, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.resize(np.sqrt(gx * gx + gy * gy), (_OVAL_SZ, _OVAL_SZ), interpolation=cv2.INTER_AREA)
    g24 = cv2.resize(g48, (_OVAL_SZ, _OVAL_SZ), interpolation=cv2.INTER_AREA)

    gv = g24.ravel()[_OVAL_IDX]
    gv = gv - float(gv.mean())
    gv = gv / (float(np.linalg.norm(gv)) + 1e-6)

    ed = mag.ravel()[_OVAL_IDX]
    ed = ed - float(ed.mean())
    ed = ed / (float(np.linalg.norm(ed)) + 1e-6)

    vec = np.concatenate([gv * 0.58, ed * 0.81]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-6 else vec


def compute_hs_hand_wedge_descriptor(patch_bgr: np.ndarray) -> np.ndarray:
    """Occlusion-immune LEFT-68% upper art descriptor for Hearthstone hand cards (works even in crowded 8-10 card fans!)."""
    if patch_bgr is None or patch_bgr.size == 0:
        return np.zeros(14 * 14 * 4, dtype=np.float32)
    # In crowded Hearthstone hands, each card's RIGHT side is covered by the next card,
    # while its LEFT-UPPER art wedge remains exposed!
    h, w = patch_bgr.shape[:2]
    wedge = patch_bgr[: max(8, int(round(h * 0.92))), : max(8, int(round(w * 0.72)))]
    r28 = cv2.resize(wedge, (28, 28), interpolation=cv2.INTER_AREA)
    g28 = cv2.cvtColor(r28, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g28, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g28, cv2.CV_32F, 0, 1, ksize=3)
    ed = cv2.resize(np.sqrt(gx * gx + gy * gy), (14, 14), interpolation=cv2.INTER_AREA).ravel()
    ed = ed - float(ed.mean())
    ed = ed / (float(np.linalg.norm(ed)) + 1e-6)

    r14 = cv2.resize(r28, (14, 14), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    r14 = r14 - float(r14.mean())
    r14 = r14 / (float(np.linalg.norm(r14)) + 1e-6)

    vec = np.concatenate([r14 * 0.76, ed * 0.65]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-6 else vec


_HS_CLAHE = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))


def enhance_hs_small_patch(patch_bgr: np.ndarray, target_min_w: int = 88) -> np.ndarray:
    """Super-resolve & sharpen small blurry livestream patches BEFORE recognition (Lanczos4 + LAB CLAHE + Unsharp Mask).

    Dramatically restores crisp faces, helmets, beards, goggles & card details compressed by H.264 streams
    while preserving natural RGB hues!
    """
    if patch_bgr is None or patch_bgr.size == 0:
        return patch_bgr
    h, w = patch_bgr.shape[:2]
    if h < 10 or w < 10:
        return patch_bgr
    if w < target_min_w:
        sc = float(target_min_w) / float(w)
        img = cv2.resize(
            patch_bgr,
            (max(12, int(round(w * sc))), max(12, int(round(h * sc)))),
            interpolation=cv2.INTER_LANCZOS4,
        )
    else:
        img = patch_bgr
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _HS_CLAHE.apply(lab[:, :, 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 1.1)
    return cv2.addWeighted(out, 1.50, blur, -0.50, 0)


def compute_hs_lb_portrait_descriptor(patch_bgr: np.ndarray) -> np.ndarray:
    """Upper-portrait square descriptor for Battlegrounds left 8-player leaderboard tiles.

    Focuses strictly on the central-upper face/bust region (ignoring the bottom health bar,
    dead-hero skull at bottom-center, and outer red/blue frame!).
    """
    if patch_bgr is None or patch_bgr.size == 0:
        return np.zeros(16 * 12 * 4, dtype=np.float32)
    r32 = cv2.resize(patch_bgr, (32, 24), interpolation=cv2.INTER_AREA)
    g32 = cv2.cvtColor(r32, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g32, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.resize(np.sqrt(gx * gx + gy * gy), (16, 12), interpolation=cv2.INTER_AREA)

    r16 = cv2.resize(r32, (16, 12), interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb = r16.ravel()
    rgb = rgb - float(rgb.mean())
    rgb = rgb / (float(np.linalg.norm(rgb)) + 1e-6)

    ed = mag.ravel()
    ed = ed - float(ed.mean())
    ed = ed / (float(np.linalg.norm(ed)) + 1e-6)

    vec = np.concatenate([rgb * 0.72, ed * 0.69]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-6 else vec


def _crop_art_for_lb_tile(art_bgr: np.ndarray, is_skin: bool = False) -> list[np.ndarray]:
    """Generate 14 aspect-ratio-locked (h/w ≈ 0.60) multi-zoom headshot crops (+ dead grayscale) for BG leaderboard tiles.

    Covers the ENTIRE range of Blizzard's leaderboard portrait zooms from wide dragon busts (0.90w)
    down to ultra-tight top helmets (Lich King 0.44w @ y=0.01..0.27), upper faces (Brann 0.44w @ y=0.05..0.31),
    tight center faces (Cyber-Finley 0.48w), and lower-center faces (Doctor Holli'dae 0.52w @ y=0.26..0.58)!
    """
    h, w = art_bgr.shape[:2]
    crops_spec = (
        (0.05, 0.58, 0.05, 0.95),  # wide upper bust (dragons / monsters, w=0.90)
        (0.05, 0.48, 0.14, 0.86),  # standard center headshot (w=0.72)
        (0.01, 0.27, 0.28, 0.72),  # ultra-tight TOP helmet/head (Lich King, w=0.44)
        (0.05, 0.31, 0.25, 0.69),  # ultra-tight upper-left-center face (Brann, w=0.44)
        (0.05, 0.31, 0.31, 0.75),  # ultra-tight upper-right-center face (w=0.44)
        (0.11, 0.39, 0.26, 0.74),  # ultra-tight center face (Cyber-Finley, w=0.48)
        (0.18, 0.48, 0.24, 0.74),  # tight mid-center face (w=0.50)
        (0.26, 0.58, 0.24, 0.76),  # tight lower-center face (Doctor Holli'dae, w=0.52)
        (0.32, 0.68, 0.22, 0.74),  # tight lower dragon/monster head (Galakrond, w=0.52)
        (0.14, 0.48, 0.28, 0.78),  # tight upper-right-center face (Ghost A.F.Kay, w=0.50)
        (0.04, 0.40, 0.24, 0.84),  # medium upper-right face (Master Nguyen, w=0.60)
        (0.04, 0.40, 0.16, 0.76),  # medium upper-left face (w=0.60)
        (0.14, 0.50, 0.18, 0.78),  # medium mid-center face (w=0.60)
        (0.22, 0.60, 0.16, 0.80),  # medium lower bust (w=0.64)
        (0.12, 0.62, 0.12, 0.88),  # wide lower bust (w=0.76)
        (0.08, 0.72, 0.08, 0.92),  # full portrait fallback
    )
    use_specs = crops_spec[:13] if is_skin else crops_spec
    out: list[np.ndarray] = []
    for y1f, y2f, x1f, x2f in use_specs:
        y1, y2 = int(h * y1f), int(h * y2f)
        x1, x2 = int(w * x1f), int(w * x2f)
        if y2 > y1 + 12 and x2 > x1 + 12:
            out.append(art_bgr[y1:y2, x1:x2])
    # Dead/eliminated darkened grayscale variants on the 3 primary headshot crops (both base heroes AND skins!)
    for src_img in out[:3]:
        gray = cv2.cvtColor(src_img, cv2.COLOR_BGR2GRAY)
        out.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    return out


# Canonical basic Hero Power IDs for all 11 Constructed/Arena classes
BASIC_CLASS_HP_IDS = {
    "DEATHKNIGHT": "HERO_11bp",
    "DEMONHUNTER": "HERO_10bp",
    "DRUID": "HERO_06bp",
    "HUNTER": "HERO_05bp",
    "MAGE": "HERO_08bp",
    "PALADIN": "HERO_04bp",
    "PRIEST": "HERO_09bp",
    "ROGUE": "HERO_03bp",
    "SHAMAN": "HERO_02bp",
    "WARLOCK": "HERO_07bp",
    "WARRIOR": "HERO_01bp",
}


def _crop_art_for_board_oval(art_bgr: np.ndarray) -> list[np.ndarray]:
    """Generate 2 realistic in-game oval framing crops from HearthstoneJSON's square 256x256 card art."""
    h, w = art_bgr.shape[:2]
    # In-game minion ovals show the central ~76% vertical portrait crop of the 256x256 artwork
    out: list[np.ndarray] = []
    for y_top_f, y_bot_f, x_pad_f in ((0.06, 0.88, 0.12), (0.12, 0.94, 0.16)):
        y1, y2 = int(h * y_top_f), int(h * y_bot_f)
        x1, x2 = int(w * x_pad_f), int(w * (1.0 - x_pad_f))
        if y2 > y1 + 16 and x2 > x1 + 16:
            out.append(art_bgr[y1:y2, x1:x2])
    return out


class HearthstoneDataStore:
    """Local JSON metadata + artwork cache + vectorized indices for Hearthstone (BG + Constructed)."""

    def __init__(self) -> None:
        self.root = get_game_data_dir("hearthstone")
        self.art_dir = self.root / "art"
        self.bg_cards_path = self.root / "hs_bg_zh.json"
        self.cons_cards_path = self.root / "hs_cons_zh.json"
        self.meta_path = self.root / "meta.json"
        self.bg_board_idx_path = self.root / "bg_board_index.npz"
        self.bg_board_gray_idx_path = self.root / "bg_board_gray_index.npz"
        self.bg_hand_idx_path = self.root / "bg_hand_index.npz"
        self.bg_hero_idx_path = self.root / "bg_hero_index.npz"
        self.bg_lb_hero_idx_path = self.root / "bg_lb_hero_index.npz"
        self.bg_lb_thumbs_path = self.root / "bg_lb_thumbs.npz"
        self.cons_board_idx_path = self.root / "cons_board_index.npz"
        self.cons_hand_idx_path = self.root / "cons_hand_index.npz"
        self.cons_hp_idx_path = self.root / "cons_hp_index.npz"
        self.cons_hero_idx_path = self.root / "cons_hero_index.npz"

        self.version: str = ""
        # BG heroes -> HeroInfo (so built-in encyclopedia Hero tab lists BG heroes!)
        self.heroes: dict[int, HeroInfo] = {}
        self.bg_heroes_by_cid: dict[str, HeroInfo] = {}
        self.bg_hero_skins: list[tuple[str, str]] = []  # (skin_cid, parent_hero_cid)
        self.bg_art_to_hero_cid: dict[str, str] = {}  # art_cid (base or skin) -> parent_hero_cid
        self.bg_lb_thumbs: dict[str, np.ndarray] = {}  # art_cid -> 64x52 sharpened uint8 upper-portrait BGR thumbnail
        self.bg_hp_by_cid: dict[str, AbilityInfo] = {}
        self.cons_hp_by_cid: dict[str, AbilityInfo] = {}
        self.cons_heroes_by_cid: dict[str, HeroInfo] = {}
        # All board & hand cards (BG minions/spells/hand-spells/trinkets + Constructed minions/spells/locations/weapons)
        self.bg_cards_by_cid: dict[str, ItemInfo] = {}
        self.bg_cards_by_name: dict[str, ItemInfo] = {}
        self.bg_board_eligible_cids: set[str] = set()  # strictly Minions & Tavern Spells (NO Trinkets on board!)
        self.cons_cards_by_cid: dict[str, ItemInfo] = {}
        self.cons_cards_by_name: dict[str, ItemInfo] = {}
        self.cons_board_eligible_cids: set[str] = set()  # Minions, Locations, Weapons
        self.bg_active_pool_cids: set[str] = set()
        self.items_by_short: dict[str, ItemInfo] = {}

        self.bg_board_index = FeatureIndex()
        self.bg_board_gray_index = FeatureIndex()
        self.bg_hand_index = FeatureIndex()
        self.bg_hero_index = FeatureIndex()
        self.bg_lb_hero_index = FeatureIndex()
        self.bg_hp_index = FeatureIndex()
        self.cons_board_index = FeatureIndex()
        self.cons_hand_index = FeatureIndex()
        self.cons_hp_index = FeatureIndex()
        self.cons_hero_index = FeatureIndex()

    def is_ready(self) -> bool:
        return (
            self.bg_cards_path.exists()
            and self.bg_board_idx_path.exists()
            and self.bg_hero_idx_path.exists()
        )

    def get_data_version(self) -> str:
        return self.version

    def _art_path(self, cid: str) -> str:
        return str(self.art_dir / f"{cid}.jpg")

    def load(self) -> bool:
        if not self.bg_cards_path.exists():
            return False
        try:
            if self.meta_path.exists():
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.version = str(meta.get("version", ""))

            self.heroes.clear()
            self.bg_heroes_by_cid.clear()
            self.bg_hero_skins.clear()
            self.bg_art_to_hero_cid.clear()
            self.bg_lb_thumbs.clear()
            self.bg_hp_by_cid.clear()
            self.bg_cards_by_cid.clear()
            self.bg_cards_by_name.clear()
            self.bg_board_eligible_cids.clear()
            self.bg_active_pool_cids.clear()
            self.cons_cards_by_cid.clear()
            self.cons_cards_by_name.clear()
            self.cons_board_eligible_cids.clear()
            self.cons_hp_by_cid.clear()
            self.cons_heroes_by_cid.clear()
            self.items_by_short.clear()

            bg_raw = json.loads(self.bg_cards_path.read_text(encoding="utf-8"))
            for idx, h_d in enumerate(bg_raw.get("heroes", []), start=1):
                cid = str(h_d["id"])
                ic = self._art_path(cid)
                hp_abs: list[AbilityInfo] = []
                if h_d.get("hp_id"):
                    hp_cid = str(h_d["hp_id"])
                    hp_ab = AbilityInfo(
                        id=idx * 10 + 1,
                        internal_name=hp_cid,
                        name=str(h_d.get("hp_name", "英雄技能")),
                        hero_id=idx,
                        hero_name=str(h_d["name"]),
                        description=str(h_d.get("hp_desc", "")),
                        mana_costs=str(h_d.get("hp_cost", "")),
                        behavior="酒馆战棋 · 英雄技能",
                        icon_path=self._art_path(hp_cid),
                    )
                    hp_abs.append(hp_ab)
                    self.bg_hp_by_cid[hp_cid] = hp_ab

                hero = HeroInfo(
                    id=idx,
                    internal_name=cid,
                    short_name=cid,
                    name=str(h_d["name"]),
                    english_name=f"护甲 {h_d.get('armor', 0)}",
                    primary_attr="酒馆战棋",
                    attack_type="战棋英雄",
                    armor=float(h_d.get("armor", 0) or 0),
                    portrait_path=ic,
                    icon_path=ic,
                    abilities=hp_abs,
                )
                self.heroes[idx] = hero
                self.bg_heroes_by_cid[cid] = hero
                self.bg_art_to_hero_cid[cid] = cid

            for sk in bg_raw.get("hero_skins", []):
                sk_id = str(sk.get("id", ""))
                p_id = str(sk.get("parent_id", ""))
                if sk_id and p_id in self.bg_heroes_by_cid:
                    self.bg_hero_skins.append((sk_id, p_id))
                    self.bg_art_to_hero_cid[sk_id] = p_id

            for hp_idx, hp_d in enumerate(bg_raw.get("hero_powers", []), start=1):
                cid = str(hp_d["id"])
                if cid in self.bg_hp_by_cid:
                    continue
                self.bg_hp_by_cid[cid] = AbilityInfo(
                    id=9000 + hp_idx,
                    internal_name=cid,
                    name=str(hp_d["name"]),
                    hero_id=0,
                    hero_name="酒馆战棋",
                    description=str(hp_d.get("description", "")),
                    mana_costs=str(hp_d.get("cost_str", "")),
                    behavior="酒馆战棋 · 英雄技能",
                    icon_path=self._art_path(cid),
                )

            for c_idx, cd in enumerate(bg_raw.get("cards", []), start=1):
                cid = str(cd["id"])
                if cd.get("in_pool"):
                    self.bg_active_pool_cids.add(cid)
                ctype_s = str(cd.get("ctype", ""))
                st_list = list(cd.get("stats", []))
                # Exclude Trinkets & Quest Rewards from board minion index (they NEVER appear on board rows!)
                is_board_elig = (
                    (ctype_s in ("MINION", "BATTLEGROUND_SPELL"))
                    or (not ctype_s and "酒馆饰品" not in st_list and "任务奖励" not in st_list and "手牌法术" not in st_list)
                )
                if is_board_elig:
                    self.bg_board_eligible_cids.add(cid)
                it = ItemInfo(
                    id=10000 + c_idx,
                    internal_name=f"hs_bg_{cid}",
                    short_name=cid,
                    name=str(cd["name"]),
                    english_name=str(cd.get("subtitle", "酒馆战棋")),
                    cost=int(cd.get("tier", 0) or 0),
                    neutral_tier=int(cd.get("tier", 0) or 0),
                    description=str(cd.get("description", "")),
                    stats=st_list,
                    icon_path=self._art_path(cid),
                )
                self.bg_cards_by_cid[cid] = it
                self.bg_cards_by_name[it.name] = it
                self.items_by_short[cid] = it

            if self.cons_cards_path.exists():
                cons_raw = json.loads(self.cons_cards_path.read_text(encoding="utf-8"))
                for hp_idx, hp_d in enumerate(cons_raw.get("hero_powers", []), start=1):
                    cid = str(hp_d["id"])
                    self.cons_hp_by_cid[cid] = AbilityInfo(
                        id=20000 + hp_idx,
                        internal_name=cid,
                        name=str(hp_d["name"]),
                        hero_id=0,
                        hero_name=str(hp_d.get("card_class", "传统模式")),
                        description=str(hp_d.get("description", "")),
                        mana_costs=str(hp_d.get("cost_str", "")),
                        behavior="传统对战 · 英雄技能",
                        icon_path=self._art_path(cid),
                    )
                for c_idx, cd in enumerate(cons_raw.get("cards", []), start=1):
                    cid = str(cd["id"])
                    ctype_c = str(cd.get("ctype", ""))
                    if ctype_c != "SPELL":
                        self.cons_board_eligible_cids.add(cid)
                    it = ItemInfo(
                        id=30000 + c_idx,
                        internal_name=f"hs_cons_{cid}",
                        short_name=cid,
                        name=str(cd["name"]),
                        english_name=str(cd.get("subtitle", "传统对战")),
                        cost=int(cd.get("cost", 0) or 0),
                        neutral_tier=-1,
                        description=str(cd.get("description", "")),
                        stats=list(cd.get("stats", [])),
                        icon_path=self._art_path(cid),
                    )
                    self.cons_cards_by_cid[cid] = it
                    self.cons_cards_by_name[it.name] = it
                    if cid not in self.items_by_short:
                        self.items_by_short[cid] = it
                for h_idx, hd in enumerate(cons_raw.get("heroes", []), start=1):
                    cid = str(hd["id"])
                    hp_cid = str(hd.get("hp_id", ""))
                    hp_obj = self.cons_hp_by_cid.get(hp_cid)
                    cls_zh = str(hd.get("card_class", "传统对战"))
                    self.cons_heroes_by_cid[cid] = HeroInfo(
                        id=50000 + h_idx,
                        internal_name=cid,
                        short_name=cid,
                        name=str(hd["name"]),
                        english_name=cls_zh,
                        primary_attr=f"炉石 · {cls_zh}",
                        attack_type="传统对战英雄",
                        base_health=int(hd.get("health", 30) or 30),
                        armor=float(hd.get("armor", 0) or 0),
                        portrait_path=self._art_path(cid),
                        icon_path=self._art_path(cid),
                        abilities=[hp_obj] if hp_obj is not None else [],
                    )

            ok_bg_b = self.bg_board_index.load_npz(self.bg_board_idx_path)
            ok_bg_g = self.bg_board_gray_index.load_npz(self.bg_board_gray_idx_path)
            ok_bg_hd = self.bg_hand_index.load_npz(self.bg_hand_idx_path)
            ok_bg_h = self.bg_hero_index.load_npz(self.bg_hero_idx_path)
            ok_bg_lb = self.bg_lb_hero_index.load_npz(self.bg_lb_hero_idx_path)
            ok_bg_th = self._load_bg_lb_thumbs()
            self.cons_board_index.load_npz(self.cons_board_idx_path)
            self.cons_hand_index.load_npz(self.cons_hand_idx_path)
            self.cons_hp_index.load_npz(self.cons_hp_idx_path)
            self.cons_hero_index.load_npz(self.cons_hero_idx_path)
            # Load BG hero powers from bg_hp_index if present
            bg_hp_p = self.root / "bg_hp_index.npz"
            if bg_hp_p.exists():
                self.bg_hp_index.load_npz(bg_hp_p)
            if not (ok_bg_b and ok_bg_g and ok_bg_hd and ok_bg_h and ok_bg_lb and ok_bg_th):
                self._rebuild_indices()
            return bool(self.bg_cards_by_cid) and self.bg_board_index.size > 0
        except Exception:
            return False

    def _load_bg_lb_thumbs(self) -> bool:
        if not self.bg_lb_thumbs_path.exists():
            return False
        try:
            with np.load(self.bg_lb_thumbs_path, allow_pickle=False) as d:
                keys = d["keys"]
                imgs = d["imgs"]
                self.bg_lb_thumbs = {str(k): imgs[i] for i, k in enumerate(keys)}
            return len(self.bg_lb_thumbs) >= 100
        except Exception:
            self.bg_lb_thumbs.clear()
            return False

    @staticmethod
    def _make_lb_thumb(art_bgr: np.ndarray) -> np.ndarray:
        """Build 64x58 sharpened uint8 portrait thumbnail for Stage-2 multi-scale template verification."""
        h = art_bgr.shape[0]
        up = art_bgr[: max(32, int(round(h * 0.92))), :]
        t64 = cv2.resize(up, (64, 58), interpolation=cv2.INTER_AREA)
        blur = cv2.GaussianBlur(t64, (0, 0), 0.9)
        return cv2.addWeighted(t64, 1.35, blur, -0.35, 0)

    def _rebuild_indices(self) -> None:
        bg_board_entries: list[tuple[str, np.ndarray]] = []
        bg_board_gray_entries: list[tuple[str, np.ndarray]] = []
        bg_hand_entries: list[tuple[str, np.ndarray]] = []
        bg_hero_entries: list[tuple[str, np.ndarray]] = []
        bg_lb_entries: list[tuple[str, np.ndarray]] = []
        bg_hp_entries: list[tuple[str, np.ndarray]] = []
        cons_board_entries: list[tuple[str, np.ndarray]] = []
        cons_hand_entries: list[tuple[str, np.ndarray]] = []
        cons_hp_entries: list[tuple[str, np.ndarray]] = []
        cons_hero_entries: list[tuple[str, np.ndarray]] = []

        for cid, it in self.bg_cards_by_cid.items():
            ic = load_image_unicode(it.icon_path)
            if ic is None:
                continue
            h_i, w_i = ic.shape[:2]
            c_art = ic[int(h_i * 0.08) : int(h_i * 0.88), int(w_i * 0.12) : int(w_i * 0.88)]
            # Hand index includes ONLY playable BG hand cards (Minions, Tavern Spells, Hand Spells like 上锁宝箱 — NO Trinkets!)
            if "酒馆饰品" not in it.stats and "任务奖励" not in it.stats:
                bg_hand_entries.append((cid, compute_hs_oval_art_descriptor(c_art)))
            if cid in self.bg_board_eligible_cids:
                for crop in _crop_art_for_board_oval(ic):
                    bg_board_entries.append((cid, compute_hs_oval_art_descriptor(crop)))
                bg_board_gray_entries.append((cid, compute_hs_gray_sobel_oval_descriptor(c_art)))

        # Index all 125 base BG heroes + 622 BG Hero Skins into BOTH main-portrait & left-leaderboard indices!
        # Store exact art_cid as key in bg_lb_hero_index + 64x52 sharpened thumbnail for Stage-2 multi-scale verification!
        lb_thumb_keys: list[str] = []
        lb_thumb_imgs: list[np.ndarray] = []
        self.bg_lb_thumbs.clear()
        for cid, hero in self.bg_heroes_by_cid.items():
            ic = load_image_unicode(hero.icon_path)
            if ic is None:
                continue
            for crop in _crop_art_for_board_oval(ic):
                bg_hero_entries.append((cid, compute_hs_oval_art_descriptor(crop)))
            for lb_crop in _crop_art_for_lb_tile(ic):
                bg_lb_entries.append((cid, compute_hs_lb_portrait_descriptor(lb_crop)))
            th = self._make_lb_thumb(ic)
            self.bg_lb_thumbs[cid] = th
            lb_thumb_keys.append(cid)
            lb_thumb_imgs.append(th)

        for sk_id, parent_cid in self.bg_hero_skins:
            ic = load_image_unicode(self._art_path(sk_id))
            if ic is None:
                continue
            for crop in _crop_art_for_board_oval(ic):
                bg_hero_entries.append((parent_cid, compute_hs_oval_art_descriptor(crop)))
            for lb_crop in _crop_art_for_lb_tile(ic, is_skin=True):
                bg_lb_entries.append((sk_id, compute_hs_lb_portrait_descriptor(lb_crop)))
            th = self._make_lb_thumb(ic)
            self.bg_lb_thumbs[sk_id] = th
            lb_thumb_keys.append(sk_id)
            lb_thumb_imgs.append(th)

        for cid, ab in self.bg_hp_by_cid.items():
            ic = load_image_unicode(ab.icon_path)
            if ic is None:
                continue
            bg_hp_entries.append((cid, compute_hs_oval_art_descriptor(ic)))

        for cid, it in self.cons_cards_by_cid.items():
            ic = load_image_unicode(it.icon_path)
            if ic is None:
                continue
            h, w = ic.shape[:2]
            c_art = ic[int(h * 0.08) : int(h * 0.90), int(w * 0.13) : int(w * 0.87)]
            desc_c = compute_hs_oval_art_descriptor(c_art)
            cons_hand_entries.append((cid, desc_c))
            if cid in self.cons_board_eligible_cids:
                cons_board_entries.append((cid, desc_c))

        for cid, ab in self.cons_hp_by_cid.items():
            ic = load_image_unicode(ab.icon_path)
            if ic is None:
                continue
            cons_hp_entries.append((cid, compute_hs_oval_art_descriptor(ic)))

        for cid, hero in self.cons_heroes_by_cid.items():
            ic = load_image_unicode(hero.icon_path)
            if ic is None:
                continue
            h_c, w_c = ic.shape[:2]
            c_art = ic[int(h_c * 0.08) : int(h_c * 0.90), int(w_c * 0.12) : int(w_c * 0.88)]
            cons_hero_entries.append((cid, compute_hs_oval_art_descriptor(c_art)))

        self.bg_board_index.build(bg_board_entries)
        self.bg_board_gray_index.build(bg_board_gray_entries)
        self.bg_hand_index.build(bg_hand_entries)
        self.bg_hero_index.build(bg_hero_entries)
        self.bg_lb_hero_index.build(bg_lb_entries)
        self.bg_hp_index.build(bg_hp_entries)
        self.cons_board_index.build(cons_board_entries)
        self.cons_hand_index.build(cons_hand_entries)
        self.cons_hp_index.build(cons_hp_entries)
        self.cons_hero_index.build(cons_hero_entries)

        if bg_board_entries:
            self.bg_board_index.save_npz(self.bg_board_idx_path, use_fp16=True)
        if bg_board_gray_entries:
            self.bg_board_gray_index.save_npz(self.bg_board_gray_idx_path, use_fp16=True)
        if bg_hand_entries:
            self.bg_hand_index.save_npz(self.bg_hand_idx_path, use_fp16=True)
        if bg_hero_entries:
            self.bg_hero_index.save_npz(self.bg_hero_idx_path, use_fp16=True)
        if bg_lb_entries:
            self.bg_lb_hero_index.save_npz(self.bg_lb_hero_idx_path, use_fp16=True)
        if lb_thumb_imgs:
            np.savez_compressed(
                self.bg_lb_thumbs_path,
                keys=np.array(lb_thumb_keys, dtype=str),
                imgs=np.stack(lb_thumb_imgs, axis=0).astype(np.uint8),
            )
        if bg_hp_entries:
            self.bg_hp_index.save_npz(self.root / "bg_hp_index.npz", use_fp16=True)
        if cons_board_entries:
            self.cons_board_index.save_npz(self.cons_board_idx_path, use_fp16=True)
        if cons_hand_entries:
            self.cons_hand_index.save_npz(self.cons_hand_idx_path, use_fp16=True)
        if cons_hp_entries:
            self.cons_hp_index.save_npz(self.cons_hp_idx_path, use_fp16=True)
        if cons_hero_entries:
            self.cons_hero_index.save_npz(self.cons_hero_idx_path, use_fp16=True)

    def check_for_updates(self) -> tuple[bool, str, bool]:
        try:
            with httpx.Client(timeout=10.0, follow_redirects=False) as client:
                r = client.get("https://api.hearthstonejson.com/v1/latest/")
                loc = r.headers.get("location", "")
            m = re.search(r"/v1/(\d+)/", loc)
            ver = m.group(1) if m else ""
            if ver and ver != self.version:
                return True, f"炉石传说检测到新卡池版本 {ver}（本地 {self.version or '无'}）", False
            return False, "", False
        except Exception:
            return False, "", False

    def sync_from_official(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force_icons: bool = False,
    ) -> tuple[bool, str]:
        self.root.mkdir(parents=True, exist_ok=True)
        self.art_dir.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": "Mozilla/5.0"}

        try:
            if progress_cb:
                progress_cb(5, 100, "正在拉取炉石传说官方简体中文卡池（酒馆战棋 + 传统模式）...")
            with httpx.Client(headers=headers, timeout=35.0, follow_redirects=True) as client:
                r = client.get(HS_CARDS_URL)
                r.raise_for_status()
                ver_m = re.search(r"/v1/(\d+)/", str(r.url))
                ver = ver_m.group(1) if ver_m else "latest"
                all_cards: list[dict[str, Any]] = r.json()

            by_dbf: dict[int, dict[str, Any]] = {}
            by_id: dict[str, dict[str, Any]] = {}
            for c in all_cards:
                if c.get("dbfId"):
                    by_dbf[int(c["dbfId"])] = c
                if c.get("id"):
                    by_id[str(c["id"])] = c

            # 1. Battlegrounds Heroes + Hero Skins + Hero Powers
            bg_heroes_out: list[dict[str, Any]] = []
            bg_skins_out: list[dict[str, Any]] = []
            bg_hp_out: list[dict[str, Any]] = []
            seen_bg_hp: set[str] = set()
            bg_hero_dbf_to_cid: dict[int, str] = {}
            art_ids_to_dl: set[str] = set()

            for c in all_cards:
                if c.get("battlegroundsHero") and c.get("type") == "HERO" and c.get("name"):
                    cid = str(c["id"])
                    if c.get("dbfId"):
                        bg_hero_dbf_to_cid[int(c["dbfId"])] = cid
                    hp_c: Optional[dict[str, Any]] = None
                    # First use official heroPowerDbfId link (100% accurate!), then ID heuristics
                    hp_dbf = c.get("heroPowerDbfId")
                    if hp_dbf and int(hp_dbf) in by_dbf:
                        hp_c = by_dbf[int(hp_dbf)]
                    if hp_c is None:
                        for cand_id in (f"{cid}p", f"{cid}_HP", cid.replace("HERO_", "HP_")):
                            if cand_id in by_id and by_id[cand_id].get("type") == "HERO_POWER":
                                hp_c = by_id[cand_id]
                                break
                    entry: dict[str, Any] = {
                        "id": cid,
                        "name": _clean_hs_text(c.get("name", "")),
                        "armor": int(c.get("armor", 0) or 0),
                    }
                    art_ids_to_dl.add(cid)
                    if hp_c:
                        hpid = str(hp_c["id"])
                        entry["hp_id"] = hpid
                        entry["hp_name"] = _clean_hs_text(hp_c.get("name", ""))
                        entry["hp_desc"] = _clean_hs_text(hp_c.get("text", ""))
                        hp_cost = hp_c.get("cost")
                        entry["hp_cost"] = f"{hp_cost} 铸币" if hp_cost is not None else "被动"
                        seen_bg_hp.add(hpid)
                        art_ids_to_dl.add(hpid)
                    bg_heroes_out.append(entry)

            # Collect all ~680 Battlegrounds Hero Skins + transformed Hero forms (Azshara / Aranna Unleashed!)
            # mapped directly to their base Hero!
            transformed_parent_map = {
                "BG22_HERO_007t": "BG22_HERO_007",
                "TB_BaconShop_HERO_59t": "TB_BaconShop_HERO_59",
            }
            for c in all_cards:
                if c.get("type") != "HERO" or c.get("battlegroundsHero"):
                    continue
                sk_id = str(c.get("id", ""))
                p_dbf = c.get("battlegroundsSkinParentId")
                parent_cid = bg_hero_dbf_to_cid.get(int(p_dbf)) if p_dbf else None
                if not parent_cid and sk_id in transformed_parent_map:
                    cand_t = transformed_parent_map[sk_id]
                    if cand_t in by_id and by_id[cand_t].get("battlegroundsHero"):
                        parent_cid = cand_t
                if not parent_cid and "_HERO_" in sk_id and "_SKIN_" in sk_id:
                    cand_p = sk_id.split("_SKIN_")[0]
                    if cand_p in transformed_parent_map:
                        cand_p = transformed_parent_map[cand_p]
                    if cand_p in by_id and by_id[cand_p].get("battlegroundsHero"):
                        parent_cid = cand_p
                if sk_id and parent_cid:
                    bg_skins_out.append({"id": sk_id, "parent_id": parent_cid})
                    art_ids_to_dl.add(sk_id)

            for c in all_cards:
                if c.get("set") == "BATTLEGROUNDS" and c.get("type") == "HERO_POWER" and c.get("name") and c.get("text"):
                    cid = str(c["id"])
                    if cid in seen_bg_hp:
                        continue
                    seen_bg_hp.add(cid)
                    hp_cost = c.get("cost")
                    bg_hp_out.append(
                        {
                            "id": cid,
                            "name": _clean_hs_text(c.get("name", "")),
                            "description": _clean_hs_text(c.get("text", "")),
                            "cost_str": f"{hp_cost} 铸币" if hp_cost is not None else "被动",
                        }
                    )
                    art_ids_to_dl.add(cid)

            # 2. Battlegrounds Minions (Active Pool + Buddies + Returning) + Tavern Spells + Trinkets + Quests
            bg_cards_out: list[dict[str, Any]] = []
            seen_bg_names: dict[str, int] = {}
            for c in all_cards:
                ctype = str(c.get("type", ""))
                cid = str(c.get("id", ""))
                nm = _clean_hs_text(c.get("name", ""))
                if not cid or not nm or cid.endswith("_G"):
                    continue
                is_bg_minion = bool(c.get("techLevel")) and ctype == "MINION"
                is_bg_spell = bool(c.get("techLevel")) and ctype == "BATTLEGROUND_SPELL"
                is_bg_hand_spell = (c.get("set") == "BATTLEGROUNDS") and (ctype == "SPELL") and bool(c.get("text"))
                is_bg_trinket = ctype == "BATTLEGROUND_TRINKET" and bool(c.get("text"))
                is_bg_quest = ctype == "BATTLEGROUND_QUEST_REWARD" and bool(c.get("text"))
                if not (is_bg_minion or is_bg_spell or is_bg_hand_spell or is_bg_trinket or is_bg_quest):
                    continue

                in_pool = bool(c.get("isBattlegroundsPoolMinion") or c.get("isBattlegroundsPoolSpell"))
                # Prioritize active pool cards over retired duplicates of the same name
                if nm in seen_bg_names:
                    if not in_pool:
                        continue
                    # Replace retired duplicate with active pool version
                    old_i = seen_bg_names[nm]
                    bg_cards_out[old_i] = {}

                tier = int(c.get("techLevel", 0) or 0)
                races = [RACE_ZH.get(r, r) for r in (c.get("races") or ([c["race"]] if c.get("race") else []))]
                race_str = "/".join(races)
                stats: list[str] = []
                if tier > 0:
                    stats.append(f"酒馆 {tier} 星")
                if is_bg_minion:
                    if race_str:
                        stats.append(f"种族：{race_str}")
                    stats.append(f"身材：{c.get('attack', 0)}/{c.get('health', 0)}")
                elif is_bg_spell:
                    stats.append(f"铸币：{c.get('cost', 0)}")
                elif is_bg_hand_spell:
                    stats.append("手牌法术")
                elif is_bg_trinket:
                    stats.append(f"铸币：{c.get('cost', 0)}")
                    stats.append("酒馆饰品")
                elif is_bg_quest:
                    stats.append("任务奖励")

                desc = _clean_hs_text(c.get("text", ""))
                # Attach Golden Triple effect if linked!
                prem_dbf = c.get("battlegroundsPremiumDbfId")
                if prem_dbf and int(prem_dbf) in by_dbf:
                    g_desc = _clean_hs_text(by_dbf[int(prem_dbf)].get("text", ""))
                    if g_desc and g_desc != desc:
                        desc = f"{desc}\n\n【三连金色效果】\n{g_desc}" if desc else f"【三连金色效果】\n{g_desc}"
                if not desc:
                    desc = f"{race_str or TYPE_ZH.get(ctype, '酒馆战棋')}随从"

                sub = f"酒馆战棋 · {TYPE_ZH.get(ctype, '随从')}"
                if tier > 0:
                    sub = f"酒馆 {tier} 星 · {race_str or TYPE_ZH.get(ctype, '随从')}"

                seen_bg_names[nm] = len(bg_cards_out)
                bg_cards_out.append(
                    {
                        "id": cid,
                        "name": nm,
                        "ctype": ctype,
                        "tier": tier,
                        "in_pool": in_pool,
                        "subtitle": sub,
                        "stats": stats,
                        "description": desc,
                    }
                )
                art_ids_to_dl.add(cid)

            bg_cards_out = [x for x in bg_cards_out if x]

            # 3. Constructed (Standard + Wild + Arena) collectible Minions, Spells, Locations, Weapons + Hero Powers
            cons_cards_out: list[dict[str, Any]] = []
            seen_cons_names: set[str] = set()
            for c in all_cards:
                if not c.get("collectible"):
                    continue
                ctype = str(c.get("type", ""))
                if ctype not in ("MINION", "SPELL", "LOCATION", "WEAPON"):
                    continue
                cid = str(c.get("id", ""))
                nm = _clean_hs_text(c.get("name", ""))
                if not cid or not nm or nm in seen_cons_names:
                    continue
                seen_cons_names.add(nm)
                cls_zh = CLASS_ZH.get(str(c.get("cardClass", "NEUTRAL")), "中立")
                cost = int(c.get("cost", 0) or 0)
                races = [RACE_ZH.get(r, r) for r in (c.get("races") or ([c["race"]] if c.get("race") else []))]
                race_str = "/".join(races)
                stats = [f"法力值：{cost}", f"职业：{cls_zh}"]
                if ctype == "MINION":
                    if race_str:
                        stats.append(f"种族：{race_str}")
                    stats.append(f"身材：{c.get('attack', 0)}/{c.get('health', 0)}")
                elif ctype == "WEAPON":
                    stats.append(f"攻/耐：{c.get('attack', 0)}/{c.get('durability', 0)}")
                elif ctype == "LOCATION":
                    stats.append(f"耐久：{c.get('health', 0)}")

                desc = _clean_hs_text(c.get("text", "")) or f"{cls_zh}{TYPE_ZH.get(ctype, '卡牌')}"
                cons_cards_out.append(
                    {
                        "id": cid,
                        "name": nm,
                        "ctype": ctype,
                        "cost": cost,
                        "subtitle": f"传统模式 · {cls_zh} · {TYPE_ZH.get(ctype, '随从')}",
                        "stats": stats,
                        "description": desc,
                    }
                )
                art_ids_to_dl.add(cid)

            # Constructed basic + Hero-card Hero Powers (ensure all 11 canonical basic class HPs exist first!)
            cons_hp_out: list[dict[str, Any]] = []
            seen_cons_hp_ids: set[str] = set()
            seen_cons_hp: set[tuple[str, str]] = set()
            class_to_basic_hp_cid: dict[str, str] = {}

            for cls_en, basic_cid in BASIC_CLASS_HP_IDS.items():
                bc = by_id.get(basic_cid)
                if bc is None:
                    continue
                nm = _clean_hs_text(bc.get("name", ""))
                desc = _clean_hs_text(bc.get("text", ""))
                cost = bc.get("cost")
                if nm and desc:
                    seen_cons_hp_ids.add(basic_cid)
                    seen_cons_hp.add((nm, desc))
                    class_to_basic_hp_cid[cls_en] = basic_cid
                    cons_hp_out.append(
                        {
                            "id": basic_cid,
                            "name": nm,
                            "card_class": CLASS_ZH.get(cls_en, "中立"),
                            "cost_str": f"{cost} 费" if cost is not None else "被动",
                            "description": desc,
                        }
                    )
                    art_ids_to_dl.add(basic_cid)

            for c in all_cards:
                if c.get("type") != "HERO_POWER" or c.get("set") == "BATTLEGROUNDS":
                    continue
                cid = str(c.get("id", ""))
                if cid in seen_cons_hp_ids:
                    continue
                nm = _clean_hs_text(c.get("name", ""))
                desc = _clean_hs_text(c.get("text", ""))
                if not cid or not nm or not desc:
                    continue
                cset = str(c.get("set", ""))
                if cset in ("MISSIONS", "TB", "CREDITS", "HERO_SKINS"):
                    continue
                cost = c.get("cost")
                if cost is not None and int(cost) > 5:
                    continue
                key_t = (nm, desc)
                if key_t in seen_cons_hp:
                    continue
                seen_cons_hp.add(key_t)
                seen_cons_hp_ids.add(cid)
                cls_zh = CLASS_ZH.get(str(c.get("cardClass", "NEUTRAL")), "中立")
                cons_hp_out.append(
                    {
                        "id": cid,
                        "name": nm,
                        "card_class": cls_zh,
                        "cost_str": f"{cost} 费" if cost is not None else "被动",
                        "description": desc,
                    }
                )
                art_ids_to_dl.add(cid)

            # Constructed Collectible Heroes & Hero Skins (so flipped Hero Powers deduce directly from Hero Portrait!)
            cons_heroes_out: list[dict[str, Any]] = []
            for c in all_cards:
                if c.get("type") != "HERO" or not c.get("collectible") or c.get("battlegroundsHero"):
                    continue
                cls_en = str(c.get("cardClass", "NEUTRAL"))
                if cls_en == "NEUTRAL":
                    continue
                cid = str(c.get("id", ""))
                nm = _clean_hs_text(c.get("name", ""))
                if not cid or not nm:
                    continue
                hp_cid = class_to_basic_hp_cid.get(cls_en, "")
                hp_dbf = c.get("heroPowerDbfId")
                if hp_dbf and int(hp_dbf) in by_dbf:
                    hc_hp = by_dbf[int(hp_dbf)]
                    hc_hp_id = str(hc_hp.get("id", ""))
                    if hc_hp_id:
                        hp_cid = hc_hp_id
                        if hc_hp_id not in seen_cons_hp_ids:
                            seen_cons_hp_ids.add(hc_hp_id)
                            h_cost = hc_hp.get("cost")
                            cons_hp_out.append(
                                {
                                    "id": hc_hp_id,
                                    "name": _clean_hs_text(hc_hp.get("name", "")),
                                    "card_class": CLASS_ZH.get(cls_en, "中立"),
                                    "cost_str": f"{h_cost} 费" if h_cost is not None else "被动",
                                    "description": _clean_hs_text(hc_hp.get("text", "")),
                                }
                            )
                            art_ids_to_dl.add(hc_hp_id)
                cons_heroes_out.append(
                    {
                        "id": cid,
                        "name": nm,
                        "card_class": CLASS_ZH.get(cls_en, "中立"),
                        "health": int(c.get("health", 30) or 30),
                        "armor": int(c.get("armor", 0) or 0),
                        "hp_id": hp_cid,
                    }
                )
                art_ids_to_dl.add(cid)

            # Download all missing 256x256 artwork JPEGs concurrently (fast!)
            dl_list: list[tuple[Path, str]] = []
            for cid in sorted(art_ids_to_dl):
                p = self.art_dir / f"{cid}.jpg"
                if force_icons or not p.exists() or p.stat().st_size < 200:
                    dl_list.append((p, f"{HS_ART_BASE}/{cid}.jpg"))

            if dl_list:
                tot = len(dl_list)
                done = 0

                def _is_placeholder_silhouette(raw_bytes: bytes) -> bool:
                    im = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
                    if im is None or im.shape[0] < 64 or im.shape[1] < 64:
                        return False
                    r64 = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)
                    # Blizzard's generic BG hero placeholder has pitch-black top corners + purple arch rim
                    c_tl = float(r64[:6, :6].mean())
                    c_tr = float(r64[:6, -6:].mean())
                    if c_tl > 12.0 or c_tr > 12.0:
                        return False
                    rim = r64[10:28, 6:14].astype(np.float32)
                    b_m, g_m, r_m = float(rim[:, :, 0].mean()), float(rim[:, :, 1].mean()), float(rim[:, :, 2].mean())
                    return (b_m > 75.0 and r_m > 65.0 and g_m < 45.0 and (b_m - g_m) > 40.0)

                def _fetch_wiki_art(c: httpx.Client, cid_w: str) -> Optional[bytes]:
                    try:
                        rw = c.get(f"https://hearthstone.wiki.gg/images/{cid_w}_art.jpg", timeout=15.0)
                        if rw.status_code != 200 or len(rw.content) < 2000:
                            return None
                        im = cv2.imdecode(np.frombuffer(rw.content, np.uint8), cv2.IMREAD_COLOR)
                        if im is None or im.shape[0] < 64 or im.shape[1] < 64:
                            return None
                        # Trim solid near-white outer padding strips if present
                        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                        cols = np.where(gray.mean(axis=0) < 245.0)[0]
                        rows = np.where(gray.mean(axis=1) < 245.0)[0]
                        if len(cols) >= 64 and len(rows) >= 64:
                            im = im[int(rows[0]) : int(rows[-1]) + 1, int(cols[0]) : int(cols[-1]) + 1]
                        ih, iw = im.shape[:2]
                        s = min(ih, iw)
                        y0, x0 = (ih - s) // 2, (iw - s) // 2
                        sq = cv2.resize(im[y0 : y0 + s, x0 : x0 + s], (256, 256), interpolation=cv2.INTER_AREA)
                        ok_e, enc = cv2.imencode(".jpg", sq, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                        return enc.tobytes() if ok_e else None
                    except Exception:
                        return None

                def _dl(kv: tuple[Path, str]) -> bool:
                    target, url = kv
                    cid_dl = target.stem
                    with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as c:
                        for _ in range(2):
                            try:
                                r = c.get(url)
                                if r.status_code == 200 and len(r.content) > 200:
                                    data_bytes = r.content
                                    if "_SKIN_" in cid_dl and _is_placeholder_silhouette(data_bytes):
                                        alt = _fetch_wiki_art(c, cid_dl)
                                        if alt is not None:
                                            data_bytes = alt
                                    target.write_bytes(data_bytes)
                                    return True
                                return False
                            except Exception:
                                continue
                    return False

                with ThreadPoolExecutor(max_workers=40) as pool:
                    futs = [pool.submit(_dl, kv) for kv in dl_list]
                    for fut in as_completed(futs):
                        done += 1
                        if progress_cb and (done % 150 == 0 or done == tot):
                            progress_cb(
                                15 + int(70 * done / tot),
                                100,
                                f"下载炉石卡牌原画 ({done}/{tot})...",
                            )

            self.bg_cards_path.write_text(
                json.dumps(
                    {"heroes": bg_heroes_out, "hero_skins": bg_skins_out, "hero_powers": bg_hp_out, "cards": bg_cards_out},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            self.cons_cards_path.write_text(
                json.dumps(
                    {"heroes": cons_heroes_out, "hero_powers": cons_hp_out, "cards": cons_cards_out},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            self.version = ver
            self.meta_path.write_text(json.dumps({"version": ver}, ensure_ascii=False, indent=2), encoding="utf-8")

            if progress_cb:
                progress_cb(88, 100, "正在构建炉石酒馆战棋与传统模式原画索引...")
            self.load()
            self._rebuild_indices()
            msg = (
                f"炉石传说同步完成（v{ver}，战棋 {len(self.bg_cards_by_cid)} 卡/{len(self.heroes)} 英雄，"
                f"传统 {len(self.cons_cards_by_cid)} 卡）"
            )
            if progress_cb:
                progress_cb(100, 100, msg)
            return True, msg
        except Exception as exc:
            return False, f"炉石传说数据同步失败: {exc}"
