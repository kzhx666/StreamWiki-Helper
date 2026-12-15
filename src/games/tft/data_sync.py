"""Official Tencent TFT / JCC (云顶之弈 & 金铲铲之战) live data sync & visual indices.

Uses official Tencent TFT CDN (`game.gtimg.cn/images/lol/act/img/tft/js/`):
- Always tracks the live season/patch (`version`, `season`, currently 2026.S19)
- Downloads all official Chinese champions (with 1/2/3-star scaling & skills),
  traits (races + jobs with tier breakpoints & champion rosters), and items (with synthesis recipes)
- Builds 3 fast visual indices shared by BOTH 云顶之弈 (TFT) and 金铲铲之战 (JCC):
  1. `hero_index.npz`: 102 champion 2D portraits (for TFT damage meter + JCC/TFT 5-card shop)
  2. `item_index.npz`: 172 equipment 2D icons (for left item bench & board floating items)
  3. `trait_index.npz`: 49 trait vector silhouettes (24x24 polarity-invariant ZNCC for active & inactive hexagons)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional

import cv2
import httpx
import numpy as np

from src.config import get_game_data_dir
from src.core.models import AbilityInfo, AugmentInfo, HeroInfo, ItemInfo, SpecialValue, TraitInfo
from src.core.vision import (
    FeatureIndex,
    compute_item_zncc_descriptor,
    load_image_unicode,
)

TFT_BASE = "https://game.gtimg.cn/images/lol/act/img/tft"
CHESS_URL = f"{TFT_BASE}/js/chess.js"
RACE_URL = f"{TFT_BASE}/js/race.js"
JOB_URL = f"{TFT_BASE}/js/job.js"
EQUIP_URL = f"{TFT_BASE}/js/equip.js"
HEX_URL = f"{TFT_BASE}/js/hex.js"
CHAMP_IMG_URL = f"{TFT_BASE}/champions/{{name}}"

HEX_TIER_LABELS = {
    "1": "白银",
    "2": "黄金",
    "3": "棱彩",
}

EQUIP_TYPE_LABELS = {
    "1": "基础散件",
    "2": "标准成装",
    "3": "光明装备",
    "4": "赛季特殊",
    "5": "羁绊纹章",
    "6": "奥恩神器",
    "9": "辅助 / 消耗品",
}

SCALE_TOKEN_MAP = {
    "%i:scaleAD%": "攻击力",
    "%i:scaleAP%": "法强",
    "%i:scaleHealth%": "生命值",
    "%i:scaleArmor%": "护甲",
    "%i:scaleMR%": "魔抗",
    "%i:scaleAS%": "攻速",
    "%i:scaleCrit%": "暴击率",
    "%i:scaleSV%": "全能吸血",
    "%i:scaleDR%": "伤害减免",
    "%i:scaleDA%": "伤害增幅",
    "%i:scaleMana%": "法力值",
    "%i:scaleRange%": "攻击距离",
    "%i:scaleLevel%": "等级",
    "%i:scaleShield%": "护盾",
    "%i:set19Gold%": "金币",
    "%i:gold%": "金币",
    "%i:star%": "★",
}


def clean_tft_text(raw: str) -> str:
    if not raw:
        return ""
    s = html.unescape(str(raw))
    for tok, zh in SCALE_TOKEN_MAP.items():
        s = s.replace(tok, zh)
    s = re.sub(r"%i:[A-Za-z0-9_]+%", "", s)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"</row>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(str(val).split("/")[0].strip()))
    except Exception:
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(str(val).split("/")[0].strip())
    except Exception:
        return default


def compute_tft_portrait_zncc(img_bgr: np.ndarray, size: int = 32) -> np.ndarray:
    """Normalized RGB-ZNCC descriptor for TFT/JCC 2D champion portraits (32x32 -> 3072-D)."""
    h, w = img_bgr.shape[:2]
    m = max(0, int(min(h, w) * 0.05))
    inner = img_bgr[m : max(m + 4, h - m), m : max(m + 4, w - m)]
    resized = cv2.resize(inner, (size, size), interpolation=cv2.INTER_AREA)
    vec = resized.astype(np.float32).ravel()
    vec -= vec.mean()
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-6 else np.zeros_like(vec)


def compute_trait_silhouette_zncc(mask_or_gray: np.ndarray, size: int = 24) -> np.ndarray:
    """24x24 zero-mean unit-norm silhouette descriptor strictly INSIDE the hex badge (r=0.36*size)."""
    resized = cv2.resize(mask_or_gray.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    circ = ((xx - c) ** 2 + (yy - c) ** 2) <= ((size * 0.36) ** 2)
    vec = resized[circ].ravel()
    vec -= vec.mean()
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-6 else np.zeros_like(vec)


def compute_tft_damage_avatar_zncc(img_bgr: np.ndarray, size: int = 24) -> np.ndarray:
    """Border- & star-trimmed RGB-ZNCC descriptor for TFT right-side damage meter avatars (trims bottom 24% stars!)."""
    h, w = img_bgr.shape[:2]
    inn = img_bgr[int(h * 0.10) : max(4, int(h * 0.76)), int(w * 0.10) : max(4, int(w * 0.90))]
    resized = cv2.resize(inn, (size, size), interpolation=cv2.INTER_AREA)
    vec = resized.astype(np.float32).ravel()
    vec -= vec.mean()
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-6 else np.zeros_like(vec)


_NOBADGE_MASK = np.ones((24, 24), dtype=bool)
_NOBADGE_MASK[:9, :10] = False  # Masks top-left stack badge ('6'/'3') in TFT/JCC item bench!
_NOBADGE_MASK[:2, :] = False
_NOBADGE_MASK[-2:, :] = False
_NOBADGE_MASK[:, :2] = False
_NOBADGE_MASK[:, -2:] = False


def compute_tft_nobadge_item_zncc(img_bgr: np.ndarray) -> np.ndarray:
    """Stack-badge-immune RGB-ZNCC descriptor for TFT/JCC items (excludes top-left '6'/'3' counter!)."""
    resized = cv2.resize(img_bgr, (24, 24), interpolation=cv2.INTER_AREA)
    vec = resized.astype(np.float32)[_NOBADGE_MASK].ravel()
    vec -= vec.mean()
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-6 else np.zeros_like(vec)


def compute_tft_hex_zncc(img_bgr: np.ndarray, size: int = 24) -> np.ndarray:
    """24x24 Tight-Cropped Foreground Glyph Luminance (0.65) + Sobel Gradient (0.35) ZNCC for TFT/JCC Hex Augments.

    Symmetrically tight-crops the bright foreground glyph strokes on BOTH live black-square queries and
    alpha>=185 halo-stripped official PNG templates -> 100% immune to Tencent/QQ PNG outer glow halos,
    padding/scale mismatch, and bright arena rim bleed!
    """
    if img_bgr.ndim == 3 and img_bgr.shape[2] == 4:
        al = img_bgr[:, :, 3].astype(np.float32)
        g = cv2.cvtColor(img_bgr[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        mask = al >= 185.0
        if int(mask.sum()) < 32:
            mask = al >= 110.0
        clean = np.where(mask, g * (al / 255.0), 0.0)
        cmax = float(clean.max())
        nz = np.where(mask)
        if len(nz[0]) >= 16 and cmax > 1.0:
            y1, y2, x1, x2 = int(nz[0].min()), int(nz[0].max()) + 1, int(nz[1].min()), int(nz[1].max()) + 1
            crop = clean[y1:y2, x1:x2] * (255.0 / cmax)
            side = max(y2 - y1, x2 - x1)
            pad_p = max(2, int(round(side * 0.07)))
            c_sz = side + 2 * pad_p
            sq = np.zeros((c_sz, c_sz), dtype=np.float32)
            sq[
                (c_sz - (y2 - y1)) // 2 : (c_sz - (y2 - y1)) // 2 + (y2 - y1),
                (c_sz - (x2 - x1)) // 2 : (c_sz - (x2 - x1)) // 2 + (x2 - x1),
            ] = crop
            r = cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)
        else:
            r = cv2.resize(clean, (size, size), interpolation=cv2.INTER_AREA)
    elif img_bgr.ndim == 3:
        h_h, w_h = img_bgr.shape[:2]
        m_h = max(1, int(round(min(h_h, w_h) * 0.07))) if min(h_h, w_h) >= 18 else 0
        inn = img_bgr[m_h : max(m_h + 6, h_h - m_h), m_h : max(m_h + 6, w_h - m_h)] if m_h > 0 else img_bgr
        small = cv2.resize(inn, (64, 64), interpolation=cv2.INTER_CUBIC)
        vmax = small.max(axis=2).astype(np.float32)
        bg = min(52.0, float(np.percentile(vmax, 28)))
        clean = np.clip(vmax - bg - 8.0, 0.0, 255.0)
        cmax = float(clean.max())
        if cmax >= 24.0:
            fg = clean >= max(28.0, cmax * 0.28)
            ys, xs = np.where(fg)
            if len(ys) >= 12:
                y1, y2, x1, x2 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                sub = clean[y1:y2, x1:x2] * (255.0 / cmax)
                side = max(y2 - y1, x2 - x1)
                pad_p = max(2, int(round(side * 0.07)))
                c_sz = side + 2 * pad_p
                sq = np.zeros((c_sz, c_sz), dtype=np.float32)
                sq[
                    (c_sz - (y2 - y1)) // 2 : (c_sz - (y2 - y1)) // 2 + (y2 - y1),
                    (c_sz - (x2 - x1)) // 2 : (c_sz - (x2 - x1)) // 2 + (x2 - x1),
                ] = sub
                r = cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)
            else:
                r = cv2.resize(clean, (size, size), interpolation=cv2.INTER_AREA)
        else:
            r = cv2.resize(clean, (size, size), interpolation=cv2.INTER_AREA)
    else:
        r = cv2.resize(img_bgr.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)

    lv = r.ravel().copy()
    lv -= lv.mean()
    ln = float(np.linalg.norm(lv))
    lv = lv / ln if ln > 1e-6 else np.zeros_like(lv)

    gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3)
    gv = np.concatenate([gx.ravel(), gy.ravel()])
    gv -= gv.mean()
    gn = float(np.linalg.norm(gv))
    gv = gv / gn if gn > 1e-6 else np.zeros_like(gv)

    vec = np.concatenate([0.65 * lv, 0.35 * gv])
    vn = float(np.linalg.norm(vec))
    return vec / vn if vn > 1e-6 else np.zeros_like(vec)


def _render_hex_template_scales(icon_path: Path, size: int = 24) -> list[np.ndarray]:
    """Render official Hex Augment PNG using alpha>=185 pure foreground glyph (eliminating semi-transparent
    Tencent/QQ outer glow halos) at 3 tight fill ratios (0.82 / 0.88 / 0.94) for crisp stroke ZNCC!
    """
    if not icon_path.exists():
        return []
    try:
        raw = cv2.imdecode(np.fromfile(str(icon_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        return []
    if raw is None or raw.size == 0:
        return []

    if raw.ndim == 3 and raw.shape[2] == 4:
        al = raw[:, :, 3].astype(np.float32)
        g = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        fg_mask = al >= 185.0
        if int(fg_mask.sum()) < 32:
            fg_mask = al >= 110.0
        gray = np.where(fg_mask, g * (al / 255.0), 0.0)
    elif raw.ndim == 3:
        raw_g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = min(50.0, float(np.percentile(raw_g, 20)))
        gray = np.clip(raw_g - bg, 0.0, 255.0)
        fg_mask = gray > 28.0
    else:
        gray = raw.astype(np.float32)
        fg_mask = gray > 28.0

    nz = np.where(fg_mask)
    if len(nz[0]) < 16:
        return [compute_tft_hex_zncc(gray, size=size)]

    y1, y2 = int(nz[0].min()), int(nz[0].max()) + 1
    x1, x2 = int(nz[1].min()), int(nz[1].max()) + 1
    crop = gray[y1:y2, x1:x2]
    cmax = float(crop.max())
    if cmax > 1.0:
        crop = crop * (255.0 / cmax)
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    sq = np.zeros((side, side), dtype=np.float32)
    oy, ox = (side - ch) // 2, (side - cw) // 2
    sq[oy : oy + ch, ox : ox + cw] = crop
    vecs: list[np.ndarray] = []
    for fill in (0.82, 0.88, 0.94):
        canvas = np.zeros((size, size), dtype=np.float32)
        d = max(12, int(round(size * fill)))
        small = cv2.resize(sq, (d, d), interpolation=cv2.INTER_AREA)
        off = (size - d) // 2
        canvas[off : off + d, off : off + d] = small
        vecs.append(compute_tft_hex_zncc(canvas, size=size))
    return vecs


def _render_trait_template_scales(icon_path: Path, size: int = 24) -> list[np.ndarray]:
    """Render alpha silhouette of an official trait PNG at 3 inner fill ratios matching JCC/TFT hex badges."""
    try:
        raw = cv2.imdecode(np.fromfile(str(icon_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        return []
    if raw is None or raw.size == 0:
        return []
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3].astype(np.float32)
    elif raw.ndim == 3:
        alpha = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        alpha = raw.astype(np.float32)

    nz = np.where(alpha > 25)
    if len(nz[0]) < 8:
        return []
    y1, y2 = int(nz[0].min()), int(nz[0].max()) + 1
    x1, x2 = int(nz[1].min()), int(nz[1].max()) + 1
    cropped = alpha[y1:y2, x1:x2]
    ch, cw = cropped.shape[:2]
    side = max(ch, cw)
    sq = np.zeros((side, side), dtype=np.float32)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    sq[oy : oy + ch, ox : ox + cw] = cropped

    vecs: list[np.ndarray] = []
    # Inner-hex fill ratios calibrated directly on live JCC & TFT hex trait badges
    for fill in (0.50, 0.58, 0.66):
        canvas = np.zeros((size, size), dtype=np.float32)
        d = max(8, int(round(size * fill)))
        small = cv2.resize(sq, (d, d), interpolation=cv2.INTER_AREA)
        off = (size - d) // 2
        canvas[off : off + d, off : off + d] = small
        vecs.append(compute_trait_silhouette_zncc(canvas, size=size))
    return vecs


def compute_tft_color_signature(img_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Compact foreground-weighted Hue-Sat + Lab chromaticity signature for live 3D champion hover."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    if mask is None:
        m = ((hsv[:, :, 1] >= 30) & (hsv[:, :, 2] >= 35)).astype(np.uint8) * 255
    else:
        m = mask.astype(np.uint8)
        if m.max() <= 1:
            m = m * 255
    if int((m > 0).sum()) < 16:
        m = np.full(img_bgr.shape[:2], 255, dtype=np.uint8)
    # 18 hue bins x 4 sat bins = 72-D hue-sat distribution
    hs = cv2.calcHist([hsv], [0, 1], m, [18, 4], [0, 180, 0, 256]).ravel().astype(np.float32)
    hs_n = float(np.linalg.norm(hs))
    if hs_n > 1e-6:
        hs /= hs_n
    # Add 16-bin Lab (a, b) chromaticity for perceptual color similarity (e.g. pink Ahri vs green Zac vs blue Mundo)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    ab = cv2.calcHist([lab], [1, 2], m, [6, 6], [48, 208, 48, 208]).ravel().astype(np.float32)
    ab_n = float(np.linalg.norm(ab))
    if ab_n > 1e-6:
        ab /= ab_n
    vec = np.concatenate([hs * 0.65, ab * 0.75])
    vn = float(np.linalg.norm(vec))
    return vec / vn if vn > 1e-6 else np.zeros_like(vec)


class TftDataStore:
    """Shared local database, icon cache, and visual indices for BOTH 云顶之弈 (TFT) & 金铲铲之战 (JCC)."""

    _shared_instance: Optional["TftDataStore"] = None

    @classmethod
    def get_shared(cls) -> "TftDataStore":
        if cls._shared_instance is None:
            cls._shared_instance = cls()
        return cls._shared_instance

    def __init__(self) -> None:
        self.root = get_game_data_dir("tft")
        self.icons_dir = self.root / "icons"
        for sub in ("champions", "skills", "traits", "items", "hex"):
            (self.icons_dir / sub).mkdir(parents=True, exist_ok=True)

        self.db_json_path = self.root / "tft_db_zh.json"
        self.sync_meta_path = self.root / "sync_meta.json"
        self.hero_index_path = self.root / "hero_index.npz"
        self.item_index_path = self.root / "item_index.npz"
        self.trait_index_path = self.root / "trait_index.npz"
        self.hex_index_path = self.root / "hex_index.npz"

        self.version: str = ""
        self.season: str = ""
        self.heroes: dict[int, HeroInfo] = {}
        self.hero_costs: dict[int, int] = {}
        self.hero_trait_names: dict[int, list[str]] = {}
        self.hero_life_data: dict[int, str] = {}
        self.hero_attack_data: dict[int, str] = {}
        self.items_by_short: dict[str, ItemInfo] = {}
        self.item_type_by_short: dict[str, str] = {}
        self.item_formula_by_short: dict[str, list[str]] = {}
        self.traits_by_id: dict[str, TraitInfo] = {}
        self.traits_by_name: dict[str, TraitInfo] = {}
        self.augments_by_id: dict[str, AugmentInfo] = {}

        self.hero_index = FeatureIndex()
        self.item_index = FeatureIndex()
        self.trait_index = FeatureIndex()
        self.hex_index = FeatureIndex()
        # Extra wide-shop portrait descriptors (cropped upper/right face region for TFT PC shop cards)
        self.shop_hero_index = FeatureIndex()
        # Border- & star-trimmed 24x24 portrait index for TFT right-side damage meter avatars!
        self.dmg_hero_index = FeatureIndex()
        # Stack-badge-immune item index (masks top-left 35%x35% where stack count '6'/'3' sits!)
        self.item_nobadge_index = FeatureIndex()
        # Foreground color-palette signatures for live on-hover 3D board/bench champion matching
        self.hero_color_sigs: dict[int, np.ndarray] = {}

    def is_ready(self) -> bool:
        return (
            self.db_json_path.exists()
            and self.hero_index_path.exists()
            and self.item_index_path.exists()
            and self.trait_index_path.exists()
            and len(self.heroes) > 0
        )

    def get_sync_meta(self) -> dict[str, Any]:
        if not self.sync_meta_path.exists():
            return {}
        try:
            d = json.loads(self.sync_meta_path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def _save_sync_meta(self) -> None:
        meta = {
            "version": self.version,
            "season": self.season,
            "hero_count": len(self.heroes),
            "trait_count": len(self.traits_by_id),
            "item_count": len(self.items_by_short),
            "last_synced_ts": int(time.time()),
        }
        try:
            self.sync_meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def check_for_updates(self, max_age_days: float = 5.0) -> tuple[bool, str, bool]:
        """Fast (<1s) official Tencent TFT/JCC season & patch check."""
        meta = self.get_sync_meta()
        saved_ver = str(meta.get("version", ""))
        saved_season = str(meta.get("season", ""))
        last_ts = float(meta.get("last_synced_ts", 0) or 0)
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        try:
            with httpx.Client(headers=headers, timeout=8.0, follow_redirects=True) as client:
                r = client.get(RACE_URL)
                r.raise_for_status()
                d = r.json()
                live_ver = str(d.get("version", ""))
                live_season = str(d.get("season", ""))
        except Exception:
            return False, "", False

        if live_season and saved_season and live_season != saved_season:
            return True, f"检测到云顶之弈新赛季（{saved_season} → {live_season}）", True
        if live_ver and saved_ver and live_ver != saved_ver:
            return True, f"检测到云顶之弈版本更新（{saved_ver} → {live_ver}）", False
        if last_ts > 0 and (time.time() - last_ts) >= max_age_days * 86400.0:
            return True, "例行检查云顶之弈最新棋子、羁绊与装备数据", False
        return False, "", False

    def load(self) -> bool:
        if not self.db_json_path.exists():
            return False
        try:
            db = json.loads(self.db_json_path.read_text(encoding="utf-8"))
            self.version = str(db.get("version", ""))
            self.season = str(db.get("season", ""))
            self._populate_from_db_dict(db)
            h_ok = self.hero_index.load_npz(self.hero_index_path)
            i_ok = self.item_index.load_npz(self.item_index_path)
            t_ok = self.trait_index.load_npz(self.trait_index_path)
            x_ok = (not self.augments_by_id) or self.hex_index.load_npz(self.hex_index_path)
            # Check trait descriptor dim (240-D hex silhouette) & hex descriptor dim (1728-D)
            t_dim_ok = self.trait_index.matrix is not None and self.trait_index.matrix.shape[1] == 240
            h_dim_ok = (not self.augments_by_id) or (
                self.hex_index.matrix is not None and self.hex_index.matrix.shape[1] == 1728
            )
            if not (h_ok and i_ok and t_ok and x_ok and t_dim_ok and h_dim_ok):
                self.rebuild_indices()
            else:
                shop_p = self.root / "shop_hero_index.npz"
                dmg_p = self.root / "dmg_hero_index.npz"
                nb_p = self.root / "item_nobadge_index.npz"
                if not (self.shop_hero_index.load_npz(shop_p) and self.dmg_hero_index.load_npz(dmg_p)):
                    self._build_shop_hero_index()
                if not self.item_nobadge_index.load_npz(nb_p):
                    self._build_nobadge_item_index()
            return len(self.heroes) > 0
        except Exception:
            return False

    def _populate_from_db_dict(self, db: dict[str, Any]) -> None:
        self.heroes.clear()
        self.hero_costs.clear()
        self.hero_trait_names.clear()
        self.hero_life_data.clear()
        self.hero_attack_data.clear()
        self.items_by_short.clear()
        self.item_type_by_short.clear()
        self.item_formula_by_short.clear()
        self.traits_by_id.clear()
        self.traits_by_name.clear()
        self.augments_by_id.clear()

        for ad in db.get("augments", []):
            aid = str(ad["id"])
            self.augments_by_id[aid] = AugmentInfo(
                id=aid,
                name=str(ad["name"]),
                tier=str(ad.get("tier", "黄金")),
                description=str(ad.get("description", "")),
                icon_path=str(self.icons_dir / "hex" / f"{aid}.png"),
            )

        for td in db.get("traits", []):
            tr = TraitInfo(
                id=str(td["id"]),
                internal_name=str(td.get("internal_name", td["id"])),
                name=str(td["name"]),
                kind=str(td.get("kind", "羁绊")),
                description=str(td.get("description", "")),
                levels=[(str(k), str(v)) for k, v in td.get("levels", [])],
                icon_path=str(self.icons_dir / "traits" / f"{td['id']}.png"),
                champions=list(td.get("champions", [])),
            )
            self.traits_by_id[tr.id] = tr
            self.traits_by_name[tr.name] = tr

        for idict in db.get("items", []):
            sn = str(idict["short_name"])
            it = ItemInfo(
                id=int(idict["id"]),
                internal_name=str(idict.get("internal_name", sn)),
                short_name=sn,
                name=str(idict["name"]),
                english_name=str(idict.get("english_name", "")),
                cost=int(idict.get("cost", 0)),
                neutral_tier=-1,
                description=str(idict.get("description", "")),
                lore=str(idict.get("lore", "")),
                notes=list(idict.get("notes", [])),
                stats=list(idict.get("stats", [])),
                icon_path=str(self.icons_dir / "items" / f"{sn}.png"),
            )
            self.items_by_short[sn] = it
            self.item_type_by_short[sn] = str(idict.get("equip_type", ""))
            self.item_formula_by_short[sn] = list(idict.get("formula_names", []))

        for hd in db.get("heroes", []):
            hid = int(hd["id"])
            short = str(hd["short_name"])
            cost = int(hd.get("cost", 1))
            t_names = list(hd.get("trait_names", []))
            role = str(hd.get("role", ""))
            life_data = str(hd.get("life_data", ""))
            atk_data = str(hd.get("attack_data", ""))
            ab_d = hd.get("ability") or {}
            specials = [
                SpecialValue(label=str(sv["label"]), values=str(sv["values"]))
                for sv in ab_d.get("special_values", [])
            ]
            ab = AbilityInfo(
                id=hid,
                internal_name=f"{short}_skill",
                name=str(ab_d.get("name", "技能")),
                hero_id=hid,
                hero_name=str(hd["name"]),
                description=str(ab_d.get("description", "")),
                mana_costs=str(ab_d.get("mana", "")),
                damage_type=str(ab_d.get("skill_type", "主动")),
                special_values=specials,
                icon_path=str(self.icons_dir / "skills" / f"{short}.png"),
            )
            p_path = str(self.icons_dir / "champions" / f"{short}.png")
            hero = HeroInfo(
                id=hid,
                internal_name=str(hd.get("internal_name", short)),
                short_name=short,
                name=str(hd["name"]),
                english_name=str(hd.get("english_name", short)),
                primary_attr=f"{cost}费 · {' / '.join(t_names)}" if t_names else f"{cost}费",
                attack_type=f"{role} · 射程{hd.get('attack_range', 1)}格" if role else f"射程{hd.get('attack_range', 1)}格",
                base_health=int(hd.get("life", 0)),
                base_mana=int(hd.get("magic", 0)),
                damage_min=int(hd.get("attack", 0)),
                damage_max=int(hd.get("attack", 0)),
                armor=float(hd.get("armor", 0)),
                move_speed=int(hd.get("spell_block", 0)),  # stores Magic Resist for TFT tooltip display
                attack_range=int(hd.get("attack_range", 1)),
                str_gain=float(hd.get("attack_speed", 0.7)),  # stores Attack Speed for TFT tooltip display
                agi_base=int(hd.get("start_magic", 0)),  # stores Starting Mana
                portrait_path=p_path,
                icon_path=p_path,
                abilities=[ab],
            )
            self.heroes[hid] = hero
            self.hero_costs[hid] = cost
            self.hero_trait_names[hid] = t_names
            self.hero_life_data[hid] = life_data
            self.hero_attack_data[hid] = atk_data

    def _build_shop_hero_index(self) -> None:
        """Fast in-memory shop, damage-meter, & 3D color-palette portrait indices (< 50ms)."""
        shop_entries: list[tuple[str, np.ndarray]] = []
        dmg_entries: list[tuple[str, np.ndarray]] = []
        self.hero_color_sigs.clear()
        for hid, h in self.heroes.items():
            img = load_image_unicode(h.portrait_path)
            if img is None:
                continue
            shop_entries.append((str(hid), compute_tft_portrait_zncc(img, size=32)))
            ih, iw = img.shape[:2]
            c1 = img[0 : int(ih * 0.85), int(iw * 0.08) : int(iw * 0.92)]
            if c1.size > 0:
                shop_entries.append((str(hid), compute_tft_portrait_zncc(c1, size=32)))
            dmg_entries.append((str(hid), compute_tft_damage_avatar_zncc(img, size=24)))
            self.hero_color_sigs[hid] = compute_tft_color_signature(img)
        if shop_entries:
            self.shop_hero_index.build(shop_entries)
            try:
                self.shop_hero_index.save_npz(self.root / "shop_hero_index.npz")
            except Exception:
                pass
        if dmg_entries:
            self.dmg_hero_index.build(dmg_entries)
            try:
                self.dmg_hero_index.save_npz(self.root / "dmg_hero_index.npz")
            except Exception:
                pass

    def _build_nobadge_item_index(self) -> None:
        """Fast in-memory item index masking top-left stack badge ('6'/'3') so stacked items match cleanly!"""
        entries: list[tuple[str, np.ndarray]] = []
        for sn, it in self.items_by_short.items():
            img = load_image_unicode(it.icon_path)
            if img is None:
                continue
            entries.append((sn, compute_tft_nobadge_item_zncc(img)))
        if entries:
            self.item_nobadge_index.build(entries)
            try:
                self.item_nobadge_index.save_npz(self.root / "item_nobadge_index.npz")
            except Exception:
                pass

    def rebuild_indices(self, progress_cb: Optional[Callable[[int, int, str], None]] = None) -> None:
        if progress_cb:
            progress_cb(10, 100, "正在构建云顶/金铲铲棋子视觉索引...")
        hero_entries: list[tuple[str, np.ndarray]] = []
        for hid, h in self.heroes.items():
            img = load_image_unicode(h.portrait_path)
            if img is None:
                continue
            hero_entries.append((str(hid), compute_tft_portrait_zncc(img, size=32)))
        self.hero_index.build(hero_entries)
        self.hero_index.save_npz(self.hero_index_path)
        self._build_shop_hero_index()

        if progress_cb:
            progress_cb(45, 100, "正在构建云顶/金铲铲装备视觉索引...")
        item_entries: list[tuple[str, np.ndarray]] = []
        for sn, it in self.items_by_short.items():
            img = load_image_unicode(it.icon_path)
            if img is None:
                continue
            item_entries.append((sn, compute_item_zncc_descriptor(img, inner_crop=0.11)))
        self.item_index.build(item_entries)
        self.item_index.save_npz(self.item_index_path)
        self._build_nobadge_item_index()

        if progress_cb:
            progress_cb(70, 100, "正在构建云顶/金铲铲羁绊徽章视觉索引...")
        trait_entries: list[tuple[str, np.ndarray]] = []
        for tid, tr in self.traits_by_id.items():
            for vec in _render_trait_template_scales(Path(tr.icon_path), size=24):
                trait_entries.append((tid, vec))
        self.trait_index.build(trait_entries)
        self.trait_index.save_npz(self.trait_index_path)

        if progress_cb:
            progress_cb(85, 100, "正在构建海克斯强化符文视觉索引...")
        hex_entries: list[tuple[str, np.ndarray]] = []
        for aid, aug in self.augments_by_id.items():
            for vec in _render_hex_template_scales(Path(aug.icon_path), size=24):
                hex_entries.append((aid, vec))
        if hex_entries:
            self.hex_index.build(hex_entries)
            self.hex_index.save_npz(self.hex_index_path)

        if progress_cb:
            progress_cb(100, 100, "云顶/金铲铲视觉索引构建完成")

    def sync_from_official(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force_icons: bool = False,
    ) -> tuple[bool, str]:
        """Download latest official Chinese TFT/JCC season data + all champion/trait/item icons."""
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        try:
            if progress_cb:
                progress_cb(5, 100, "正在拉取云顶之弈 / 金铲铲最新赛季官方数据...")
            with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
                r_ch = client.get(CHESS_URL)
                r_ch.raise_for_status()
                j_ch = r_ch.json()
                r_ra = client.get(RACE_URL)
                r_ra.raise_for_status()
                j_ra = r_ra.json()
                r_jo = client.get(JOB_URL)
                r_jo.raise_for_status()
                j_jo = r_jo.json()
                r_eq = client.get(EQUIP_URL)
                r_eq.raise_for_status()
                j_eq = r_eq.json()
                raw_hex: list[dict[str, Any]] = []
                try:
                    r_hx = client.get(HEX_URL)
                    if r_hx.status_code == 200:
                        hx_d = r_hx.json().get("data") or []
                        raw_hex = list(hx_d.values()) if isinstance(hx_d, dict) else list(hx_d)
                except Exception:
                    raw_hex = []
        except Exception as exc:
            return False, f"拉取云顶/金铲铲官方数据失败: {exc}"

        version = str(j_ch.get("version") or j_ra.get("version") or "")
        season = str(j_ch.get("season") or j_ra.get("season") or "")
        raw_chess = j_ch.get("data") or []
        raw_races = j_ra.get("data") or []
        raw_jobs = j_jo.get("data") or []
        raw_equips = j_eq.get("data") or []

        dl_tasks: dict[Path, str] = {}

        # 1. Parse traits (races + jobs)
        trait_by_charid: dict[str, dict[str, Any]] = {}
        trait_by_id_map: dict[str, dict[str, Any]] = {}
        traits_out: list[dict[str, Any]] = []

        for kind_lbl, arr in (("特质", raw_races), ("职业", raw_jobs)):
            for row in arr:
                name = clean_tft_text(str(row.get("name", "")))
                if not name:
                    continue
                tid = str(row.get("traitId") or row.get("raceId") or row.get("jobId") or row.get("id") or name)
                char_id = str(row.get("characterid") or tid)
                intro = clean_tft_text(str(row.get("introduce", "")))
                lv_raw = row.get("level") or {}
                levels: list[tuple[str, str]] = []
                if isinstance(lv_raw, dict):
                    for k in sorted(lv_raw.keys(), key=lambda x: _safe_int(x, 99)):
                        v_clean = clean_tft_text(str(lv_raw[k]))
                        if v_clean:
                            levels.append((str(k), v_clean))
                t_obj = {
                    "id": tid,
                    "internal_name": char_id,
                    "name": name,
                    "kind": kind_lbl,
                    "description": intro,
                    "levels": levels,
                    "champions": [],
                }
                traits_out.append(t_obj)
                trait_by_charid[char_id] = t_obj
                trait_by_id_map[tid] = t_obj
                img_url = str(row.get("imagePath") or "")
                if img_url.startswith("http"):
                    tp = self.icons_dir / "traits" / f"{tid}.png"
                    if force_icons or not tp.exists():
                        dl_tasks[tp] = img_url

        # 2. Parse champions & attach to their traits
        heroes_out: list[dict[str, Any]] = []
        seen_hids: set[int] = set()
        for idx, row in enumerate(raw_chess):
            name = clean_tft_text(str(row.get("displayName") or row.get("title") or ""))
            if not name:
                continue
            hid = _safe_int(row.get("chessId") or row.get("TFTID") or (100000 + idx), 100000 + idx)
            if hid in seen_hids:
                hid = 900000 + idx
            seen_hids.add(hid)
            png_name = str(row.get("name") or f"{hid}.png")
            short = Path(png_name).stem or str(hid)
            cost = _safe_int(row.get("price", 1), 1)
            if cost <= 0:
                cost = 1

            # Resolve trait names from raceIds + jobIds + races/jobs fields
            t_names: list[str] = []
            matched_trait_objs: list[dict[str, Any]] = []
            for key_field in ("raceIds", "jobIds"):
                raw_ids = str(row.get(key_field) or "")
                for tok in [x.strip() for x in raw_ids.split(",") if x.strip()]:
                    tobj = trait_by_charid.get(tok) or trait_by_id_map.get(tok)
                    if tobj and tobj["name"] not in t_names:
                        t_names.append(tobj["name"])
                        matched_trait_objs.append(tobj)

            skill_name = clean_tft_text(str(row.get("skillName") or "技能"))
            skill_desc = clean_tft_text(str(row.get("skillDetail") or row.get("skillIntroduce") or ""))
            skill_type = clean_tft_text(str(row.get("skillType") or "主动"))
            life = _safe_int(row.get("life", 0))
            life_data = str(row.get("lifeData") or (str(life) if life else ""))
            magic = _safe_int(row.get("magic", 0))
            start_magic = _safe_int(row.get("startMagic", 0))
            attack = _safe_int(row.get("attack", 0))
            attack_data = str(row.get("attackData") or (str(attack) if attack else ""))
            armor = _safe_float(row.get("armor", 0))
            spell_block = _safe_int(row.get("spellBlock", 0))
            atk_spd = _safe_float(row.get("attackSpeed", 0.7), 0.7)
            atk_rng = _safe_int(row.get("attackRange", 1), 1)
            role = clean_tft_text(str(row.get("chessRole") or ""))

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
                    "internal_name": str(row.get("hero_EN_name") or short),
                    "short_name": short,
                    "name": name,
                    "english_name": str(row.get("hero_EN_name") or short),
                    "cost": cost,
                    "trait_names": t_names,
                    "role": role,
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
                        "skill_type": skill_type,
                        "description": skill_desc,
                        "mana": f"{start_magic}/{magic}" if magic > 0 else "",
                        "special_values": specials,
                    },
                }
            )

            # Attach champion summary to each trait's roster
            champ_summary = {
                "name": name,
                "cost": str(cost),
                "skill": skill_name,
                "role": role,
            }
            for tobj in matched_trait_objs:
                if not any(c["name"] == name for c in tobj["champions"]):
                    tobj["champions"].append(champ_summary)

            cp = self.icons_dir / "champions" / f"{short}.png"
            if force_icons or not cp.exists():
                dl_tasks[cp] = CHAMP_IMG_URL.format(name=png_name)
            sk_url = str(row.get("skillImage") or "")
            if sk_url.startswith("http"):
                sp = self.icons_dir / "skills" / f"{short}.png"
                if force_icons or not sp.exists():
                    dl_tasks[sp] = sk_url

        # Fallback for upgraded unique traits (e.g. 明日新星 / 超级巨星 -> 萨勒芬妮) whose champion lists base trait only
        for tobj in traits_out:
            if not tobj["champions"]:
                intro = tobj.get("description", "")
                for h_d in heroes_out:
                    hname = h_d["name"]
                    if f"【{hname}】" in intro or (h_d["short_name"].replace("da_", "").replace("19", "") in tobj.get("internal_name", "").lower() and len(h_d["short_name"]) >= 6):
                        tobj["champions"].append(
                            {"name": hname, "cost": str(h_d["cost"]), "skill": h_d["ability"]["name"], "role": h_d["role"]}
                        )

        # Sort each trait's champions by cost ascending, then name
        for tobj in traits_out:
            tobj["champions"].sort(key=lambda c: (_safe_int(c.get("cost", 1), 1), c.get("name", "")))

        # 3. Parse equipment & resolve component synthesis formulas!
        equip_name_by_key: dict[str, str] = {}
        for row in raw_equips:
            ename = clean_tft_text(str(row.get("name", "")))
            if not ename:
                continue
            for k in (row.get("equipId"), row.get("TFTID"), row.get("englishName"), row.get("id")):
                if k:
                    equip_name_by_key[str(k).strip()] = ename
            img_p = str(row.get("imagePath") or "")
            if img_p:
                stem = Path(img_p).stem.lower()
                equip_name_by_key[stem] = ename

        # Map component -> list of completed items it builds into
        builds_into: dict[str, list[str]] = {}
        parsed_equips: list[dict[str, Any]] = []
        seen_eids: set[str] = set()
        for idx, row in enumerate(raw_equips):
            ename = clean_tft_text(str(row.get("name", "")))
            if not ename:
                continue
            eid_str = str(row.get("equipId") or row.get("id") or (50000 + idx))
            if eid_str in seen_eids:
                continue
            seen_eids.add(eid_str)
            etype = str(row.get("type") or "")
            type_lbl = EQUIP_TYPE_LABELS.get(etype, "装备")
            effect = clean_tft_text(str(row.get("effect", "")))
            raw_formula = str(row.get("formula") or "").strip()
            f_names: list[str] = []
            if raw_formula:
                for tok in [t.strip() for t in raw_formula.split(",") if t.strip()]:
                    resolved = equip_name_by_key.get(tok) or equip_name_by_key.get(tok.lower())
                    if not resolved:
                        # Fallback: match component suffix like TearOfTheGoddess -> tear
                        low = tok.lower()
                        for cand_k, cand_n in equip_name_by_key.items():
                            if cand_k.lower() in low and len(cand_k) >= 4:
                                resolved = cand_n
                                break
                    if resolved:
                        f_names.append(resolved)
            if etype == "2" and len(f_names) >= 2:
                for fn in set(f_names):
                    builds_into.setdefault(fn, []).append(ename)

            stats = [f"分类：{type_lbl}"]
            if f_names:
                stats.append(f"合成公式：{' + '.join(f_names)}")
            parsed_equips.append(
                {
                    "id": _safe_int(eid_str, 50000 + idx),
                    "internal_name": str(row.get("englishName") or eid_str),
                    "short_name": eid_str,
                    "name": ename,
                    "english_name": str(row.get("englishName") or ""),
                    "cost": 0,
                    "equip_type": etype,
                    "formula_names": f_names,
                    "stats": stats,
                    "description": effect,
                    "lore": "",
                    "notes": [],
                }
            )
            img_url = str(row.get("imagePath") or "")
            if img_url.startswith("http"):
                ep = self.icons_dir / "items" / f"{eid_str}.png"
                if force_icons or not ep.exists():
                    dl_tasks[ep] = img_url

        # Append "可合成装备" hint to base components (type == "1")
        for it_d in parsed_equips:
            if it_d["equip_type"] == "1":
                targets = builds_into.get(it_d["name"], [])
                if targets:
                    it_d["notes"] = [f"可合成：{'、'.join(targets[:10])}"]

        # 3b. Parse Hexcore Augments (海克斯强化符文)
        augments_out: list[dict[str, Any]] = []
        seen_aids: set[str] = set()
        for idx, row in enumerate(raw_hex):
            aname = clean_tft_text(str(row.get("name", "")))
            if not aname:
                continue
            aid = str(row.get("hexId") or row.get("id") or (80000 + idx))
            if aid in seen_aids:
                continue
            seen_aids.add(aid)
            tier = HEX_TIER_LABELS.get(str(row.get("type", "2")), "黄金")
            desc = clean_tft_text(str(row.get("description", "")))
            augments_out.append({"id": aid, "name": aname, "tier": tier, "description": desc})
            img_url = str(row.get("imgUrl") or row.get("imagePath") or "")
            if img_url.startswith("http"):
                hp = self.icons_dir / "hex" / f"{aid}.png"
                if force_icons or not hp.exists():
                    dl_tasks[hp] = img_url

        # 4. Download icons concurrently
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
                            f"正在下载云顶/金铲铲图标 ({done_dl}/{total_dl})...",
                        )

        db_dict = {
            "version": version,
            "season": season,
            "traits": traits_out,
            "heroes": heroes_out,
            "items": parsed_equips,
            "augments": augments_out,
        }
        self.version = version
        self.season = season
        self.db_json_path.write_text(json.dumps(db_dict, ensure_ascii=False, indent=2), encoding="utf-8")
        self._populate_from_db_dict(db_dict)
        self.rebuild_indices(progress_cb=progress_cb)
        self._save_sync_meta()

        msg = (
            f"云顶之弈 {season} (v{version}) 同步完成！"
            f"{len(self.heroes)} 位棋子 / {len(self.traits_by_id)} 个羁绊 / "
            f"{len(self.items_by_short)} 件装备 / {len(self.augments_by_id)} 个海克斯。"
        )
        return True, msg
