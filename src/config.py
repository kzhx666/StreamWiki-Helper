"""Application paths and persistent user configuration."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


def get_app_root() -> Path:
    """Return portable root directory (workspace in dev, exe dir when frozen)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """Return writable data directory for configs, synced game JSONs, and icons."""
    env_dir = os.environ.get("GUANSAI_DATA_DIR", "").strip()
    d = Path(env_dir) if env_dir else (get_app_root() / "data")
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_game_data_dir(game_id: str) -> Path:
    d = get_data_dir() / game_id
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class AppConfig:
    active_game: str = "dota2"
    # "dwell" (hover still) or "hotkey" (hold hotkey + hover)
    trigger_mode: str = "dwell"
    dwell_ms: int = 200
    # Virtual-Key code for hotkey mode: 0x12 = Alt, 0x11 = Ctrl, 0x10 = Shift
    hotkey_vk: int = 0x12
    anchor_interval_ms: int = 1600
    # "fullscreen" (default, zero jumping), "manual_rect" (Ctrl+Shift+A), or "auto_window"
    viewport_mode: str = "fullscreen"
    manual_viewport: Optional[list[int]] = None  # [x, y, w, h] in physical pixels
    show_debug_overlay: bool = False
    enable_topbar_scan: bool = True
    enable_roi_fallback: bool = False
    only_when_video_foreground: bool = True
    auto_switch_game: bool = True
    auto_check_updates: bool = True
    tooltip_opacity: float = 0.96
    enabled: bool = True
    # API / manual candidate pool
    jcc_season_key: str = ""  # Empty = auto live JCC main season; e.g. "19_S20", "16_S400001" (returning/event mode)
    locked_hero_id: Optional[int] = None
    locked_topbar_heroes: dict[str, int] = field(default_factory=dict)  # {"天辉1": hero_id, ...}
    auto_prompt_topbar_on_select: bool = True
    bound_match_label: str = ""
    bound_hero_ids: list[int] = field(default_factory=list)
    # Recognition sensitivity & anti-flicker debounce
    hero_switch_confirm_count: int = 3  # Require N consecutive anchor passes (~4.8s) to switch active hero
    slot_match_threshold: float = 0.42
    roi_match_threshold: float = 0.56
    topbar_match_threshold: float = 0.50

    @classmethod
    def config_path(cls) -> Path:
        return get_data_dir() / "config.json"

    @classmethod
    def load(cls) -> "AppConfig":
        p = cls.config_path()
        if not p.exists():
            cfg = cls()
            cfg.save()
            return cfg
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
            return cls(**valid)
        except Exception:
            return cls()

    def save(self) -> None:
        p = self.config_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
