"""Abstract base interface for game adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional

import numpy as np

from src.core.models import AnchorSnapshot, HeroInfo, HoverResult, Rect


class GameAdapter(ABC):
    game_id: str = ""
    display_name: str = ""

    @abstractmethod
    def is_data_ready(self) -> bool:
        """Return True if local JSON + icons + feature index are available."""

    @abstractmethod
    def load_local_data(self) -> bool:
        """Load local hero/ability metadata and precomputed visual feature indices."""

    @abstractmethod
    def sync_data(
        self,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        force_icons: bool = False,
    ) -> tuple[bool, str]:
        """Download/refresh official game data & icons and rebuild local feature index."""

    def check_for_updates(self) -> tuple[bool, str, bool]:
        """Lightweight remote check for new patches, heroes, items, skills, or reworked icons.

        Returns (needs_update, reason_zh, force_icons).
        """
        return False, "", False

    def get_data_version(self) -> str:
        """Return optional human-readable local patch/version tag for UI display."""
        return ""

    def reset_anchor_lock(self) -> None:
        """Clear any cached physical HUD geometry lock (called on game switch, standby, or manual re-crop)."""
        return None

    @abstractmethod
    def list_heroes(self) -> list[HeroInfo]:
        """Return all heroes sorted nicely for UI selection."""

    @abstractmethod
    def get_hero(self, hero_id: int) -> Optional[HeroInfo]:
        """Lookup hero by numeric ID."""

    @abstractmethod
    def anchor_viewport(
        self,
        frame_bgr: np.ndarray,
        viewport: Rect,
        candidate_hero_ids: Optional[list[int]] = None,
        locked_hero_id: Optional[int] = None,
        scan_topbar: bool = True,
    ) -> AnchorSnapshot:
        """Low-frequency anchor pass: locate hero, ability slots, and top-bar portraits."""

    @abstractmethod
    def match_roi_fallback(
        self,
        roi_bgr: np.ndarray,
        roi_rect: Rect,
        cursor_x: int,
        cursor_y: int,
        candidate_hero_ids: Optional[list[int]] = None,
        active_hero_id: Optional[int] = None,
        threshold: float = 0.56,
    ) -> Optional[HoverResult]:
        """Fallback recognition when hovering outside anchored HUD slots."""
