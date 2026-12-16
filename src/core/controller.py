"""Hybrid Engine Controller: low-freq HUD anchor loop + 0ms slot lookup + ROI fallback."""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from src.config import AppConfig
from src.core.capture import (
    ScreenCapturer,
    detect_video_canvas_rect,
    extract_stream_platform,
    get_cursor_pos,
    get_foreground_window_info,
    get_monitor_rect_at,
    get_window_info_at,
    get_window_pid,
    get_window_process_name,
    is_video_or_stream_window,
    trim_letterbox,
)
from src.core.game_detector import detect_active_game
from src.core.models import AnchorSnapshot, HoverResult, Rect
from src.core.mouse_monitor import MouseMonitor
from src.games.base import GameAdapter


def _rects_nearly_same(a: Optional[Rect], b: Optional[Rect], tol: int = 36) -> bool:
    """Return True if two viewport rects refer to the same video canvas (ignoring 1-30px bar jitter)."""
    if a is None or b is None:
        return False
    return (
        abs(a.x - b.x) <= tol
        and abs(a.y - b.y) <= tol
        and abs(a.w - b.w) <= tol
        and abs(a.h - b.h) <= tol
    )


def _strip_debounce_tag(source: str) -> str:
    return re.sub(r"\(防抖中[^)]*\)", "", source).strip()


class HybridController(QObject):
    """Coordinates low-frequency anchoring, instant slot hit-testing, and ROI fallback."""

    hover_matched = Signal(object, int, int)  # (HoverResult, phys_x, phys_y)
    hover_cleared = Signal()
    anchor_updated = Signal(object)  # AnchorSnapshot
    adapter_changed = Signal(str)  # game_id
    foreground_active_changed = Signal(bool)
    status_changed = Signal(str)
    sync_progress = Signal(int, int, str)
    sync_finished = Signal(bool, str)
    _auto_update_ready = Signal(str, bool)  # (reason_zh, force_icons)
    _reanchor_signal = Signal()
    _auto_switch_signal = Signal(str, str, object)  # (target_game_id, reason_zh, precomputed_snapshot)

    def __init__(
        self,
        config: AppConfig,
        adapter: GameAdapter,
        adapters: Optional[dict[str, GameAdapter]] = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.adapter = adapter
        self._adapters: dict[str, GameAdapter] = dict(adapters) if adapters else {adapter.game_id: adapter}
        self._auto_detect_last_ts: float = 0.0
        self._auto_detect_pending_gid: Optional[str] = None
        self._auto_detect_pending_streak: int = 0
        self._auto_switch_cooldown_until: float = 0.0
        self.capturer = ScreenCapturer()
        self.mouse = MouseMonitor(config, self)

        self._snapshot: AnchorSnapshot = AnchorSnapshot()
        self._snapshot_lock = threading.Lock()
        self._anchor_busy = False
        self._roi_busy = False
        self._sync_busy = False
        self._sync_silent = False
        self._update_check_busy = False
        self._own_hwnds: set[int] = set()
        self._last_hover_key: Optional[str] = None
        self._last_live3d_rect: Optional[Rect] = None
        self._last_target_rect: Optional[Rect] = None
        # Micro-cache for live on-hover single-slot item grabs (slot_key -> (ts, HoverResult | None))
        self._live_item_cache: dict[str, tuple[float, Optional[HoverResult]]] = {}
        # Per-hero item slot temporal memory: (hero_id, slot_label) -> (ts, item_short_name)
        self._hero_item_memory: dict[tuple[int, str], tuple[float, str]] = {}
        # Anti-flicker hero switch confirmation state
        self._pending_hero_id: Optional[int] = None
        self._pending_hero_streak: int = 0
        # TopBar / Teammate temporal consensus votes: slot_label -> {hero_id: decayed_score}
        self._topbar_votes: dict[str, dict[int, float]] = {}
        self._topbar_last_rects: dict[str, Rect] = {}
        self._topbar_last_vp: Optional[Rect] = None
        # Bound video/livestream window fingerprint for foreground auto-pause/resume
        self._bound_hwnd: int = 0
        self._bound_proc: str = ""
        self._bound_platform: str = ""
        self._bound_title: str = ""
        self._video_fg_active: bool = True
        # Auto video-canvas motion accumulator & anti-jitter cache (for auto_window smart crop!)
        self._win_motion_rect: Optional[Rect] = None
        self._win_prev_small: Optional[np.ndarray] = None
        self._win_motion_acc: Optional[np.ndarray] = None
        self._auto_crop_rect: Optional[Rect] = None
        self._auto_crop_raw_vp: Optional[Rect] = None
        self._auto_crop_pending: Optional[Rect] = None
        self._auto_crop_pending_streak: int = 0
        # Strict Supported-Game Presence Gate: stays 100% silent on non-supported videos (movies/vlogs/other games)
        self._game_detected_active: bool = False
        self._non_game_miss_streak: int = 0
        self._non_game_miss_start_ts: float = 0.0
        self._standby_notified: bool = False
        self._active_game_hwnd: int = 0
        self._active_game_title: str = ""
        # Instant fullscreen <-> windowed / resize transition detector
        self._last_fg_hwnd: int = 0
        self._last_fg_title: str = ""
        self._last_fg_rect: Optional[Rect] = None
        self._geom_generation: int = 0
        self._layout_switch_until: float = 0.0
        self._reanchor_requested: bool = False
        # TFT / JCC scout-immunity debounce & own-board persistence (prevents box jumping/blinking during fast scouting!)
        self._tft_pending_traits: Optional[frozenset[str]] = None
        self._tft_pending_streak: int = 0
        self._tft_trait_drop_streak: int = 0
        self._tft_item_miss_streak: int = 0
        self._tft_locked_dmg_slots: list[AnchoredSlot] = []
        self._tft_own_augments: set[str] = set()
        self._tft_locked_aug_slots: list[AnchoredSlot] = []
        # Per-slot Hex Augment rolling consensus votes (prevents augment name flickering frame-to-frame!)
        self._tft_hex_votes: dict[str, dict[str, float]] = {}
        self._tft_hex_objs: dict[str, object] = {}
        self._tft_hex_best_conf: dict[str, float] = {}
        self._tft_trait_miss_counts: dict[str, int] = {}
        self._tft_item_miss_counts: dict[str, int] = {}
        # Per-slot DBD Perk & Item rolling consensus votes (keeps perks & items steady through cooldowns!)
        self._dbd_perk_votes: dict[str, dict[str, float]] = {}
        self._dbd_perk_objs: dict[str, object] = {}
        self._dbd_perk_best_conf: dict[str, float] = {}
        self._dbd_item_votes: dict[str, dict[str, float]] = {}
        self._dbd_item_objs: dict[str, object] = {}
        self._dbd_item_best_conf: dict[str, float] = {}
        self._dbd_item_miss_counts: dict[str, int] = {}
        self._dbd_surv_votes: dict[str, dict[int, float]] = {}
        self._dbd_surv_objs: dict[int, object] = {}
        self._dbd_surv_best_conf: dict[int, float] = {}
        # Hearthstone brief occlusion anti-flicker counters (speech bubbles / Discover / combat animations)
        self._hs_empty_streak: int = 0
        self._hs_slot_miss_counts: dict[str, int] = {}
        # Universal slot-rect anti-jitter position lock across all 7 games (0px bounce once locked!)
        self._locked_slot_rects: dict[tuple[str, str], Rect] = {}
        self._locked_rect_vp: Optional[Rect] = None
        self._locked_rect_game: str = ""
        self._locked_rect_ab_cnt: int = -1

        self.mouse.cursor_moved.connect(self._on_cursor_moved)
        self.mouse.cursor_dwelled.connect(self._on_cursor_dwelled)
        self.mouse.cursor_left.connect(self._on_cursor_left)

        self._anchor_timer = QTimer(self)
        self._anchor_timer.setInterval(self._effective_anchor_interval_ms())
        self._anchor_timer.timeout.connect(self.trigger_anchor_pass)

        # Ultra-lightweight 100ms Win32 foreground + fullscreen/windowed geometry watcher (<0.05ms, 0 screenshots)
        self._fg_timer = QTimer(self)
        self._fg_timer.setInterval(100)
        self._fg_timer.timeout.connect(self._check_foreground_state)

        # Periodic silent background update check (every 6 hours while running)
        self._update_timer = QTimer(self)
        self._update_timer.setInterval(6 * 3600 * 1000)
        self._update_timer.timeout.connect(self.check_and_auto_update)
        self._auto_update_ready.connect(self._on_auto_update_ready)
        self.sync_finished.connect(self._on_sync_finished_main_thread)
        self._reanchor_signal.connect(self._on_reanchor_requested)
        self._auto_switch_signal.connect(self._on_auto_switch_requested)

    def register_own_hwnd(self, hwnd: int) -> None:
        if hwnd:
            self._own_hwnds.add(int(hwnd))

    @property
    def snapshot(self) -> AnchorSnapshot:
        with self._snapshot_lock:
            return self._snapshot

    @property
    def is_video_foreground_active(self) -> bool:
        return self._video_fg_active

    def _is_video_foreground_now(self) -> bool:
        if not self.config.only_when_video_foreground:
            return True
        fg_hwnd, fg_title, _ = get_foreground_window_info()
        if not fg_hwnd or fg_hwnd in self._own_hwnds or get_window_pid(fg_hwnd) == os.getpid():
            return False
        fg_proc = get_window_process_name(fg_hwnd)
        return is_video_or_stream_window(
            hwnd=fg_hwnd,
            title=fg_title,
            proc_name=fg_proc,
            bound_hwnd=self._bound_hwnd,
            bound_proc=self._bound_proc,
            bound_platform=self._bound_platform,
            bound_title=self._bound_title,
        )

    def _on_reanchor_requested(self) -> None:
        QTimer.singleShot(35, self.trigger_anchor_pass)

    def _on_auto_switch_requested(self, target_gid: str, reason: str, pre_snap: object = None) -> None:
        """Main-thread handler for confirmed automatic game switch — reuses precomputed snapshot at 0ms!"""
        target = self._adapters.get(target_gid)
        if target is None or target is self.adapter:
            return
        self._auto_detect_pending_gid = None
        self._auto_detect_pending_streak = 0
        self._auto_switch_cooldown_until = time.monotonic() + 0.6
        self.switch_adapter(target, trigger_anchor=False)
        # Immediately display the already-computed AnchorSnapshot (0ms latency instead of re-scanning from scratch!)
        if isinstance(pre_snap, AnchorSnapshot) and pre_snap.source not in ("", "not_target_game"):
            fg_hwnd_now, fg_title_now, _ = get_foreground_window_info()
            self._game_detected_active = True
            self._non_game_miss_streak = 0
            self._standby_notified = False
            self._active_game_hwnd = fg_hwnd_now
            self._active_game_title = fg_title_now
            with self._snapshot_lock:
                self._snapshot = pre_snap
            self.anchor_updated.emit(pre_snap)
        self.status_changed.emit(f"已自动识别画面并切换至【{target.display_name}】（{reason}）")
        # Clear fast-probe anchor lock before the immediate full pass + 450ms settlement pass
        # (same clean recalibration you get from re-entering fullscreen, automatically!)
        def _fresh_post_switch_pass(expected_gid: str = target.game_id) -> None:
            if self.adapter.game_id == expected_gid:
                self.adapter.reset_anchor_lock()
                self.trigger_anchor_pass()

        QTimer.singleShot(30, _fresh_post_switch_pass)
        QTimer.singleShot(450, _fresh_post_switch_pass)

    def _on_layout_geometry_changed(self, fg_hwnd: int, fg_rect: Rect) -> None:
        """React instantly (<100ms) when the user enters/exits fullscreen, resizes, or switches video windows."""
        self._geom_generation += 1
        self._layout_switch_until = time.monotonic() + 2.5
        self._clear_hover()
        self._auto_crop_rect = None
        self._auto_crop_raw_vp = None
        self._auto_crop_pending = None
        self._auto_crop_pending_streak = 0
        self._win_motion_rect = None
        self._win_prev_small = None
        self._win_motion_acc = None
        self._topbar_last_rects.clear()
        self._pending_hero_id = None
        self._pending_hero_streak = 0
        self._non_game_miss_streak = 0
        self._non_game_miss_start_ts = 0.0
        self.adapter.reset_anchor_lock()
        with self._snapshot_lock:
            self._snapshot = AnchorSnapshot()
        self.anchor_updated.emit(AnchorSnapshot())

        # Trigger immediate pass + rapid follow-up passes (handles ~150-350ms browser fullscreen CSS animations!)
        if self._anchor_busy:
            self._reanchor_requested = True
        else:
            self.trigger_anchor_pass()
        gen = self._geom_generation
        for delay_ms in (220, 500):
            QTimer.singleShot(
                delay_ms,
                lambda g=gen: self.trigger_anchor_pass() if self._geom_generation == g else None,
            )

    def _check_foreground_state(self) -> None:
        if not self.config.enabled:
            return
        fg_hwnd, fg_title, fg_rect = get_foreground_window_info()
        is_own = (not fg_hwnd) or (fg_hwnd in self._own_hwnds) or (get_window_pid(fg_hwnd) == os.getpid())
        if not self.config.only_when_video_foreground:
            active = True
        elif is_own:
            active = False
        else:
            active = is_video_or_stream_window(
                hwnd=fg_hwnd,
                title=fg_title,
                proc_name=get_window_process_name(fg_hwnd),
                bound_hwnd=self._bound_hwnd,
                bound_proc=self._bound_proc,
                bound_platform=self._bound_platform,
                bound_title=self._bound_title,
            )

        if active != self._video_fg_active:
            self._video_fg_active = active
            self.foreground_active_changed.emit(active)
            if not active:
                self._clear_hover()
                self.status_changed.emit("当前前台非视频/直播页，已自动暂停识别（切回直播页自动恢复）")
                return
            else:
                self.status_changed.emit("已回到视频/直播页，自动恢复识别")
                if not is_own and fg_rect.w >= 320 and fg_rect.h >= 180:
                    changed = self._last_fg_rect is not None and (
                        fg_hwnd != self._last_fg_hwnd or not _rects_nearly_same(self._last_fg_rect, fg_rect, tol=12)
                    )
                    self._last_fg_hwnd = fg_hwnd
                    self._last_fg_rect = fg_rect
                    if changed:
                        self._on_layout_geometry_changed(fg_hwnd, fg_rect)
                        return
                self.trigger_anchor_pass()
                return

        # Fast Win32 fullscreen <-> windowed / resize / livestream-tab-switch detector (fires within <=100ms!)
        if active and not is_own and fg_rect.w >= 320 and fg_rect.h >= 180:
            geom_changed = (
                self.config.viewport_mode != "manual_rect"
                and self._last_fg_rect is not None
                and (fg_hwnd != self._last_fg_hwnd or not _rects_nearly_same(self._last_fg_rect, fg_rect, tol=12))
            )
            title_changed = bool(self._last_fg_title) and fg_title != self._last_fg_title
            self._last_fg_hwnd = fg_hwnd
            self._last_fg_title = fg_title
            self._last_fg_rect = fg_rect
            if geom_changed:
                self._auto_detect_last_ts = 0.0
                self._on_layout_geometry_changed(fg_hwnd, fg_rect)
            elif title_changed:
                # Streamer/video tab changed (e.g. switched Bilibili/Douyu room): flush probe throttle & re-anchor immediately!
                self._auto_detect_last_ts = 0.0
                if self._anchor_busy:
                    self._reanchor_requested = True
                else:
                    self.trigger_anchor_pass()

    def _effective_anchor_interval_ms(self) -> int:
        # Unified 250ms (4 FPS) real-time polling across ALL 7 games!
        # Paired with per-slot dirty-region `SlotDeltaCache`, unchanged HUD slots cost <0.05ms (0 CV/OCR),
        # while any changed item/skill/hero/card/weapon refreshes immediately on the very next 250ms tick!
        return 250

    def start(self) -> None:
        self.mouse.start()
        self._anchor_timer.setInterval(self._effective_anchor_interval_ms())
        self._anchor_timer.start()
        self._video_fg_active = self._is_video_foreground_now()
        self._fg_timer.start()
        self._update_timer.start()
        # Fire first anchor pass almost immediately (15ms) instead of waiting a full 250ms timer cycle!
        QTimer.singleShot(15, self.trigger_anchor_pass)
        if self.config.auto_check_updates:
            QTimer.singleShot(3500, self.check_and_auto_update)

    def stop(self) -> None:
        self.mouse.stop()
        self._anchor_timer.stop()
        self._fg_timer.stop()
        self._update_timer.stop()

    def apply_config_changes(self) -> None:
        self._anchor_timer.setInterval(self._effective_anchor_interval_ms())
        self.config.save()
        self._video_fg_active = self._is_video_foreground_now()
        self.foreground_active_changed.emit(self._video_fg_active)
        if not self.config.enabled or not self._video_fg_active:
            self._clear_hover()
        else:
            self.trigger_anchor_pass()

    def set_fullscreen_viewport(self) -> None:
        """Lock recognition directly to the active fullscreen monitor (ZERO 16:9 / auto-crop jumping!)."""
        self._win_motion_rect = None
        self._win_prev_small = None
        self._win_motion_acc = None
        self._auto_crop_rect = None
        self._auto_crop_raw_vp = None
        self._auto_crop_pending = None
        self._auto_crop_pending_streak = 0
        self._standby_notified = False
        self.config.viewport_mode = "fullscreen"
        self.config.manual_viewport = None
        self._bound_hwnd = 0
        self._bound_proc = ""
        self._bound_platform = ""
        self._bound_title = ""
        self.reset_autochess_board(retrigger=False)
        self._topbar_votes.clear()
        self._pending_hero_id = None
        self._pending_hero_streak = 0
        self.adapter.reset_anchor_lock()
        self.config.save()
        self._video_fg_active = self._is_video_foreground_now()
        self.foreground_active_changed.emit(self._video_fg_active)
        self.status_changed.emit("已切换为【全屏固定识别】模式（整屏稳定锁定，不再跳框）")
        self.trigger_anchor_pass()

    def reset_autochess_board(self, retrigger: bool = True) -> None:
        """Clear locked TFT/JCC own-board fingerprint (use when starting a new match or changing stream)."""
        self._tft_pending_traits = None
        self._tft_pending_streak = 0
        self._tft_trait_drop_streak = 0
        self._tft_item_miss_streak = 0
        self._tft_locked_dmg_slots = []
        self._tft_own_augments.clear()
        self._tft_locked_aug_slots = []
        self._tft_hex_votes.clear()
        self._tft_hex_objs.clear()
        self._tft_trait_miss_counts.clear()
        self._tft_item_miss_counts.clear()
        self._dbd_perk_votes.clear()
        self._dbd_perk_objs.clear()
        self._dbd_perk_best_conf.clear()
        self._dbd_item_votes.clear()
        self._dbd_item_objs.clear()
        self._dbd_item_best_conf.clear()
        self._dbd_item_miss_counts.clear()
        self._dbd_surv_votes.clear()
        self._dbd_surv_objs.clear()
        self._dbd_surv_best_conf.clear()
        self.adapter.reset_anchor_lock()
        if retrigger:
            with self._snapshot_lock:
                self._snapshot = AnchorSnapshot()
            self.anchor_updated.emit(self._snapshot)
            self.status_changed.emit("已重置本局棋盘锁定，正在重新识别主播当前画面...")
            self.trigger_anchor_pass()

    def set_manual_viewport(self, rect: Optional[Rect]) -> None:
        self._win_motion_rect = None
        self._win_prev_small = None
        self._win_motion_acc = None
        self._auto_crop_rect = None
        self._auto_crop_raw_vp = None
        self._auto_crop_pending = None
        self._auto_crop_pending_streak = 0
        self._standby_notified = False
        if rect is None:
            self.config.viewport_mode = "auto_window"
            self.config.manual_viewport = None
            self._bound_hwnd = 0
            self._bound_proc = ""
            self._bound_platform = ""
            self._bound_title = ""
        else:
            self.config.viewport_mode = "manual_rect"
            self.config.manual_viewport = rect.as_list()
            # Fingerprint the exact video/livestream window underneath the selected region
            cx, cy = rect.x + rect.w // 2, rect.y + rect.h // 2
            hwnd, title, _ = get_window_info_at(cx, cy)
            if hwnd and hwnd not in self._own_hwnds:
                self._bound_hwnd = hwnd
                self._bound_proc = get_window_process_name(hwnd)
                self._bound_title = title
                self._bound_platform = extract_stream_platform(title)
        self._topbar_votes.clear()
        self._pending_hero_id = None
        self._pending_hero_streak = 0
        self.adapter.reset_anchor_lock()
        self.config.save()
        self._video_fg_active = self._is_video_foreground_now()
        self.foreground_active_changed.emit(self._video_fg_active)
        self.trigger_anchor_pass()

    def set_locked_hero(self, hero_id: Optional[int]) -> None:
        self.config.locked_hero_id = hero_id
        self._pending_hero_id = None
        self._pending_hero_streak = 0
        self.config.save()
        self.trigger_anchor_pass()

    def set_locked_topbar_heroes(self, mapping: dict[str, int]) -> None:
        """Lock the 10 TopBar heroes for the whole match (skips repeated TopBar CV scanning!)."""
        self.config.locked_topbar_heroes = {str(k): int(v) for k, v in mapping.items() if v}
        self._topbar_votes.clear()
        self._pending_hero_id = None
        self._pending_hero_streak = 0
        self.adapter.reset_anchor_lock()
        self.config.save()
        self.trigger_anchor_pass()

    def learn_custom_hero_portraits_async(
        self,
        pairs: list[tuple[int, object]],
        on_done: Optional[object] = None,
    ) -> None:
        """Persist user-corrected custom hero portraits & refresh hero_index in a background thread."""
        if not pairs or not hasattr(self.adapter, "learn_custom_hero_portraits"):
            return

        def _worker() -> None:
            try:
                saved = int(self.adapter.learn_custom_hero_portraits(pairs))
                if saved > 0:
                    self.status_changed.emit(f"已自动学习 {saved} 个新头像（至宝/身心），下次将直接识别！")
                    if callable(on_done):
                        on_done(saved)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True, name="LearnPortraitWorker").start()

    def capture_topbar_preview_data(self) -> tuple[Optional[Rect], list[tuple[str, object, list[tuple[int, float]]]]]:
        """Grab current viewport frame once and extract magnified 10-hero TopBar previews + AI guesses."""
        raw_vp = self._resolve_viewport_rect()
        if raw_vp is None or not self.adapter.is_data_ready():
            return None, []
        frame = self.capturer.grab_rect(raw_vp)
        if frame is None:
            return None, []
        vp = trim_letterbox(frame, raw_vp)
        if vp != raw_vp:
            dx = vp.x - raw_vp.x
            dy = vp.y - raw_vp.y
            frame = frame[dy : dy + vp.h, dx : dx + vp.w]
        if hasattr(self.adapter, "extract_topbar_previews"):
            return vp, self.adapter.extract_topbar_previews(frame, vp)
        return vp, []

    def switch_adapter(self, new_adapter: GameAdapter, trigger_anchor: bool = True) -> None:
        """Hot-swap the active game adapter (e.g. dota2 <-> lol) cleanly."""
        if new_adapter is self.adapter:
            return
        self.adapter = new_adapter
        self.config.active_game = new_adapter.game_id
        self.config.locked_hero_id = None
        self.config.locked_topbar_heroes = {}
        self.config.bound_hero_ids = []
        self.config.bound_match_label = ""
        self.config.save()

        self._topbar_votes.clear()
        self._topbar_last_rects.clear()
        self._live_item_cache.clear()
        self._hero_item_memory.clear()
        self._pending_hero_id = None
        self._pending_hero_streak = 0
        self._tft_pending_traits = None
        self._tft_pending_streak = 0
        self._tft_trait_drop_streak = 0
        self._tft_item_miss_streak = 0
        self._tft_locked_dmg_slots = []
        self._tft_own_augments.clear()
        self._tft_locked_aug_slots = []
        self._tft_hex_votes.clear()
        self._tft_hex_objs.clear()
        self._tft_trait_miss_counts.clear()
        self._tft_item_miss_counts.clear()
        self._dbd_perk_votes.clear()
        self._dbd_perk_objs.clear()
        self._dbd_perk_best_conf.clear()
        self._dbd_item_votes.clear()
        self._dbd_item_objs.clear()
        self._dbd_item_best_conf.clear()
        self._dbd_item_miss_counts.clear()
        self._dbd_surv_votes.clear()
        self._dbd_surv_objs.clear()
        self._dbd_surv_best_conf.clear()
        self.adapter.reset_anchor_lock()
        self._game_detected_active = False
        self._non_game_miss_streak = 0
        self._standby_notified = False
        self._auto_detect_pending_gid = None
        self._auto_detect_pending_streak = 0
        self._clear_hover()
        self._anchor_timer.setInterval(self._effective_anchor_interval_ms())
        with self._snapshot_lock:
            self._snapshot = AnchorSnapshot()
        self.anchor_updated.emit(self._snapshot)
        self.adapter_changed.emit(new_adapter.game_id)
        self.status_changed.emit(f"已切换至【{new_adapter.display_name}】模式")

        if new_adapter.is_data_ready():
            if not new_adapter.list_heroes():
                new_adapter.load_local_data()
            if trigger_anchor:
                self.trigger_anchor_pass()
            if self.config.auto_check_updates:
                QTimer.singleShot(2500, self.check_and_auto_update)
        else:
            self.start_data_sync(force_icons=False)

    def switch_jcc_season(self, season_key: str, jcc_adapter: Optional[GameAdapter] = None) -> None:
        """Switch 金铲铲之战 between main season & any returning/event season (instant if cached, else auto-sync!)."""
        target = jcc_adapter or (self.adapter if self.adapter.game_id == "jcc" else None)
        if target is None or not hasattr(target, "select_season"):
            return
        self.config.jcc_season_key = season_key
        if target is not self.adapter:
            self.adapter = target
            self.config.active_game = "jcc"
        self.config.save()

        self._tft_pending_traits = None
        self._tft_pending_streak = 0
        self._tft_trait_drop_streak = 0
        self._tft_item_miss_streak = 0
        self._tft_locked_dmg_slots = []
        self._tft_own_augments.clear()
        self._tft_locked_aug_slots = []
        self._tft_hex_votes.clear()
        self._tft_hex_objs.clear()
        self._tft_trait_miss_counts.clear()
        self._tft_item_miss_counts.clear()
        self._dbd_perk_votes.clear()
        self._dbd_perk_objs.clear()
        self._dbd_perk_best_conf.clear()
        self._dbd_item_votes.clear()
        self._dbd_item_objs.clear()
        self._dbd_item_best_conf.clear()
        self._dbd_item_miss_counts.clear()
        self._dbd_surv_votes.clear()
        self._dbd_surv_objs.clear()
        self._dbd_surv_best_conf.clear()
        self.adapter.reset_anchor_lock()
        self._live_item_cache.clear()
        self._game_detected_active = False
        self._non_game_miss_streak = 0
        self._standby_notified = False
        self._auto_detect_pending_gid = None
        self._auto_detect_pending_streak = 0
        self._clear_hover()
        self._anchor_timer.setInterval(self._effective_anchor_interval_ms())
        with self._snapshot_lock:
            self._snapshot = AnchorSnapshot()
        self.anchor_updated.emit(self._snapshot)

        loaded = bool(target.select_season(season_key))
        self.adapter_changed.emit("jcc")
        if loaded and target.is_data_ready():
            ver = target.get_data_version() if hasattr(target, "get_data_version") else season_key
            self.status_changed.emit(f"已切换金铲铲赛季至【{ver}】")
            self.trigger_anchor_pass()
        else:
            self.status_changed.emit(f"正在拉取金铲铲赛季/返场活动（{season_key}）官方数据...")
            self.start_data_sync(force_icons=False)

    def set_bound_match(self, label: str, hero_ids: list[int]) -> None:
        self.config.bound_match_label = label
        self.config.bound_hero_ids = list(hero_ids)
        self._topbar_votes.clear()
        self.config.save()
        self.trigger_anchor_pass()

    @property
    def last_sync_was_silent(self) -> bool:
        return self._sync_silent

    def check_and_auto_update(self) -> None:
        """Silently monitor ALL 7 games' official versions in parallel and auto-pull + translate outdated games."""
        if not self.config.auto_check_updates:
            return
        if self._sync_busy or self._update_check_busy:
            return
        self._update_check_busy = True
        adapters_snap = dict(self._adapters) if self._adapters else {self.adapter.game_id: self.adapter}

        def _checker() -> None:
            try:
                from src.core.update_manager import check_all_games_updates

                infos = check_all_games_updates(adapters_snap)
                outdated = [i for i in infos if i.has_update]
                if outdated:
                    names = "、".join(i.game_name for i in outdated[:3])
                    extra = f" 等 {len(outdated)} 款游戏" if len(outdated) > 3 else ""
                    reason = f"监测到新版本：{names}{extra}"
                    self._auto_update_ready.emit(reason, any(i.force_icons for i in outdated))
            except Exception:
                pass
            finally:
                self._update_check_busy = False

        threading.Thread(target=_checker, daemon=True, name="AutoUpdateCheckWorker").start()

    def _on_auto_update_ready(self, reason: str, force_icons: bool) -> None:
        if self._sync_busy:
            return
        self.status_changed.emit(f"{reason}，正在后台全量拉取并自动汉化...")
        self.check_and_update_all_games(silent=True)

    def _on_sync_finished_main_thread(self, ok: bool, _msg: str) -> None:
        if ok:
            self._live_item_cache.clear()
            self._hero_item_memory.clear()
            QTimer.singleShot(150, self.trigger_anchor_pass)

    def check_and_update_all_games(self, silent: bool = False, force_icons: bool = False) -> None:
        """Check all 7 games' live versions and pull + auto-translate every outdated game."""
        if self._sync_busy:
            return
        self._sync_busy = True
        self._sync_silent = bool(silent)
        if not silent:
            self.status_changed.emit("正在监测全部 7 款游戏官方最新版本...")
        adapters_snap = dict(self._adapters) if self._adapters else {self.adapter.game_id: self.adapter}

        def _worker() -> None:
            try:
                from src.core.update_manager import update_all_outdated_games

                res = update_all_outdated_games(
                    adapters_snap,
                    force_icons=force_icons,
                    progress_cb=lambda cur, tot, txt: self.sync_progress.emit(cur, tot, txt),
                )
                if res.get("up_to_date"):
                    ok, msg = True, "全部 7 款游戏词库均已是官方最新版本！"
                else:
                    upd = res.get("updated") or []
                    fail = res.get("failed") or []
                    tr_tot = sum(int(x.get("translated", 0)) for x in upd)
                    names = "、".join(str(x.get("game_name", "")) for x in upd)
                    tr_note = f"（自动汉化 {tr_tot} 条新增词条）" if tr_tot > 0 else ""
                    if upd and not fail:
                        ok, msg = True, f"已完成全量更新：{names}{tr_note}"
                    elif upd:
                        ok, msg = True, f"已更新 {names}{tr_note}，另有 {len(fail)} 款拉取超时"
                    else:
                        ok, msg = False, f"更新失败：{fail[0].get('message', '网络异常') if fail else '未知错误'}"
            except Exception as exc:
                ok, msg = False, f"版本监测与更新异常: {exc}"
            finally:
                self._sync_busy = False
            if ok:
                self.status_changed.emit(msg)
            self.sync_finished.emit(ok, msg)

        threading.Thread(target=_worker, daemon=True, name="AllGamesUpdateWorker").start()

    def start_data_sync(self, force_icons: bool = False, silent: bool = False) -> None:
        if self._sync_busy:
            return
        self._sync_busy = True
        self._sync_silent = bool(silent)
        if not silent:
            self.status_changed.emit("正在全量拉取官方最新技能、装备、图标并自动汉化...")
        target_adapter = self.adapter

        def worker() -> None:
            try:
                from src.core.update_manager import sync_and_translate_game

                ok, msg, _n_tr = sync_and_translate_game(
                    target_adapter.game_id,
                    target_adapter,
                    force_icons=force_icons,
                    progress_cb=lambda cur, tot, txt: self.sync_progress.emit(cur, tot, txt),
                )
            except Exception as exc:
                ok, msg = False, f"同步异常: {exc}"
            finally:
                self._sync_busy = False
            if ok:
                self.status_changed.emit(msg)
            self.sync_finished.emit(ok, msg)

        threading.Thread(target=worker, daemon=True, name="DataSyncWorker").start()

    def _resolve_viewport_rect(self) -> Optional[Rect]:
        if self.config.viewport_mode == "manual_rect" and self.config.manual_viewport:
            x, y, w, h = self.config.manual_viewport
            if w >= 320 and h >= 180:
                return Rect(int(x), int(y), int(w), int(h))

        fg_hwnd, fg_title, fg_rect = get_foreground_window_info()
        if self.config.viewport_mode == "fullscreen":
            # Fullscreen-first smart viewport:
            # - True fullscreen window (covers monitor): lock to monitor rect (ZERO dynamic jitter!)
            # - Non-fullscreen / windowed / maximized browser above taskbar: use foreground video window rect
            #   so trigger_anchor_pass can cleanly trim browser toolbars & right-side chat/danmaku sidebars!
            if (
                fg_hwnd
                and fg_hwnd not in self._own_hwnds
                and get_window_pid(fg_hwnd) != os.getpid()
                and fg_rect.w >= 480
                and fg_rect.h >= 270
            ):
                mon = get_monitor_rect_at(fg_rect.x + fg_rect.w // 2, fg_rect.y + fg_rect.h // 2)
                if fg_rect.w >= mon.w - 8 and fg_rect.h >= mon.h - 8:
                    self._last_target_rect = mon
                    return mon
                if is_video_or_stream_window(
                    hwnd=fg_hwnd,
                    title=fg_title,
                    proc_name=get_window_process_name(fg_hwnd),
                ):
                    self._last_target_rect = fg_rect
                    return fg_rect
                self._last_target_rect = mon
                return mon
            cx, cy = get_cursor_pos()
            mon = get_monitor_rect_at(cx, cy)
            self._last_target_rect = mon
            return mon

        # In auto_window mode: prefer the active foreground video/livestream window first so moving the
        # cursor slightly over the taskbar/side edge never steals the viewport!
        if (
            fg_hwnd
            and fg_hwnd not in self._own_hwnds
            and get_window_pid(fg_hwnd) != os.getpid()
            and fg_rect.w >= 480
            and fg_rect.h >= 270
            and is_video_or_stream_window(
                hwnd=fg_hwnd,
                title=fg_title,
                proc_name=get_window_process_name(fg_hwnd),
            )
        ):
            self._last_target_rect = fg_rect
            return fg_rect

        # Fallback to window under cursor
        cx, cy = get_cursor_pos()
        hwnd, _, rect = get_window_info_at(cx, cy)
        if hwnd in self._own_hwnds or rect.w < 480 or rect.h < 270:
            if fg_hwnd not in self._own_hwnds and fg_rect.w >= 480 and fg_rect.h >= 270:
                rect = fg_rect
            elif self._last_target_rect is not None:
                rect = self._last_target_rect
            else:
                return None

        self._last_target_rect = rect
        return rect

    def _update_window_motion_map(self, frame_bgr: np.ndarray, raw_vp: Rect) -> Optional[np.ndarray]:
        """Maintain a lightweight 320px exponential motion heatmap to pinpoint embedded <video> bounds."""
        fh, fw = frame_bgr.shape[:2]
        ws = 320
        hs = max(90, min(240, int(round(ws * fh / max(1.0, float(fw))))))
        cur = cv2.cvtColor(cv2.resize(frame_bgr, (ws, hs), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if (
            self._win_motion_rect is None
            or not _rects_nearly_same(self._win_motion_rect, raw_vp, tol=8)
            or self._win_prev_small is None
            or self._win_prev_small.shape != cur.shape
        ):
            self._win_motion_rect = raw_vp
            self._win_prev_small = cur
            self._win_motion_acc = np.zeros((hs, ws), dtype=np.float32)
            return None

        diff = cv2.absdiff(cur, self._win_prev_small)
        self._win_prev_small = cur
        moving = (diff > 9).astype(np.float32)
        moving = cv2.boxFilter(moving, ddepth=-1, ksize=(9, 9))
        if self._win_motion_acc is None or self._win_motion_acc.shape != moving.shape:
            self._win_motion_acc = moving
        else:
            self._win_motion_acc = 0.68 * self._win_motion_acc + 0.32 * moving
        return self._win_motion_acc

    def trigger_anchor_pass(self) -> None:
        """Run one asynchronous low-frequency HUD anchor pass."""
        if not self.config.enabled or self._anchor_busy or self._sync_busy:
            return
        # Critical: NEVER capture/re-crop/re-anchor while a tooltip card is open on screen!
        # On Windows layered/translucent windows, mss/BitBlt can capture the dark #0F141D tooltip card
        # covering the minimap/items/HUD and misidentify it as a dark sidebar or occluded HUD.
        if self._last_hover_key is not None:
            return
        if not self._is_video_foreground_now():
            return
        if not self.adapter.is_data_ready():
            return

        raw_vp = self._resolve_viewport_rect()
        if raw_vp is None:
            return

        self._anchor_busy = True
        pass_geom_gen = self._geom_generation

        def worker() -> None:
            try:
                frame = self.capturer.grab_rect(raw_vp)
                if frame is None:
                    return

                # Automatically detect & crop the active video canvas (stripping browser toolbars,
                # Danmaku chat sidebars, gift bars, and black/dark player letterboxes)!
                orig_frame = frame
                vp = raw_vp
                in_layout_burst = time.monotonic() < self._layout_switch_until
                detected_canvas: Optional[Rect] = None
                is_true_fullscreen = False
                if self.config.viewport_mode in ("fullscreen", "auto_window"):
                    mon_rect = get_monitor_rect_at(raw_vp.x + raw_vp.w // 2, raw_vp.y + raw_vp.h // 2)
                    fh_f, fw_f = frame.shape[:2]
                    top_strip = frame[: max(8, int(fh_f * 0.03)), : int(fw_f * 0.85)]
                    right_strip = frame[int(fh_f * 0.15) : int(fh_f * 0.85), max(0, fw_f - max(12, int(fw_f * 0.025))) :]
                    # Only treat a full-monitor window as non-fullscreen if unmistakable solid white/light browser chrome is visible
                    # (never let bright sky or scrolling white danmaku falsely trigger non-fullscreen!).
                    has_light_browser_chrome = (
                        (top_strip.size > 0 and float(top_strip.mean()) > 215.0 and float(top_strip.std()) < 22.0)
                        or (right_strip.size > 0 and float(right_strip.mean()) > 215.0 and float(right_strip.std()) < 22.0)
                    )
                    # A true fullscreen video covers 100% of the monitor (including over the taskbar!),
                    # whereas exiting fullscreen into a maximized/windowed browser leaves raw_vp.h < mon_rect.h - 8!
                    is_true_fullscreen = (
                        raw_vp.w >= mon_rect.w - 8 and raw_vp.h >= mon_rect.h - 8 and not has_light_browser_chrome
                    )
                    if is_true_fullscreen:
                        # True fullscreen video: lock directly to full screen instantly (ZERO 16:9 / motion delay!)
                        trimmed = raw_vp
                        self._auto_crop_rect = raw_vp
                        self._auto_crop_raw_vp = raw_vp
                        self._auto_crop_pending = None
                        self._auto_crop_pending_streak = 0
                    else:
                        # Windowed / maximized browser (exited fullscreen!): immediately isolate embedded <video> canvas!
                        motion_map = self._update_window_motion_map(frame, raw_vp)
                        detected = detect_video_canvas_rect(
                            frame,
                            raw_vp,
                            motion_map=motion_map,
                            allow_embedded_crop=True,
                        )
                        detected_canvas = detected
                        if (
                            in_layout_burst
                            or self._auto_crop_rect is None
                            or not _rects_nearly_same(self._auto_crop_raw_vp, raw_vp, tol=8)
                        ):
                            trimmed = detected
                            self._auto_crop_rect = detected
                            self._auto_crop_raw_vp = raw_vp
                            self._auto_crop_pending = None
                            self._auto_crop_pending_streak = 0
                        elif _rects_nearly_same(self._auto_crop_rect, detected, tol=6 if self._game_detected_active else 5):
                            trimmed = self._auto_crop_rect
                            self._auto_crop_pending = None
                            self._auto_crop_pending_streak = 0
                        elif (
                            self._game_detected_active
                            and self._auto_crop_rect.w < int(raw_vp.w * 0.94)
                            and detected.w < int(self._auto_crop_rect.w * 0.90)
                        ):
                            # Once already locked onto an embedded <video>, resist sudden bogus sub-crops
                            # (unless current crop actually fails recognition below, in which case self-heal switches instantly!)
                            trimmed = self._auto_crop_rect
                            self._auto_crop_pending = detected
                            self._auto_crop_pending_streak = 1
                        else:
                            if self._auto_crop_pending is not None and _rects_nearly_same(self._auto_crop_pending, detected, tol=10):
                                self._auto_crop_pending_streak += 1
                            else:
                                self._auto_crop_pending = detected
                                self._auto_crop_pending_streak = 1
                            need_streak = 2
                            if self._auto_crop_pending_streak >= need_streak:
                                trimmed = detected
                                self._auto_crop_rect = detected
                                self._auto_crop_pending = None
                                self._auto_crop_pending_streak = 0
                                self.adapter.reset_anchor_lock()
                            else:
                                trimmed = self._auto_crop_rect
                else:
                    # Manual region selection: trust user's exact box without re-trimming
                    trimmed = raw_vp

                if trimmed != raw_vp:
                    dx = max(0, trimmed.x - raw_vp.x)
                    dy = max(0, trimmed.y - raw_vp.y)
                    cw = min(frame.shape[1] - dx, trimmed.w)
                    ch = min(frame.shape[0] - dy, trimmed.h)
                    if cw >= 320 and ch >= 180:
                        frame = frame[dy : dy + ch, dx : dx + cw]
                        vp = Rect(raw_vp.x + dx, raw_vp.y + dy, cw, ch)

                with self._snapshot_lock:
                    prior_tb_ids = list(self._snapshot.detected_match_hero_ids)

                def _run_anchor(f_bgr: np.ndarray, v_rect: Rect) -> AnchorSnapshot:
                    akw = dict(
                        frame_bgr=f_bgr,
                        viewport=v_rect,
                        candidate_hero_ids=self.config.bound_hero_ids or None,
                        locked_hero_id=self.config.locked_hero_id,
                        scan_topbar=self.config.enable_topbar_scan,
                    )
                    try:
                        return self.adapter.anchor_viewport(
                            **akw,
                            prior_topbar_ids=prior_tb_ids,
                            locked_topbar_heroes=self.config.locked_topbar_heroes or None,
                        )
                    except TypeError:
                        return self.adapter.anchor_viewport(**akw)

                snap = _run_anchor(frame, vp)
                is_autochess = self.adapter.game_id in ("tft", "jcc")
                is_dbd = self.adapter.game_id == "dbd"
                is_hearthstone = self.adapter.game_id == "hearthstone"
                is_slot_mode = is_autochess or is_dbd or is_hearthstone

                def _snap_has_game(s_obj: AnchorSnapshot) -> bool:
                    return s_obj.source not in ("not_target_game", "lol_hud_occluded", "no_data") and (
                        (
                            is_slot_mode
                            and (
                                len(s_obj.ability_slots) > 0
                                or len(s_obj.item_slots) > 0
                                or len(s_obj.topbar_slots) > 0
                            )
                        )
                        or (
                            not is_slot_mode
                            and (s_obj.active_hero is not None or self.config.locked_hero_id is not None)
                        )
                    )

                # Instant Webpage-Fullscreen <-> Windowed self-healing recovery (0 extra ticks!):
                # 1) If the previous crop missed AND detect_video_canvas_rect already spotted a new canvas
                #    (e.g. toggling 网页全屏 <-> 普通页面 inside the same browser window), try it IMMEDIATELY!
                if (
                    self.config.viewport_mode in ("auto_window", "fullscreen")
                    and not _snap_has_game(snap)
                    and detected_canvas is not None
                    and not _rects_nearly_same(detected_canvas, vp, tol=16)
                ):
                    dx_c = max(0, detected_canvas.x - raw_vp.x)
                    dy_c = max(0, detected_canvas.y - raw_vp.y)
                    cw_c = min(orig_frame.shape[1] - dx_c, detected_canvas.w)
                    ch_c = min(orig_frame.shape[0] - dy_c, detected_canvas.h)
                    if cw_c >= 320 and ch_c >= 180:
                        cand_vp = Rect(raw_vp.x + dx_c, raw_vp.y + dy_c, cw_c, ch_c)
                        cand_frame = orig_frame[dy_c : dy_c + ch_c, dx_c : dx_c + cw_c]
                        self.adapter.reset_anchor_lock()
                        snap_cand = _run_anchor(cand_frame, cand_vp)
                        if _snap_has_game(snap_cand):
                            snap = snap_cand
                            vp = cand_vp
                            self._auto_crop_rect = cand_vp
                            self._auto_crop_raw_vp = raw_vp
                            self._auto_crop_pending = None
                            self._auto_crop_pending_streak = 0

                # 2) If an aggressive auto-crop missed the game HUD, immediately retry on the full uncropped window
                #    so a bad crop can NEVER deadlock until fullscreen is toggled!
                if (
                    self.config.viewport_mode in ("auto_window", "fullscreen")
                    and vp != raw_vp
                    and not _snap_has_game(snap)
                ):
                    self.adapter.reset_anchor_lock()
                    snap_full = _run_anchor(orig_frame, raw_vp)
                    if _snap_has_game(snap_full):
                        snap = snap_full
                        vp = raw_vp
                        self._auto_crop_rect = raw_vp
                        self._auto_crop_raw_vp = raw_vp
                        self._auto_crop_pending = None
                        self._auto_crop_pending_streak = 0

                # 3) Conversely, if full-monitor (e.g. dark-theme F11 browser with embedded player) missed,
                #    immediately try embedded-video cropping in the same pass!
                if (
                    self.config.viewport_mode in ("auto_window", "fullscreen")
                    and is_true_fullscreen
                    and not _snap_has_game(snap)
                ):
                    fb_crop = detect_video_canvas_rect(orig_frame, raw_vp, allow_embedded_crop=True)
                    if fb_crop != raw_vp and not _rects_nearly_same(fb_crop, raw_vp, tol=24):
                        dx_f = max(0, fb_crop.x - raw_vp.x)
                        dy_f = max(0, fb_crop.y - raw_vp.y)
                        cw_f = min(orig_frame.shape[1] - dx_f, fb_crop.w)
                        ch_f = min(orig_frame.shape[0] - dy_f, fb_crop.h)
                        if cw_f >= 320 and ch_f >= 180:
                            cand_vp = Rect(raw_vp.x + dx_f, raw_vp.y + dy_f, cw_f, ch_f)
                            self.adapter.reset_anchor_lock()
                            snap_emb = _run_anchor(orig_frame[dy_f : dy_f + ch_f, dx_f : dx_f + cw_f], cand_vp)
                            if _snap_has_game(snap_emb):
                                snap = snap_emb
                                vp = cand_vp
                                self._auto_crop_rect = cand_vp
                                self._auto_crop_raw_vp = raw_vp

                # 4) Fullscreen-equivalent live self-healing re-anchor (throttled to <= 1/1.5s so steady-state CPU is 0% extra):
                #    Whenever an active match shows degraded confidence or dropped slots (e.g. an offset anchor or stale
                #    cache from an earlier fade/animation frame), run ONE clean `reset_anchor_lock()` fresh anchor pass
                #    right now — identical to toggling fullscreen — and adopt it immediately if strictly better!
                def _snap_quality(s_obj: AnchorSnapshot) -> tuple[int, float]:
                    if not _snap_has_game(s_obj):
                        return (0, 0.0)
                    n_slots = len(s_obj.ability_slots) + len(s_obj.item_slots) + len(s_obj.topbar_slots)
                    return (n_slots, float(s_obj.active_hero_confidence))

                needs_fresh_reanchor = False
                now_heal = time.monotonic()
                if snap.source != "lol_hud_occluded" and (now_heal - getattr(self, "_last_fresh_reanchor_ts", 0.0)) >= 1.5:
                    if _snap_has_game(snap):
                        if is_autochess:
                            n_tr_now = sum(1 for s in snap.ability_slots if s.kind == "trait")
                            if n_tr_now < 2:
                                needs_fresh_reanchor = True
                        elif is_dbd:
                            if len(snap.ability_slots) < 3:
                                needs_fresh_reanchor = True
                        elif is_hearthstone:
                            if len(snap.ability_slots) == 0 and len(snap.topbar_slots) < 3:
                                needs_fresh_reanchor = True
                        else:
                            if snap.active_hero is None or snap.active_hero_confidence < 0.78:
                                needs_fresh_reanchor = True

                if needs_fresh_reanchor:
                    self._last_fresh_reanchor_ts = now_heal
                    self.adapter.reset_anchor_lock()
                    snap_fresh = _run_anchor(frame, vp)
                    if _snap_quality(snap_fresh) > _snap_quality(snap):
                        snap = snap_fresh

                # Discard stale pre-switch result if the window entered/exited fullscreen while this worker ran!
                if self._geom_generation != pass_geom_gen:
                    self._reanchor_requested = True
                    return

                # Strict Supported-Game Presence Gate:
                # Only stay active when the video actually displays a verified DOTA 2 / LoL / TFT / JCC / DBD match!
                # On movies, vlogs, anime, or unsupported games -> hide overlay, hide tooltips, block ROI fallback!
                fg_hwnd_now, fg_title_now, _ = get_foreground_window_info()
                same_stream_win = (
                    self._active_game_hwnd != 0
                    and fg_hwnd_now == self._active_game_hwnd
                    and fg_title_now == self._active_game_title
                )

                # Temporary in-match HUD occlusion (e.g. Shop 'P' / Tab scoreboard over QWER while minimap/HP bar
                # is still physically visible): keep locked slots rock-steady with zero flickering!
                if snap.source == "lol_hud_occluded" and self._game_detected_active and same_stream_win:
                    self._non_game_miss_streak = 0
                    return

                is_target_game = (
                    snap.source not in ("not_target_game", "lol_hud_occluded", "no_data")
                    and (
                        (
                            is_slot_mode
                            and (
                                len(snap.ability_slots) > 0
                                or len(snap.item_slots) > 0
                                or len(snap.topbar_slots) > 0
                            )
                        )
                        or (
                            not is_slot_mode
                            and (snap.active_hero is not None or self.config.locked_hero_id is not None)
                        )
                    )
                )
                if not is_target_game:
                    now_miss = time.monotonic()
                    if self._non_game_miss_streak == 0:
                        self._non_game_miss_start_ts = now_miss
                    self._non_game_miss_streak += 1
                    miss_elapsed = now_miss - self._non_game_miss_start_ts
                    # Time-based grace inside the SAME confirmed livestream window (snappy standby when leaving
                    # a match / seeking video, yet still absorbs deaths / shop / weapon swings / Tab scoreboards cleanly!)
                    if self._game_detected_active and same_stream_win:
                        if self.adapter.game_id in ("dota2", "dbd"):
                            grace_sec = 7.5
                        elif self.adapter.game_id == "valorant":
                            grace_sec = 6.0
                        elif self.adapter.game_id in ("lol", "hearthstone"):
                            grace_sec = 5.0
                        else:
                            grace_sec = 4.0
                    else:
                        # Different stream window/title -> drop grace to 0s so auto-switch fires on the VERY FIRST frame!
                        grace_sec = 0.0 if self.config.auto_switch_game else 0.75
                    should_clear = (not self._game_detected_active) or miss_elapsed >= grace_sec
                    if should_clear:
                        was_active = self._game_detected_active
                        self._game_detected_active = False
                        self._active_game_hwnd = 0
                        self._active_game_title = ""
                        with self._snapshot_lock:
                            self._snapshot = AnchorSnapshot()
                            self._topbar_votes.clear()
                            self._topbar_last_rects.clear()
                            self._pending_hero_id = None
                            self._pending_hero_streak = 0
                            self._tft_pending_traits = None
                            self._tft_pending_streak = 0
                            self._tft_trait_drop_streak = 0
                            self._tft_item_miss_streak = 0
                            self._tft_locked_dmg_slots = []
                            self._tft_trait_miss_counts.clear()
                            self._tft_item_miss_counts.clear()
                            self._dbd_perk_votes.clear()
                            self._dbd_perk_objs.clear()
                            self._dbd_perk_best_conf.clear()
                            self._dbd_item_votes.clear()
                            self._dbd_item_objs.clear()
                            self._dbd_item_best_conf.clear()
                            self._dbd_item_miss_counts.clear()
                            self._dbd_surv_votes.clear()
                            self._dbd_surv_objs.clear()
                            self._dbd_surv_best_conf.clear()
                        self.adapter.reset_anchor_lock()
                        self._auto_crop_rect = None
                        self._auto_crop_pending = None
                        self._auto_crop_pending_streak = 0
                        self._win_motion_acc = None
                        self._win_prev_small = None
                        self._win_motion_rect = None
                        self._clear_hover()
                        self.anchor_updated.emit(AnchorSnapshot())
                        if was_active or not self._standby_notified:
                            self._standby_notified = True
                            self.status_changed.emit(
                                f"当前画面未检测到【{self.adapter.display_name}】对局，已自动待机（仅支持的游戏画面自动运行）"
                            )
                    # Instant 7-Game Structural Fingerprint Auto-Switch:
                    # Fires IMMEDIATELY on the very first miss (miss_streak >= 1, ~10ms landmark pre-filter!)
                    # so switching games inside the same browser/player switches in <0.25s instead of waiting
                    # multiple anchor ticks, while keeping old boxes steady if NO other game is present!
                    can_probe_other_game = should_clear or self._non_game_miss_streak >= 1
                    if (
                        can_probe_other_game
                        and self.config.auto_switch_game
                        and len(self._adapters) > 1
                        and not self._sync_busy
                        and now_miss >= self._auto_switch_cooldown_until
                        and (now_miss - self._auto_detect_last_ts) >= 0.12
                    ):
                        self._auto_detect_last_ts = now_miss
                        det = detect_active_game(
                            orig_frame,
                            raw_vp,
                            self._adapters,
                            window_title=fg_title_now,
                            exclude_game_id=self.adapter.game_id,
                        )
                        if det is not None:
                            # Instant 1-tick switch on landmark + visual confirmation (>=0.84) or title+anchor!
                            if (det.title_matched and det.score >= 0.82) or det.score >= 0.84:
                                self._auto_detect_pending_gid = None
                                self._auto_detect_pending_streak = 0
                                self._auto_switch_signal.emit(det.game_id, det.reason, det.snapshot)
                            else:
                                if self._auto_detect_pending_gid == det.game_id:
                                    self._auto_detect_pending_streak += 1
                                else:
                                    self._auto_detect_pending_gid = det.game_id
                                    self._auto_detect_pending_streak = 1
                                if self._auto_detect_pending_streak >= 2:
                                    self._auto_detect_pending_gid = None
                                    self._auto_detect_pending_streak = 0
                                    self._auto_switch_signal.emit(det.game_id, det.reason, det.snapshot)
                        else:
                            self._auto_detect_pending_gid = None
                            self._auto_detect_pending_streak = 0
                        return
                    # Grace window inside active match: keep previous snapshot & boxes rock-steady!
                    return

                # Cross-game escape hatch: if the user switched to a different livestream tab/title OR the current
                # adapter only produced a weak/suspicious match (e.g. DOTA2 false-matching LoL's green/blue bar!),
                # probe other games once per second and immediately switch when another game confirms decisively (>=0.90)!
                if (
                    self.config.auto_switch_game
                    and len(self._adapters) > 1
                    and not self._sync_busy
                    and self.config.locked_hero_id is None
                ):
                    now_chk = time.monotonic()
                    stream_changed = self._game_detected_active and not same_stream_win
                    if self.adapter.game_id == "dota2":
                        match_is_weak = snap.active_hero_confidence < 0.74 and len(snap.topbar_slots) < 6
                    elif self.adapter.game_id == "lol":
                        match_is_weak = snap.active_hero_confidence < 0.72
                    elif is_autochess:
                        n_tr_cur = sum(1 for s in snap.ability_slots if s.trait is not None)
                        match_is_weak = n_tr_cur < 2 and len(snap.item_slots) < 2
                    elif is_dbd:
                        n_pk_cur = sum(1 for s in snap.ability_slots if s.label.startswith("技能"))
                        match_is_weak = n_pk_cur < 2
                    elif self.adapter.game_id == "valorant":
                        match_is_weak = len(snap.topbar_slots) < 3 and snap.active_hero_confidence < 0.72
                    elif is_hearthstone:
                        match_is_weak = len(snap.topbar_slots) < 3 and len(snap.ability_slots) < 2
                    else:
                        match_is_weak = False

                    if (
                        (stream_changed or match_is_weak)
                        and now_chk >= self._auto_switch_cooldown_until
                        and (now_chk - self._auto_detect_last_ts) >= 0.60
                    ):
                        self._auto_detect_last_ts = now_chk
                        det_alt = detect_active_game(
                            orig_frame,
                            raw_vp,
                            self._adapters,
                            window_title=fg_title_now,
                            exclude_game_id=self.adapter.game_id,
                        )
                        if det_alt is not None and (
                            det_alt.score >= 0.88 or (det_alt.title_matched and det_alt.score >= 0.84)
                        ):
                            self._auto_detect_pending_gid = None
                            self._auto_detect_pending_streak = 0
                            self._auto_switch_signal.emit(det_alt.game_id, det_alt.reason, det_alt.snapshot)
                            return

                was_game_active = self._game_detected_active
                self._game_detected_active = True
                self._non_game_miss_streak = 0
                self._non_game_miss_start_ts = 0.0
                self._auto_detect_pending_gid = None
                self._auto_detect_pending_streak = 0
                self._standby_notified = False
                self._active_game_hwnd = fg_hwnd_now
                self._active_game_title = fg_title_now
                if not was_game_active:
                    self.status_changed.emit(f"已检测到【{self.adapter.display_name}】对局画面，技能助手自动激活")

                # Autochess (TFT / JCC): Scout-Immunity Debounce & Own-Board Persistence!
                # Rapidly scouting opponent boards (< 4.5s) NEVER flips/jumps/blinks the user's own boxes.
                if is_autochess:
                    with self._snapshot_lock:
                        stable_snap = self._stabilize_autochess_snapshot(self._snapshot, snap)
                        self._freeze_stable_slot_rects(stable_snap)
                        self._snapshot = stable_snap
                    self.anchor_updated.emit(stable_snap)
                    return

                if is_dbd:
                    with self._snapshot_lock:
                        stable_dbd = self._stabilize_dbd_snapshot(self._snapshot, snap)
                        self._freeze_stable_slot_rects(stable_dbd)
                        self._snapshot = stable_dbd
                    self.anchor_updated.emit(stable_dbd)
                    return

                if is_hearthstone:
                    with self._snapshot_lock:
                        stable_hs = self._stabilize_hearthstone_snapshot(self._snapshot, snap)
                        self._freeze_stable_slot_rects(stable_hs)
                        self._snapshot = stable_hs
                    self.anchor_updated.emit(stable_hs)
                    return

                # Temporal stabilization:
                # 1) TopBar slot consensus (skipped when user already locked this match's 10 heroes!)
                # 2) Hero switch debounce (streamer briefly clicking enemy/ally won't flip skills!)
                with self._snapshot_lock:
                    prev = self._snapshot
                    same_vp = _rects_nearly_same(prev.viewport, snap.viewport, tol=36)

                    # 1. TopBar / Teammate rolling consensus (only when TopBar is NOT manually locked)
                    if not self.config.locked_topbar_heroes:
                        if prev.viewport is not None and not same_vp:
                            self._topbar_votes.clear()
                            self._topbar_last_rects.clear()
                            self._topbar_last_vp = snap.viewport
                        if snap.viewport is not None:
                            is_lol_mode = self.adapter.game_id == "lol"
                            is_lol_pro = is_lol_mode and ("职业赛事" in (snap.source or ""))
                            # Flush TopBar votes immediately if switching between Solo-Queue LoL (队友1..4) and Pro Broadcast (蓝1..红5)
                            if is_lol_mode and self._topbar_votes and snap.topbar_slots:
                                prev_has_pro = any(k.startswith(("蓝", "红")) for k in self._topbar_votes)
                                if prev_has_pro != is_lol_pro:
                                    self._topbar_votes.clear()
                                    self._topbar_last_rects.clear()
                            # Instant match-change / video-seek flush for Dota 2 (10 TopBar) & LoL (4 teammates / 10 Pro):
                            # if multiple high-confidence slots disagree with locked winners, clear stale votes immediately!
                            if self._topbar_votes and snap.topbar_slots:
                                diff_cnt = 0
                                for s_chk in snap.topbar_slots:
                                    if s_chk.hero is None or s_chk.confidence < (0.62 if is_lol_mode else 0.78):
                                        continue
                                    vm_chk = self._topbar_votes.get(s_chk.label)
                                    if vm_chk:
                                        cur_top_hid = max(vm_chk.items(), key=lambda kv: kv[1])[0]
                                        if cur_top_hid != s_chk.hero.id:
                                            diff_cnt += 1
                                if diff_cnt >= (3 if is_lol_pro else (2 if is_lol_mode else 4)):
                                    self._topbar_votes.clear()
                                    self._topbar_last_rects.clear()

                            observed_conf = {
                                s.label: s.confidence for s in snap.topbar_slots if s.hero is not None
                            }
                            # Never decay a slot's votes when that specific slot was dead, danmaku-occluded,
                            # or only weakly observed (< 0.65 on a strongly locked Dota 2 slot)!
                            for slot_lbl, vmap in list(self._topbar_votes.items()):
                                obs_c = observed_conf.get(slot_lbl)
                                if obs_c is None:
                                    continue
                                if (not is_lol_mode) and obs_c < 0.65 and vmap and max(vmap.values()) >= 1.35:
                                    continue
                                decay = 0.82 if is_lol_mode else 0.80
                                for hid in list(vmap.keys()):
                                    vmap[hid] *= decay
                                    if vmap[hid] < 0.08:
                                        del vmap[hid]
                            rect_by_lbl = {s.label: s.rect for s in snap.topbar_slots}
                            # Anti-jump guard for solo-queue LoL 4 teammate portraits (skip in Pro Broadcast 10-slot scoreboard!)
                            if is_lol_mode and (not is_lol_pro) and self._topbar_last_rects:
                                filtered_rects: dict[str, Rect] = {}
                                for k_r, v_r in rect_by_lbl.items():
                                    prev_r = self._topbar_last_rects.get(k_r)
                                    if prev_r is None or (abs(v_r.y - prev_r.y) <= 24 and abs(v_r.x - prev_r.x) <= 24):
                                        filtered_rects[k_r] = v_r
                                if filtered_rects:
                                    self._topbar_last_rects.update(filtered_rects)
                                rect_by_lbl = dict(self._topbar_last_rects)
                            else:
                                self._topbar_last_rects.update(rect_by_lbl)
                            for s in snap.topbar_slots:
                                if s.hero is not None:
                                    vmap = self._topbar_votes.setdefault(s.label, {})
                                    # Protect already-confirmed Dota 2 TopBar heroes (alive consensus >= 1.2) from
                                    # ever being flipped by a lower-confidence dead/danmaku/flame observation!
                                    if (not is_lol_mode) and s.confidence < 0.72 and vmap:
                                        top_hid, top_sc = max(vmap.items(), key=lambda kv: kv[1])
                                        if top_sc >= 1.25 and s.hero.id != top_hid:
                                            continue
                                    vmap[s.hero.id] = min(2.4, vmap.get(s.hero.id, 0.0) + s.confidence)
                            if hasattr(self.adapter, "get_hero") and self._topbar_votes:
                                from src.core.models import AnchoredSlot

                                full_tb_rects: dict[str, Rect] = dict(self._topbar_last_rects)
                                if self.adapter.game_id == "dota2":
                                    from src.games.dota2.hud_layout import get_topbar_portrait_rects
                                    for k_r, v_r in get_topbar_portrait_rects(snap.viewport):
                                        full_tb_rects.setdefault(k_r, v_r)
                                stabilized_tb: list[AnchoredSlot] = []
                                is_val_mode = self.adapter.game_id == "valorant"
                                used_hids: set[int] = set()
                                used_ally_hids: set[int] = set()
                                used_enemy_hids: set[int] = set()
                                # Only exclude active_hero in solo-queue LoL (where topbar holds 4 teammates, not self).
                                # In Pro Esports Mode, active_hero IS one of the 10 scoreboard champions!
                                if is_lol_mode and (not is_lol_pro) and snap.active_hero is not None:
                                    used_hids.add(snap.active_hero.id)
                                slot_best = []
                                for lbl, vmap in self._topbar_votes.items():
                                    if not vmap:
                                        continue
                                    ranked = sorted(vmap.items(), key=lambda kv: -kv[1])
                                    slot_best.append((ranked[0][1], lbl, ranked))
                                slot_best.sort(reverse=True)
                                min_vscore = 0.36 if is_lol_mode else (0.40 if is_val_mode else 0.50)
                                for _, lbl, ranked in slot_best:
                                    r = rect_by_lbl.get(lbl) or full_tb_rects.get(lbl)
                                    if r is None:
                                        continue
                                    if is_val_mode:
                                        team_used = used_enemy_hids if lbl.startswith("敌方") else used_ally_hids
                                    elif is_lol_pro:
                                        team_used = used_enemy_hids if lbl.startswith("红") else used_ally_hids
                                    else:
                                        team_used = used_hids
                                    for hid, vscore in ranked:
                                        if hid in team_used or vscore < min_vscore:
                                            continue
                                        h_obj = self.adapter.get_hero(hid)
                                        if h_obj is not None:
                                            team_used.add(hid)
                                            stabilized_tb.append(
                                                AnchoredSlot(
                                                    kind="hero",
                                                    rect=r,
                                                    label=lbl,
                                                    confidence=min(0.99, vscore / 2.2),
                                                    hero=h_obj,
                                                )
                                            )
                                            break
                                if stabilized_tb:
                                    snap.topbar_slots = stabilized_tb
                                    snap.detected_match_hero_ids = [s.hero.id for s in stabilized_tb if s.hero]

                    # 2. Hero switch anti-flicker debounce (instant 250ms 1-frame switch on OCR / solid match!)
                    confirm_n = min(2, max(1, int(self.config.hero_switch_confirm_count)))
                    is_lol_pro_snap = self.adapter.game_id == "lol" and ("职业赛事" in (snap.source or ""))
                    stabilized_pool = set(snap.detected_match_hero_ids)
                    if snap.active_hero is not None:
                        in_match_dota = (
                            self.adapter.game_id == "dota2"
                            and len(stabilized_pool) >= 3
                            and snap.active_hero.id in stabilized_pool
                        )
                        if (
                            (is_lol_pro_snap and snap.active_hero_confidence >= 0.70)
                            or (self.adapter.game_id == "lol" and snap.active_hero_confidence >= 0.82)
                            or (self.adapter.game_id == "valorant" and snap.active_hero_confidence >= 0.72)
                            or (
                                self.adapter.game_id == "dota2"
                                and (
                                    "铭牌OCR" in snap.source
                                    or snap.active_hero_confidence >= 0.78
                                    or (in_match_dota and snap.active_hero_confidence >= 0.62)
                                )
                            )
                        ):
                            confirm_n = 1
                    base_prev_source = _strip_debounce_tag(prev.source)
                    if self.config.locked_hero_id is not None:
                        self._pending_hero_id = None
                        self._pending_hero_streak = 0
                    elif prev.active_hero is not None and same_vp:
                        if snap.active_hero is None:
                            if (time.monotonic() - prev.timestamp) < 5.0:
                                snap.active_hero = prev.active_hero
                                snap.active_hero_confidence = prev.active_hero_confidence
                                snap.ability_slots = prev.ability_slots
                                snap.item_slots = prev.item_slots
                                snap.inventory_slot_rects = prev.inventory_slot_rects
                                snap.source = base_prev_source
                                snap.timestamp = prev.timestamp
                                self._pending_hero_id = None
                                self._pending_hero_streak = 0
                        elif snap.active_hero.id == prev.active_hero.id:
                            self._pending_hero_id = None
                            self._pending_hero_streak = 0
                            snap.source = _strip_debounce_tag(snap.source)
                        else:
                            if self._pending_hero_id == snap.active_hero.id:
                                self._pending_hero_streak += 1
                            else:
                                self._pending_hero_id = snap.active_hero.id
                                self._pending_hero_streak = 1

                            if self._pending_hero_streak < confirm_n:
                                snap.active_hero = prev.active_hero
                                snap.active_hero_confidence = prev.active_hero_confidence
                                snap.ability_slots = prev.ability_slots
                                snap.item_slots = prev.item_slots
                                snap.inventory_slot_rects = prev.inventory_slot_rects
                                snap.source = f"{base_prev_source}(防抖中 {self._pending_hero_streak}/{confirm_n})"
                            else:
                                self._pending_hero_id = None
                                self._pending_hero_streak = 0
                                snap.source = _strip_debounce_tag(snap.source)
                                # Flush cached items immediately on confirmed hero switch
                                if hasattr(self.adapter, "_slot_cache"):
                                    self.adapter._slot_cache.invalidate_prefix("item:")

                    self._freeze_stable_slot_rects(snap)
                    self._snapshot = snap
                    # Update per-hero item slot temporal memory from bright non-CD item scans
                    # (skip in LoL Pro Esports Mode where item_slots hold all 10 players' scoreboard items!)
                    if snap.active_hero is not None and ("职业赛事" not in (snap.source or "")):
                        hid_mem = snap.active_hero.id
                        now_m = time.monotonic()
                        for it_slot in snap.item_slots:
                            if it_slot.item is not None and it_slot.confidence >= 0.70:
                                self._hero_item_memory[(hid_mem, it_slot.label)] = (now_m, it_slot.item.short_name)

                self.anchor_updated.emit(snap)
            except Exception as exc:
                self.status_changed.emit(f"定锚异常: {exc}")
            finally:
                self._anchor_busy = False
                if self._reanchor_requested:
                    self._reanchor_requested = False
                    self._reanchor_signal.emit()

        threading.Thread(target=worker, daemon=True, name="AnchorWorker").start()

    def _freeze_stable_slot_rects(self, snap: AnchorSnapshot) -> None:
        """Lock recognized slot coordinates strictly in place (0px micro-jitter!) on the same viewport.

        Once a slot's position is locked on the current game & viewport, tiny ±1..8px measurement wobble
        from HP/MP bar animation or stream compression is ignored completely. Genuine layout changes
        (fullscreen/window resize, game switch, DOTA 2 4<->5<->6 skill layout switch, or >tol movement)
        immediately unlock and re-snap to the new position!
        """
        gid = self.adapter.game_id
        vp = snap.viewport
        if vp is None or (not snap.ability_slots and not snap.item_slots and not snap.topbar_slots):
            return

        if (
            gid != self._locked_rect_game
            or self._locked_rect_vp is None
            or not _rects_nearly_same(self._locked_rect_vp, vp, tol=10)
        ):
            self._locked_slot_rects.clear()
            self._locked_rect_vp = vp
            self._locked_rect_game = gid
            self._locked_rect_ab_cnt = -1

        # In DOTA 2, switching between 4-skill, 5-skill, and 6-skill heroes shifts Q/W/E/R horizontally
        # (while inventory items & topbar portraits stay fixed!) -> unlock ability/talent/aghs keys on count change.
        if gid == "dota2":
            ab_cnt = len(snap.ability_slots)
            if self._locked_rect_ab_cnt >= 0 and ab_cnt != self._locked_rect_ab_cnt:
                for k in list(self._locked_slot_rects.keys()):
                    if k[0] in ("ability", "talents", "aghanims"):
                        del self._locked_slot_rects[k]
            self._locked_rect_ab_cnt = ab_cnt

        tol = 9 if gid in ("dota2", "lol", "valorant", "dbd") else 6

        def _snap_list(slots: list[AnchoredSlot]) -> list[AnchoredSlot]:
            out: list[AnchoredSlot] = []
            for s in slots:
                key = (s.kind, s.label)
                lk = self._locked_slot_rects.get(key)
                r = s.rect
                # In DOTA 2, keep tight 6px lock on ability/talents/aghanims so genuine 6.5u barrier/shield shifts
                # snap immediately while ±1..5px micro-jitter stays 0px locked!
                slot_tol = 6 if (gid == "dota2" and s.kind in ("ability", "talents", "aghanims")) else tol
                if (
                    lk is not None
                    and abs(r.x - lk.x) <= slot_tol
                    and abs(r.y - lk.y) <= slot_tol
                    and abs(r.w - lk.w) <= slot_tol
                    and abs(r.h - lk.h) <= slot_tol
                ):
                    if r != lk:
                        out.append(
                            AnchoredSlot(
                                kind=s.kind,
                                rect=lk,
                                label=s.label,
                                confidence=s.confidence,
                                ability=s.ability,
                                item=s.item,
                                hero=s.hero,
                                trait=s.trait,
                                augment=s.augment,
                            )
                        )
                    else:
                        out.append(s)
                else:
                    self._locked_slot_rects[key] = r
                    out.append(s)
            return out

        snap.ability_slots = _snap_list(snap.ability_slots)
        snap.item_slots = _snap_list(snap.item_slots)
        snap.topbar_slots = _snap_list(snap.topbar_slots)

        if snap.inventory_slot_rects:
            frozen_inv: list[tuple[str, Rect]] = []
            for lbl, r in snap.inventory_slot_rects:
                key = ("item", lbl)
                lk = self._locked_slot_rects.get(key)
                if (
                    lk is not None
                    and abs(r.x - lk.x) <= tol
                    and abs(r.y - lk.y) <= tol
                    and abs(r.w - lk.w) <= tol
                    and abs(r.h - lk.h) <= tol
                ):
                    frozen_inv.append((lbl, lk))
                else:
                    self._locked_slot_rects[key] = r
                    frozen_inv.append((lbl, r))
            snap.inventory_slot_rects = frozen_inv

    def _stabilize_autochess_snapshot(self, prev: AnchorSnapshot, snap: AnchorSnapshot) -> AnchorSnapshot:
        """Ultra-fast real-time stabilizer for TFT / JCC (350ms refresh, instant board switching!).

        - Follows rapid screen switches between players IMMEDIATELY (1 frame = 350ms) with ZERO stale
          cross-board trait mixing!
        - Holds previous frame ONLY for 1 single tick (350ms) when a transition/VFX flash returns 0 traits.
        - Preserves confirmed Hex Augments & Items cleanly on the same board without carrying old traits across boards.
        """
        prev_t = {s.trait.name for s in prev.ability_slots if s.trait is not None}
        cur_t = {s.trait.name for s in snap.ability_slots if s.trait is not None}
        cur_aug_slots = [s for s in snap.ability_slots if s.kind == "augment" and s.augment is not None]
        same_vp = _rects_nearly_same(prev.viewport, snap.viewport, tol=36)

        if not same_vp or not prev_t:
            self._tft_trait_drop_streak = 0
            self._tft_item_miss_streak = 0
            self._tft_hex_votes.clear()
            self._tft_hex_objs.clear()
            self._tft_trait_miss_counts.clear()
            self._tft_item_miss_counts.clear()
            self._tft_locked_aug_slots = list(cur_aug_slots)
            for s in cur_aug_slots:
                if s.augment is not None:
                    self._tft_hex_votes[s.label] = {s.augment.id: s.confidence}
                    self._tft_hex_objs[s.augment.id] = s.augment
            return snap

        # Single-frame empty transition/VFX flash -> hold prev for 1 tick (350ms) only
        if not cur_t:
            self._tft_trait_drop_streak += 1
            if self._tft_trait_drop_streak <= 1:
                return prev
            self._tft_hex_votes.clear()
            self._tft_hex_objs.clear()
            self._tft_trait_miss_counts.clear()
            self._tft_item_miss_counts.clear()
            self._tft_locked_aug_slots = list(cur_aug_slots)
            return snap

        self._tft_trait_drop_streak = 0
        inter = len(prev_t & cur_t)
        min_len = max(1, min(len(prev_t), len(cur_t)))
        is_different_board = (len(prev_t) >= 2 and (inter / min_len) < 0.45 and inter <= 1)

        # Instant board switch! Never mix old board's traits/augments/items into the newly viewed board!
        if is_different_board:
            self._tft_item_miss_streak = 0
            self._tft_hex_votes.clear()
            self._tft_hex_objs.clear()
            self._tft_trait_miss_counts.clear()
            self._tft_item_miss_counts.clear()
            self._tft_locked_aug_slots = list(cur_aug_slots)
            for s in cur_aug_slots:
                if s.augment is not None:
                    self._tft_hex_votes[s.label] = {s.augment.id: s.confidence}
                    self._tft_hex_objs[s.augment.id] = s.augment
            return snap

        # Same board: anti-flicker hold (1 tick = 220ms) for any single trait row briefly covered by VFX/numbers!
        cur_trait_by_lbl = {s.label: s for s in snap.ability_slots if s.kind == "trait" and s.trait is not None}
        prev_trait_by_lbl = {s.label: s for s in prev.ability_slots if s.kind == "trait" and s.trait is not None}
        cur_trait_names_now = {s.trait.name for s in cur_trait_by_lbl.values() if s.trait is not None}
        merged_traits: dict[str, AnchoredSlot] = dict(cur_trait_by_lbl)
        for lbl in cur_trait_by_lbl:
            self._tft_trait_miss_counts[lbl] = 0
        for lbl, ps in prev_trait_by_lbl.items():
            if lbl in merged_traits or ps.trait is None or ps.trait.name in cur_trait_names_now:
                continue
            mc = self._tft_trait_miss_counts.get(lbl, 0) + 1
            self._tft_trait_miss_counts[lbl] = mc
            if mc <= 1:
                merged_traits[lbl] = ps
                cur_trait_names_now.add(ps.trait.name)
        cur_trait_slots = [merged_traits[k] for k in sorted(merged_traits.keys(), key=lambda x: int(re.sub(r"\D", "", x) or "99"))]

        if cur_aug_slots:
            from src.core.models import AnchoredSlot

            # Update decaying consensus votes for each Hex slot (fast cap 1.45 so wrong early reads self-heal in ~0.5s!)
            for lbl in list(self._tft_hex_votes.keys()):
                vmap = self._tft_hex_votes[lbl]
                for aid in list(vmap.keys()):
                    vmap[aid] *= 0.58
                    if vmap[aid] < 0.08:
                        del vmap[aid]
            rect_by_lbl: dict[str, Rect] = {s.label: s.rect for s in self._tft_locked_aug_slots}
            for s in cur_aug_slots:
                if s.augment is None:
                    continue
                # Freeze Hex rect only within <= 3px sub-pixel jitter (never lock a 10-18px offset!)
                prev_r = rect_by_lbl.get(s.label)
                if prev_r is None or not _rects_nearly_same(prev_r, s.rect, tol=3):
                    rect_by_lbl[s.label] = s.rect
                self._tft_hex_objs[s.augment.id] = s.augment
                self._tft_hex_best_conf[s.augment.id] = max(
                    self._tft_hex_best_conf.get(s.augment.id, 0.0), float(s.confidence)
                )
                vmap = self._tft_hex_votes.setdefault(s.label, {})
                vmap[s.augment.id] = min(1.45, vmap.get(s.augment.id, 0.0) + s.confidence)

            stabilized_augs: list[AnchoredSlot] = []
            used_aids: set[str] = set()
            used_base_names: set[str] = set()
            # Keep at most max(len(cur_aug_slots), len(locked)) slots, ordered 海克斯1..3
            for lbl in sorted(rect_by_lbl.keys()):
                vmap = self._tft_hex_votes.get(lbl)
                if not vmap:
                    continue
                for aid, sc in sorted(vmap.items(), key=lambda kv: -kv[1]):
                    if aid in used_aids or aid not in self._tft_hex_objs:
                        continue
                    aug_obj = self._tft_hex_objs[aid]
                    base_n = str(getattr(aug_obj, "name", "")).rstrip("+ ").strip()
                    if base_n and base_n in used_base_names:
                        continue
                    used_aids.add(aid)
                    if base_n:
                        used_base_names.add(base_n)
                    stabilized_augs.append(
                        AnchoredSlot(
                            kind="augment",
                            rect=rect_by_lbl[lbl],
                            label=lbl,
                            confidence=min(0.99, max(0.50, self._tft_hex_best_conf.get(aid, sc / 2.0))),
                            augment=aug_obj,  # type: ignore[arg-type]
                        )
                    )
                    break
            self._tft_locked_aug_slots = stabilized_augs
            final_augs = stabilized_augs
        elif self._tft_locked_aug_slots:
            final_augs = list(self._tft_locked_aug_slots)
        else:
            final_augs = []

        # Same-board per-slot item anti-flicker (1-tick = 220ms hold so item changes refresh almost instantly!)
        cur_items_by_lbl = {s.label: s for s in snap.item_slots if s.item is not None}
        prev_items_by_lbl = {s.label: s for s in prev.item_slots if s.item is not None}
        merged_items: dict[str, AnchoredSlot] = dict(cur_items_by_lbl)
        for lbl in cur_items_by_lbl:
            self._tft_item_miss_counts[lbl] = 0
        for lbl, ps in prev_items_by_lbl.items():
            if lbl in merged_items:
                continue
            mc = self._tft_item_miss_counts.get(lbl, 0) + 1
            self._tft_item_miss_counts[lbl] = mc
            if mc <= 1:
                merged_items[lbl] = ps
        final_items = [
            merged_items[k]
            for k in sorted(merged_items.keys(), key=lambda x: (0 if x.startswith("装备") else 1, int(re.sub(r"\D", "", x) or "99")))
        ]
        self._tft_item_miss_streak = 0 if final_items else (self._tft_item_miss_streak + 1)

        return AnchorSnapshot(
            viewport=snap.viewport if snap.viewport is not None else prev.viewport,
            active_hero=None,
            active_hero_confidence=snap.active_hero_confidence,
            ability_slots=cur_trait_slots + final_augs,
            item_slots=final_items,
            topbar_slots=[],
            inventory_slot_rects=snap.inventory_slot_rects or prev.inventory_slot_rects,
            detected_match_hero_ids=[],
            source=snap.source,
            timestamp=snap.timestamp,
        )

    def _stabilize_dbd_snapshot(self, prev: AnchorSnapshot, snap: AnchorSnapshot) -> AnchorSnapshot:
        """Fast per-slot rolling consensus & instant match-switch stabilizer for 黎明杀机."""
        from src.core.models import AnchoredSlot

        same_vp = _rects_nearly_same(prev.viewport, snap.viewport, tol=36)
        # Detect instant DBD match / video-seek switch (strict >=3 high-conf perks or role flip so brief
        # weapon swings/cooldowns NEVER falsely reset votes mid-match!)
        match_changed = False
        if same_vp and prev.ability_slots and snap.ability_slots:
            prev_pids = {s.ability.internal_name for s in prev.ability_slots if s.ability is not None}
            cur_hi_pids = {s.ability.internal_name for s in snap.ability_slots if s.ability is not None and s.confidence >= 0.72}
            if len(cur_hi_pids) >= 3 and len(cur_hi_pids - prev_pids) >= 3:
                match_changed = True
            prev_is_killer = any(s.label == "杀手力量" for s in prev.item_slots)
            cur_is_killer = any(s.label == "杀手力量" for s in snap.item_slots)
            prev_has_item = any(s.label == "物品" for s in prev.item_slots)
            cur_has_item = any(s.label == "物品" for s in snap.item_slots)
            if (prev_is_killer and cur_has_item) or (prev_has_item and cur_is_killer):
                match_changed = True
            if not match_changed and prev.topbar_slots and snap.topbar_slots:
                prev_sids = {s.label: s.hero.id for s in prev.topbar_slots if s.hero is not None}
                diff_survs = sum(
                    1
                    for s in snap.topbar_slots
                    if s.hero is not None and s.confidence >= 0.80 and prev_sids.get(s.label) not in (None, s.hero.id)
                )
                if diff_survs >= 3:
                    match_changed = True

        if not same_vp or not prev.ability_slots or match_changed:
            self._dbd_perk_votes.clear()
            self._dbd_perk_objs.clear()
            self._dbd_perk_best_conf.clear()
            self._dbd_item_votes.clear()
            self._dbd_item_objs.clear()
            self._dbd_item_best_conf.clear()
            self._dbd_item_miss_counts.clear()
            self._dbd_surv_votes.clear()
            self._dbd_surv_objs.clear()
            self._dbd_surv_best_conf.clear()
            if match_changed:
                same_vp = False

        for lbl in list(self._dbd_perk_votes.keys()):
            vmap = self._dbd_perk_votes[lbl]
            for pid in list(vmap.keys()):
                vmap[pid] *= 0.62
                if vmap[pid] < 0.08:
                    del vmap[pid]

        rect_by_lbl: dict[str, Rect] = {s.label: s.rect for s in prev.ability_slots} if same_vp else {}
        for s in snap.ability_slots:
            if s.ability is None:
                continue
            # Freeze diamond perk rect only within <= 3px sub-pixel jitter (never lock an offset frame-1 diamond!)
            prev_r = rect_by_lbl.get(s.label)
            if prev_r is None or not _rects_nearly_same(prev_r, s.rect, tol=3):
                rect_by_lbl[s.label] = s.rect
            pid = s.ability.internal_name
            self._dbd_perk_objs[pid] = s.ability
            self._dbd_perk_best_conf[pid] = max(self._dbd_perk_best_conf.get(pid, 0.0), float(s.confidence))
            vmap = self._dbd_perk_votes.setdefault(s.label, {})
            vmap[pid] = min(1.65, vmap.get(pid, 0.0) + s.confidence)

        stabilized_perks: list[AnchoredSlot] = []
        used_pids: set[str] = set()
        for lbl in sorted(rect_by_lbl.keys()):
            vmap = self._dbd_perk_votes.get(lbl)
            if not vmap:
                continue
            for pid, sc in sorted(vmap.items(), key=lambda kv: -kv[1]):
                if pid in used_pids or pid not in self._dbd_perk_objs:
                    continue
                used_pids.add(pid)
                best_c = self._dbd_perk_best_conf.get(pid, min(0.99, sc / 1.5))
                stabilized_perks.append(
                    AnchoredSlot(
                        kind="ability",
                        rect=rect_by_lbl[lbl],
                        label=lbl,
                        confidence=min(0.99, max(0.50, best_c)),
                        ability=self._dbd_perk_objs[pid],  # type: ignore[arg-type]
                        shape="diamond",
                    )
                )
                break

        # Stabilize DBD bottom-left Killer Power, Secondary Power, Item & 2 Add-ons
        for lbl in list(self._dbd_item_votes.keys()):
            vmap = self._dbd_item_votes[lbl]
            decay_it = 0.25 if lbl == "杀手副力量" else 0.70
            for ikey in list(vmap.keys()):
                vmap[ikey] *= decay_it
                if vmap[ikey] < 0.08:
                    del vmap[ikey]

        item_rect_by_lbl: dict[str, Rect] = {s.label: s.rect for s in prev.item_slots} if same_vp else {}
        seen_item_lbls: set[str] = set()
        for s in snap.item_slots:
            if s.kind == "ability" and s.ability is not None:
                ikey = f"ab:{s.ability.internal_name}"
                obj = ("ability", s.ability)
            elif s.item is not None:
                ikey = f"it:{s.item.short_name}"
                obj = ("item", s.item)
            else:
                continue
            seen_item_lbls.add(s.label)
            self._dbd_item_miss_counts[s.label] = 0
            prev_ir = item_rect_by_lbl.get(s.label)
            if prev_ir is None or not _rects_nearly_same(prev_ir, s.rect, tol=14):
                item_rect_by_lbl[s.label] = s.rect
            self._dbd_item_objs[ikey] = obj
            self._dbd_item_best_conf[ikey] = max(self._dbd_item_best_conf.get(ikey, 0.0), float(s.confidence))
            vmap = self._dbd_item_votes.setdefault(s.label, {})
            cap_it = 1.2 if s.label == "杀手副力量" else 2.0
            vmap[ikey] = min(cap_it, vmap.get(ikey, 0.0) + s.confidence)

        stabilized_items: list[AnchoredSlot] = []
        used_ikeys: set[str] = set()
        for lbl in ("杀手力量", "杀手副力量", "物品", "配件1", "配件2"):
            if lbl not in item_rect_by_lbl:
                continue
            if lbl not in seen_item_lbls:
                mc = self._dbd_item_miss_counts.get(lbl, 0) + 1
                self._dbd_item_miss_counts[lbl] = mc
                if mc > 2:
                    self._dbd_item_votes.pop(lbl, None)
                    continue
            vmap = self._dbd_item_votes.get(lbl)
            if not vmap:
                continue
            for ikey, sc in sorted(vmap.items(), key=lambda kv: -kv[1]):
                if ikey in used_ikeys or ikey not in self._dbd_item_objs:
                    continue
                used_ikeys.add(ikey)
                best_ic = self._dbd_item_best_conf.get(ikey, min(0.99, sc / 1.5))
                okind, obj_val = self._dbd_item_objs[ikey]  # type: ignore[misc]
                if okind == "ability":
                    stabilized_items.append(
                        AnchoredSlot(
                            kind="ability",
                            rect=item_rect_by_lbl[lbl],
                            label=lbl,
                            confidence=min(0.99, max(0.50, best_ic)),
                            ability=obj_val,  # type: ignore[arg-type]
                        )
                    )
                else:
                    stabilized_items.append(
                        AnchoredSlot(
                            kind="item",
                            rect=item_rect_by_lbl[lbl],
                            label=lbl,
                            confidence=min(0.99, max(0.50, best_ic)),
                            item=obj_val,  # type: ignore[arg-type]
                        )
                    )
                break

        # Stabilize DBD left-side 4 Survivor portraits (keeps Survivors locked during chase/blood slashes,
        # while flushing cleanly on match switch!)
        for lbl in list(self._dbd_surv_votes.keys()):
            vmap = self._dbd_surv_votes[lbl]
            for sid in list(vmap.keys()):
                vmap[sid] *= 0.84
                if vmap[sid] < 0.08:
                    del vmap[sid]

        surv_rect_by_lbl: dict[str, Rect] = {s.label: s.rect for s in prev.topbar_slots} if same_vp else {}
        for s in snap.topbar_slots:
            if s.hero is None:
                continue
            prev_sr = surv_rect_by_lbl.get(s.label)
            if prev_sr is None or not _rects_nearly_same(prev_sr, s.rect, tol=16):
                surv_rect_by_lbl[s.label] = s.rect
            sid = s.hero.id
            self._dbd_surv_objs[sid] = s.hero
            self._dbd_surv_best_conf[sid] = max(self._dbd_surv_best_conf.get(sid, 0.0), float(s.confidence))
            vmap = self._dbd_surv_votes.setdefault(s.label, {})
            vmap[sid] = min(2.6, vmap.get(sid, 0.0) + s.confidence)

        stabilized_survs: list[AnchoredSlot] = []
        for lbl in ("逃生者1", "逃生者2", "逃生者3", "逃生者4"):
            if lbl not in surv_rect_by_lbl:
                continue
            vmap = self._dbd_surv_votes.get(lbl)
            if not vmap:
                continue
            best_sid, best_sc = max(vmap.items(), key=lambda kv: kv[1])
            if best_sid in self._dbd_surv_objs:
                best_c = self._dbd_surv_best_conf.get(best_sid, min(0.99, best_sc / 1.5))
                stabilized_survs.append(
                    AnchoredSlot(
                        kind="hero",
                        rect=surv_rect_by_lbl[lbl],
                        label=lbl,
                        confidence=min(0.99, max(0.50, best_c)),
                        hero=self._dbd_surv_objs[best_sid],  # type: ignore[arg-type]
                    )
                )

        return AnchorSnapshot(
            viewport=snap.viewport if snap.viewport is not None else prev.viewport,
            active_hero=None,
            active_hero_confidence=snap.active_hero_confidence,
            ability_slots=stabilized_perks or snap.ability_slots,
            item_slots=stabilized_items if stabilized_items else snap.item_slots,
            topbar_slots=stabilized_survs if stabilized_survs else snap.topbar_slots,
            inventory_slot_rects=snap.inventory_slot_rects or prev.inventory_slot_rects,
            detected_match_hero_ids=[],
            source=snap.source,
            timestamp=snap.timestamp,
        )

    def _stabilize_hearthstone_snapshot(self, prev: AnchorSnapshot, snap: AnchorSnapshot) -> AnchorSnapshot:
        """Fast anti-flicker stabilizer for 炉石传说 (酒馆战棋 + 传统对战/竞技场).

        - Holds Heroes & Hero Powers for up to 2 ticks (~560ms) when briefly obscured by speech bubbles
          or attack/spell animations, while refreshing immediately on mode/viewport switch.
        - Follows board minion / tavern spell changes immediately with 1-tick drop smoothing.
        """
        same_vp = _rects_nearly_same(prev.viewport, snap.viewport, tol=36)
        same_mode = (prev.source.split("·")[0] == snap.source.split("·")[0]) if (prev.source and snap.source) else False
        if not same_vp or not same_mode:
            self._hs_empty_streak = 0
            self._hs_slot_miss_counts.clear()
            return snap

        cur_total = len(snap.item_slots) + len(snap.ability_slots) + len(snap.topbar_slots)
        if cur_total == 0:
            self._hs_empty_streak += 1
            if self._hs_empty_streak <= 1:
                return prev
            self._hs_slot_miss_counts.clear()
            return snap
        self._hs_empty_streak = 0

        # Keep Heroes & Hero Powers steady through brief animations / emote bubbles (up to 2 ticks)
        def _ab_role(lbl: str) -> str:
            if "副技能" in lbl:
                return "bot_hp2" if lbl.startswith("己方") else "top_hp2"
            return "bot_hp" if lbl.startswith("己方") else ("top_hp" if lbl.startswith("敌方") else lbl)

        def _tb_role(lbl: str) -> str:
            return lbl.split("(")[0] if lbl.startswith("排行") else lbl

        cur_ab = {_ab_role(s.label): s for s in snap.ability_slots}
        merged_ab = dict(cur_ab)
        for role in cur_ab:
            self._hs_slot_miss_counts[f"ab:{role}"] = 0
        for ps in prev.ability_slots:
            role = _ab_role(ps.label)
            if role in merged_ab:
                continue
            key = f"ab:{role}"
            mc = self._hs_slot_miss_counts.get(key, 0) + 1
            self._hs_slot_miss_counts[key] = mc
            if mc <= 2:
                merged_ab[role] = ps

        cur_tb = {_tb_role(s.label): s for s in snap.topbar_slots}
        merged_tb = dict(cur_tb)
        for role in cur_tb:
            self._hs_slot_miss_counts[f"tb:{role}"] = 0
        for ps in prev.topbar_slots:
            role = _tb_role(ps.label)
            if role in merged_tb:
                continue
            key = f"tb:{role}"
            mc = self._hs_slot_miss_counts.get(key, 0) + 1
            self._hs_slot_miss_counts[key] = mc
            if mc <= 2:
                merged_tb[role] = ps

        return AnchorSnapshot(
            viewport=snap.viewport if snap.viewport is not None else prev.viewport,
            active_hero=snap.active_hero or prev.active_hero,
            active_hero_confidence=snap.active_hero_confidence,
            ability_slots=list(merged_ab.values()),
            item_slots=snap.item_slots,
            topbar_slots=list(merged_tb.values()),
            inventory_slot_rects=snap.inventory_slot_rects,
            detected_match_hero_ids=snap.detected_match_hero_ids,
            source=snap.source,
            timestamp=snap.timestamp,
        )

    def _hit_test_anchored_slots(self, px: int, py: int) -> Optional[HoverResult]:
        """0ms coordinate lookup against anchored ability & topbar slots."""
        snap = self.snapshot
        # 1. Bottom ability, Talent Tree & Aghanim's Scepter/Shard slots (highest priority)
        for slot in snap.ability_slots:
            if not slot.contains(px, py, pad=2):
                continue
            if slot.kind == "augment" and slot.augment is not None:
                return HoverResult(
                    kind="augment",
                    confidence=slot.confidence,
                    source="augment_slot",
                    anchor_rect=slot.rect,
                    augment=slot.augment,
                    slot_label=slot.label,
                )
            if slot.kind == "trait" and slot.trait is not None:
                return HoverResult(
                    kind="trait",
                    confidence=slot.confidence,
                    source="trait_slot",
                    anchor_rect=slot.rect,
                    trait=slot.trait,
                    slot_label=slot.label,
                )
            if slot.kind == "talents" and slot.hero is not None:
                return HoverResult(
                    kind="talents",
                    confidence=slot.confidence,
                    source="talents_slot",
                    anchor_rect=slot.rect,
                    hero=slot.hero,
                    slot_label=slot.label,
                )
            if slot.kind == "aghanims" and slot.hero is not None:
                return HoverResult(
                    kind="aghanims",
                    confidence=slot.confidence,
                    source="aghanims_slot",
                    anchor_rect=slot.rect,
                    hero=slot.hero,
                    slot_label=slot.label,
                )
            if slot.kind == "hero" and slot.hero is not None:
                return HoverResult(
                    kind="hero",
                    confidence=slot.confidence,
                    source="anchored_slot",
                    anchor_rect=slot.rect,
                    hero=slot.hero,
                    slot_label=slot.label,
                )
            if slot.ability is not None:
                return HoverResult(
                    kind="ability",
                    confidence=slot.confidence,
                    source="anchored_slot",
                    anchor_rect=slot.rect,
                    ability=slot.ability,
                    hero=slot.hero,
                    slot_label=slot.label,
                )
        # 2. Item / Killer Power / Add-on slots:
        # For DBD / TFT / JCC, snap.item_slots already contains the stabilized, role/same-killer-verified
        # slots shown in the overlay boxes — check them FIRST (0ms, guarantees every drawn box shows a tooltip!).
        if self.adapter.game_id in ("dbd", "tft", "jcc", "hearthstone", "valorant"):
            for slot in snap.item_slots:
                if not slot.rect.contains(px, py, pad=4):
                    continue
                if slot.kind == "ability" and slot.ability is not None:
                    return HoverResult(
                        kind="ability",
                        confidence=slot.confidence,
                        source="anchored_slot",
                        anchor_rect=slot.rect,
                        ability=slot.ability,
                        slot_label=slot.label,
                    )
                if slot.item is not None:
                    return HoverResult(
                        kind="item",
                        confidence=slot.confidence,
                        source="item_slot",
                        anchor_rect=slot.rect,
                        item=slot.item,
                        slot_label=slot.label,
                    )
        # Live on-hover single-slot item recognition (< 2ms, always uses HP-bar-calibrated 4/5/6-skill coords!)
        inv_rects = snap.inventory_slot_rects or (
            self.adapter.get_inventory_slots_for_viewport(snap.viewport)
            if snap.viewport is not None and hasattr(self.adapter, "get_inventory_slots_for_viewport")
            else []
        )
        if inv_rects and snap.viewport is not None:
            active_hid = snap.active_hero.id if snap.active_hero else None
            for lbl, rect in inv_rects:
                if rect.contains(px, py, pad=2):
                    return self._recognize_live_item_slot(lbl, rect, snap.viewport, active_hid)
        else:
            for slot in snap.item_slots:
                if slot.rect.contains(px, py, pad=2) and slot.item is not None:
                    return HoverResult(
                        kind="item",
                        confidence=slot.confidence,
                        source="item_slot",
                        anchor_rect=slot.rect,
                        item=slot.item,
                        slot_label=slot.label,
                    )
        # 3. Top bar 10 hero portraits (or DBD 4 left-side circular Survivor portraits)
        tb_pad = 4 if self.adapter.game_id == "dbd" else 2
        for slot in snap.topbar_slots:
            if slot.rect.contains(px, py, pad=tb_pad) and slot.hero is not None:
                return HoverResult(
                    kind="hero",
                    confidence=slot.confidence,
                    source="topbar_slot",
                    anchor_rect=slot.rect,
                    hero=slot.hero,
                    slot_label=slot.label,
                )
        return None

    def _recognize_live_item_slot(
        self,
        label: str,
        rect: Rect,
        viewport: Rect,
        active_hero_id: Optional[int] = None,
    ) -> Optional[HoverResult]:
        """Capture ONLY the single hovered item slot (~40x30px) and classify immediately (cooldown-immune)."""
        now = time.monotonic()
        cache_key = f"{label}:{rect.x}:{rect.y}"
        cached = self._live_item_cache.get(cache_key)
        if self._sync_busy:
            return cached[1] if cached is not None else None
        if cached is not None and (now - cached[0]) < 0.12:
            return cached[1]

        pref_short: Optional[str] = None
        if active_hero_id is not None:
            mem = self._hero_item_memory.get((active_hero_id, label))
            if mem is not None and (now - mem[0]) < 180.0:
                pref_short = mem[1]

        pad = max(2, int(round(viewport.w / 640.0)))
        grab_rect = Rect(rect.x - pad, rect.y - pad, rect.w + 2 * pad, rect.h + 2 * pad)
        patch = self.capturer.grab_rect(grab_rect)
        if patch is None:
            return None
        try:
            res = self.adapter.recognize_live_item_patch(
                patch, pad, label, rect, preferred_short=pref_short
            )
        except TypeError:
            res = self.adapter.recognize_live_item_patch(patch, pad, label, rect)

        if active_hero_id is not None and res is not None and res.item is not None:
            if res.source == "item_slot" and res.confidence >= 0.70:
                self._hero_item_memory[(active_hero_id, label)] = (now, res.item.short_name)
        self._live_item_cache[cache_key] = (now, res)
        return res

    def _hover_identity(self, res: HoverResult) -> str:
        if res.kind == "ability" and res.ability is not None:
            return f"ab:{res.ability.hero_id}:{res.ability.internal_name}"
        if res.kind == "talents" and res.hero is not None:
            return f"tal:{res.hero.id}"
        if res.kind == "augment" and res.augment is not None:
            return f"aug:{res.augment.id}"
        if res.kind == "trait" and res.trait is not None:
            return f"trait:{res.trait.id}"
        if res.kind == "aghanims" and res.hero is not None:
            return f"agh:{res.hero.id}"
        if res.kind == "item" and res.item is not None:
            return f"item:{res.item.short_name}"
        if res.kind == "hero" and res.hero is not None:
            return f"hero:{res.hero.id}"
        return ""

    def _on_cursor_moved(self, px: int, py: int) -> None:
        if not self.config.enabled or not self._video_fg_active or not self._game_detected_active:
            self._clear_hover()
            return
        hit = self._hit_test_anchored_slots(px, py)
        if hit is not None:
            key = self._hover_identity(hit)
            if key != self._last_hover_key:
                self._last_hover_key = key
                self.hover_matched.emit(hit, px, py)
            return

        # Keep live 3D champion tooltip steady while cursor remains inside that unit's body rect
        if self._last_live3d_rect is not None and self._last_live3d_rect.contains(px, py, pad=10):
            return

        # Left an anchored slot -> hide immediately
        if self._last_hover_key is not None:
            self._clear_hover()

    def _on_cursor_dwelled(self, px: int, py: int) -> None:
        if not self.config.enabled or not self._video_fg_active or not self._game_detected_active:
            self._clear_hover()
            return
        # First check anchored slots again
        hit = self._hit_test_anchored_slots(px, py)
        if hit is not None:
            key = self._hover_identity(hit)
            self._last_hover_key = key
            self._last_live3d_rect = None
            self.hover_matched.emit(hit, px, py)
            return

        snap = self.snapshot
        # Fallback: local ROI icon matching around cursor.
        # NEVER run when HUD slots are already anchored (prevents phantom popups over map/terrain in mid-screen!),
        # and even when unanchored restrict strictly to the bottom HUD band (y >= 78% of viewport)!
        if (
            not self.config.enable_roi_fallback
            or self._roi_busy
            or not self.adapter.is_data_ready()
            or bool(snap.ability_slots)
        ):
            return
        if snap.viewport is not None and py < snap.viewport.y + int(snap.viewport.h * 0.78):
            return

        # Ignore hovering over our own UI windows
        hwnd, _, _ = get_window_info_at(px, py)
        if hwnd in self._own_hwnds:
            return

        self._roi_busy = True
        pool_ids = self.config.bound_hero_ids or snap.detected_match_hero_ids or None
        active_hid = snap.active_hero.id if snap.active_hero else self.config.locked_hero_id

        def worker() -> None:
            try:
                roi_img, roi_rect = self.capturer.grab_around(px, py, size=144)
                if roi_img is None:
                    return
                res = self.adapter.match_roi_fallback(
                    roi_bgr=roi_img,
                    roi_rect=roi_rect,
                    cursor_x=px,
                    cursor_y=py,
                    candidate_hero_ids=pool_ids,
                    active_hero_id=active_hid,
                    threshold=self.config.roi_match_threshold,
                )
                if res is not None:
                    self._last_hover_key = self._hover_identity(res)
                    self.hover_matched.emit(res, px, py)
            except Exception:
                pass
            finally:
                self._roi_busy = False

        threading.Thread(target=worker, daemon=True, name="RoiFallbackWorker").start()

    def _on_cursor_left(self) -> None:
        self._clear_hover()

    def _clear_hover(self) -> None:
        self._last_live3d_rect = None
        if self._last_hover_key is not None:
            self._last_hover_key = None
            self.hover_cleared.emit()
