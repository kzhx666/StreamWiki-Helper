"""Headless cross-platform Android CV engine bridge (callable from Kotlin via Chaquopy).

Handles:
  - Automatic phone screen resolution, DPI, aspect ratio (16:9, 19.5:9, 20:9, 21:9, tablets, foldables),
    and Portrait vs Landscape live video region detection (full-screen pillarboxed landscape streams AND
    portrait half-screen Bilibili/Douyu/Huya/Douyin players!).
  - All 7 supported games (DOTA 2, LoL/ARAM, TFT, JCC, DBD, Valorant, Hearthstone) with <1s auto-switching
    and fullscreen-equivalent self-healing re-anchoring.
  - Native Android ML Kit Chinese OCR hook integration via `src.core.ocr.register_external_ocr_hook`.
  - 7-game offline Chinese encyclopedia catalog browsing & JCC returning season switching.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from src.core.capture import detect_video_canvas_rect, trim_letterbox
from src.core.game_detector import detect_active_game
from src.core.models import AnchorSnapshot, AnchoredSlot, Rect
from src.core.ocr import register_external_ocr_hook

GAME_ORDER: tuple[str, ...] = ("dota2", "lol", "tft", "jcc", "dbd", "valorant", "hearthstone")
GAME_NAMES: dict[str, str] = {
    "dota2": "DOTA 2",
    "lol": "英雄联盟 / 大乱斗",
    "tft": "云顶之弈",
    "jcc": "金铲铲之战",
    "dbd": "黎明杀机",
    "valorant": "无畏契约",
    "hearthstone": "炉石传说",
}


class MobileEngine:
    """Thread-safe mobile recognition & encyclopedia engine for Android."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._adapters: dict[str, Any] = {}
        self._loaded_gids: set[str] = set()
        self._active_gid: str = "dota2"
        self._initialized: bool = False
        self._last_screen_size: tuple[int, int] = (0, 0)
        self._miss_streak: int = 0
        self._miss_start_ts: float = 0.0
        self._last_detect_ts: float = 0.0
        self._switch_cooldown_until: float = 0.0
        self._last_heal_ts: float = 0.0
        self._game_active: bool = False
        self._last_good_payload: Optional[dict[str, Any]] = None
        self._last_good_ts: float = 0.0
        self._portrait_video_rect: Optional[Rect] = None
        self._portrait_video_screen: tuple[int, int] = (0, 0)
        self._update_lock = threading.Lock()
        self._update_state: dict[str, Any] = {
            "running": False,
            "percent": 0,
            "message": "",
            "finished": False,
            "ok": True,
            "result": None,
        }

    def init(
        self,
        data_dir: str,
        active_game: str = "dota2",
        ocr_hook: Optional[Callable[[bytes, str], str]] = None,
    ) -> str:
        os.environ["GUANSAI_DATA_DIR"] = str(data_dir)
        if ocr_hook is not None:
            register_external_ocr_hook(ocr_hook)

        from src.games.dbd.adapter import DbdAdapter
        from src.games.dota2.adapter import Dota2Adapter
        from src.games.hearthstone.adapter import HearthstoneAdapter
        from src.games.lol.adapter import LoLAdapter
        from src.games.tft.adapter import JccAdapter, TftAdapter
        from src.games.valorant.adapter import ValorantAdapter

        with self._lock:
            self._adapters = {
                "dota2": Dota2Adapter(),
                "lol": LoLAdapter(),
                "tft": TftAdapter(),
                "jcc": JccAdapter(),
                "dbd": DbdAdapter(),
                "valorant": ValorantAdapter(),
                "hearthstone": HearthstoneAdapter(),
            }
            self._active_gid = active_game if active_game in self._adapters else "dota2"
            self._loaded_gids.clear()
            self._load_one_locked(self._active_gid)
            self._initialized = True

        # Preload remaining 6 games in background so <1s auto-switch is ready immediately!
        threading.Thread(target=self._preload_remaining, daemon=True, name="MobilePreload").start()
        return json.dumps(
            {
                "ok": True,
                "active_game": self._active_gid,
                "loaded": sorted(self._loaded_gids),
            },
            ensure_ascii=False,
        )

    def _load_one_locked(self, gid: str) -> bool:
        ad = self._adapters.get(gid)
        if ad is None:
            return False
        if gid in self._loaded_gids:
            return True
        try:
            loaded = bool(ad.load_local_data())
            if loaded or ad.is_data_ready():
                self._loaded_gids.add(gid)
                return True
        except Exception:
            pass
        return False

    def _preload_remaining(self) -> None:
        for gid in GAME_ORDER:
            if gid in self._loaded_gids:
                continue
            ad = self._adapters.get(gid)
            if ad is None:
                continue
            try:
                loaded = bool(ad.load_local_data())
                if loaded or ad.is_data_ready():
                    with self._lock:
                        self._loaded_gids.add(gid)
            except Exception:
                pass

    def get_status(self) -> str:
        with self._lock:
            ready = {}
            for gid, ad in self._adapters.items():
                try:
                    ready[gid] = {
                        "name": GAME_NAMES.get(gid, gid),
                        "ready": bool(ad.is_data_ready()),
                        "loaded": gid in self._loaded_gids,
                        "version": ad.get_data_version() if hasattr(ad, "get_data_version") else "",
                    }
                except Exception:
                    ready[gid] = {"name": GAME_NAMES.get(gid, gid), "ready": False, "loaded": False, "version": ""}
            return json.dumps(
                {
                    "initialized": self._initialized,
                    "active_game": self._active_gid,
                    "games": ready,
                },
                ensure_ascii=False,
            )

    def set_active_game(self, game_id: str) -> str:
        with self._lock:
            if game_id in self._adapters:
                self._active_gid = game_id
                self._load_one_locked(game_id)
                self._adapters[game_id].reset_anchor_lock()
                self._miss_streak = 0
                self._game_active = False
                self._last_good_payload = None
            return json.dumps({"ok": True, "active_game": self._active_gid}, ensure_ascii=False)

    def reset_anchors(self) -> None:
        with self._lock:
            for ad in self._adapters.values():
                try:
                    ad.reset_anchor_lock()
                except Exception:
                    pass
            self._miss_streak = 0
            self._game_active = False
            self._last_good_payload = None
            self._portrait_video_rect = None

    @staticmethod
    def _detect_portrait_video_rect(frame_bgr: np.ndarray) -> Rect:
        """Locate the 16:9 livestream player rectangle in Portrait phone mode (Bilibili/Douyu/Huya/Douyin).

        Portrait apps render a full-width 16:9 video in the top 0%..55% of the screen (right below the
        status bar) with chat/danmaku/comments below. Detects the exact vertical video boundaries cleanly.
        """
        fh, fw = frame_bgr.shape[:2]
        full_vp = Rect(0, 0, fw, fh)
        # 1. Try universal embedded-video detector on the top 62% of the portrait screen
        top_h = min(fh, int(round(fh * 0.62)))
        top_frame = frame_bgr[:top_h, :]
        emb = detect_video_canvas_rect(top_frame, Rect(0, 0, fw, top_h), allow_embedded_crop=True)
        if emb.w >= int(fw * 0.78) and int(fw * 0.44) <= emb.h <= int(fw * 0.72):
            return emb

        # 2. Detect status-bar / top-header dark-to-video transition + 16:9 height
        gray = cv2.cvtColor(top_frame, cv2.COLOR_BGR2GRAY)
        row_std = gray.std(axis=1)
        row_mean = gray.mean(axis=1)
        exp_h = int(round(fw * 9.0 / 16.0))

        # Status bar is typically top 2.5%..6.5% of portrait screen (uniform brightness / low std)
        y_top = 0
        max_sb = min(int(fh * 0.12), max(16, int(fh * 0.08)))
        for y in range(0, max_sb):
            if float(row_std[y]) < 14.0 and (float(row_mean[y]) < 42.0 or float(row_mean[y]) > 220.0):
                y_top = y + 1
            elif y >= int(fh * 0.03) and float(row_std[y]) >= 18.0:
                break

        # Refine bottom edge around y_top + exp_h by spotting chat-area light/uniform background transition
        y_bot = min(fh, y_top + exp_h)
        best_y_top = y_top
        if y_bot + 16 < top_h:
            # Check if a bright white/light-gray chat header starts near y_bot
            search_lo = max(y_top + int(exp_h * 0.88), 32)
            search_hi = min(top_h - 4, y_top + int(exp_h * 1.18))
            for y in range(search_lo, search_hi):
                # Sharp horizontal divider or jump to uniform chat background
                if float(row_mean[y]) > 215.0 and float(row_std[y]) < 24.0:
                    y_bot = y
                    best_y_top = max(0, y_bot - exp_h)
                    break

        h_out = max(120, min(fh - best_y_top, y_bot - best_y_top))
        return Rect(0, best_y_top, fw, h_out) if h_out >= 120 else full_vp

    def _prepare_cv_plane(
        self,
        frame_bgr: np.ndarray,
        screen_w: int,
        screen_h: int,
    ) -> tuple[np.ndarray, Rect, float, float, int, int]:
        """Extract the optimal game-video plane for any phone orientation & resolution.

        Returns `(cv_bgr, cv_vp, src_scale_x, src_scale_y, crop_ox, crop_oy)` where:
          physical_x = int(round((crop_ox + cv_x / up_scale) * (screen_w / cap_w)))
          physical_y = int(round((crop_oy + cv_y / up_scale) * (screen_h / cap_h)))
        """
        cap_h, cap_w = frame_bgr.shape[:2]
        is_portrait = cap_h > cap_w
        raw_vp = Rect(0, 0, cap_w, cap_h)

        if is_portrait:
            # Portrait phone watching half-screen top video!
            v_rect = self._detect_portrait_video_rect(frame_bgr)
            if (
                self._portrait_video_rect is not None
                and self._portrait_video_screen == (screen_w, screen_h)
                and abs(v_rect.y - self._portrait_video_rect.y) <= 8
                and abs(v_rect.h - self._portrait_video_rect.h) <= 8
            ):
                v_rect = self._portrait_video_rect
            else:
                self._portrait_video_rect = v_rect
                self._portrait_video_screen = (screen_w, screen_h)
            crop = frame_bgr[v_rect.y : v_rect.y2, v_rect.x : v_rect.x2]
            ox, oy = v_rect.x, v_rect.y
        else:
            # Landscape phone (16:9 / 19.5:9 / 20:9 / 21:9 / tablet): strip black pillarboxes/letterboxes!
            tr = trim_letterbox(frame_bgr, raw_vp)
            if tr != raw_vp and tr.w >= int(cap_w * 0.55) and tr.h >= int(cap_h * 0.60):
                crop = frame_bgr[tr.y : tr.y2, tr.x : tr.x2]
                ox, oy = tr.x, tr.y
            else:
                crop = frame_bgr
                ox, oy = 0, 0

        ch, cw = crop.shape[:2]
        # Upscale small portrait crops cleanly to ~960px wide so fine HUD icons stay crisp!
        up = 1.0
        if cw < 860 and cw >= 240:
            up = 960.0 / float(cw)
            new_w = 960
            new_h = max(180, int(round(ch * up)))
            cv_bgr = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        else:
            cv_bgr = crop

        cv_h, cv_w = cv_bgr.shape[:2]
        # Scale factors from cv_bgr coords -> physical screen pixels
        sx = (float(screen_w) / float(cap_w)) / up
        sy = (float(screen_h) / float(cap_h)) / up
        return cv_bgr, Rect(0, 0, cv_w, cv_h), sx, sy, ox, oy

    @staticmethod
    def _snap_has_game(gid: str, snap: AnchorSnapshot) -> bool:
        if snap.source in ("", "not_target_game", "lol_hud_occluded", "no_data"):
            return False
        if gid in ("tft", "jcc", "dbd", "hearthstone"):
            return (len(snap.ability_slots) + len(snap.item_slots) + len(snap.topbar_slots)) > 0
        return snap.active_hero is not None

    @staticmethod
    def _serialize_slot(
        slot: AnchoredSlot,
        gid: str,
        sx: float,
        sy: float,
        ox_phys: float,
        oy_phys: float,
        screen_w: int,
        screen_h: int,
        idx: int,
    ) -> Optional[dict[str, Any]]:
        rx = max(0, min(screen_w - 4, int(round(ox_phys + slot.rect.x * sx))))
        ry = max(0, min(screen_h - 4, int(round(oy_phys + slot.rect.y * sy))))
        rw = max(8, min(screen_w - rx, int(round(slot.rect.w * sx))))
        rh = max(8, min(screen_h - ry, int(round(slot.rect.h * sy))))

        title = slot.label
        subtitle = ""
        badge = ""
        summary = ""
        details = ""
        icon_path = ""
        tags: list[str] = []

        if slot.ability is not None:
            ab = slot.ability
            title = ab.name or slot.label
            subtitle = ab.hero_name or ""
            parts: list[str] = []
            if ab.cooldowns:
                parts.append(f"CD {ab.cooldowns}")
            if ab.mana_costs:
                parts.append(f"蓝耗 {ab.mana_costs}")
            if ab.damage_type:
                parts.append(ab.damage_type)
            badge = " · ".join(parts)
            summary = ab.description or ""
            extra: list[str] = []
            if ab.special_values:
                extra.append("\n".join(f"• {sv.label}: {sv.values}" for sv in ab.special_values[:8]))
            if ab.notes:
                extra.append("\n".join(f"※ {n}" for n in ab.notes[:4] if n))
            if ab.scepter_desc:
                extra.append(f"【阿哈利姆神杖】{ab.scepter_desc}")
            if ab.shard_desc:
                extra.append(f"【阿哈利姆魔晶】{ab.shard_desc}")
            details = "\n\n".join(x for x in extra if x)
            icon_path = ab.icon_path or ""
            if ab.behavior:
                tags.append(ab.behavior)
        elif slot.item is not None:
            it = slot.item
            title = it.name or slot.label
            subtitle = it.english_name or ""
            badge = f"金币 {it.cost}" if it.cost else ""
            if it.cooldowns:
                badge = f"{badge} · CD {it.cooldowns}".strip(" ·")
            if it.mana_costs:
                badge = f"{badge} · 蓝耗 {it.mana_costs}".strip(" ·")
            summary = it.description or ""
            extra = []
            if it.stats:
                extra.append("\n".join(f"• {a}" for a in it.stats[:8] if a))
            if it.notes:
                extra.append("\n".join(f"※ {n}" for n in it.notes[:4] if n))
            details = "\n\n".join(x for x in extra if x)
            icon_path = it.icon_path or ""
        elif slot.trait is not None:
            tr = slot.trait
            title = tr.name or slot.label
            subtitle = tr.kind or "羁绊"
            badge = " / ".join(str(b[0]) for b in tr.levels) if tr.levels else ""
            summary = tr.description or ""
            extra = []
            if tr.levels:
                extra.append("\n".join(f"【{cnt}】{eff}" for cnt, eff in tr.levels))
            if tr.champions:
                c_names = [c.get("name", "") if isinstance(c, dict) else str(c) for c in tr.champions]
                extra.append(f"【所属棋子】{'、'.join(x for x in c_names if x)}")
            details = "\n\n".join(x for x in extra if x)
            icon_path = tr.icon_path or ""
        elif slot.augment is not None:
            aug = slot.augment
            title = aug.name or slot.label
            subtitle = aug.tier or "海克斯强化"
            badge = aug.tier or ""
            summary = aug.description or ""
            icon_path = aug.icon_path or ""
        elif slot.hero is not None:
            h = slot.hero
            title = h.name or slot.label
            subtitle = h.english_name or ""
            badge = h.primary_attr or h.attack_type or ""
            if slot.kind == "talents" and h.talents:
                title = f"{h.name} · 天赋树"
                summary = "\n".join(str(t) for t in h.talents if t)
            elif slot.kind == "aghanims":
                title = f"{h.name} · 神杖与魔晶"
                lines = []
                for ab in h.abilities:
                    if ab.scepter_desc:
                        lines.append(f"【神杖·{ab.name}】{ab.scepter_desc}")
                    if ab.shard_desc:
                        lines.append(f"【魔晶·{ab.name}】{ab.shard_desc}")
                summary = "\n\n".join(lines) or "该英雄暂无神杖/魔晶说明"
            else:
                if h.abilities:
                    summary = "\n".join(
                        f"• {a.name}: {(a.description or '')[:70]}"
                        for a in h.abilities[:6]
                    )
                details = "\n\n".join(
                    f"【{a.name}】\n{a.description}"
                    for a in h.abilities[:8]
                    if a.description
                )
            icon_path = h.icon_path or h.portrait_path or ""
        else:
            return None

        return {
            "id": f"{gid}_{slot.kind}_{slot.label}_{idx}",
            "kind": slot.kind,
            "label": slot.label,
            "shape": slot.shape or "rect",
            "x": rx,
            "y": ry,
            "w": rw,
            "h": rh,
            "confidence": round(float(slot.confidence), 3),
            "title": title,
            "subtitle": subtitle,
            "badge": badge,
            "summary": summary,
            "details": details,
            "icon_path": icon_path,
            "tags": tags,
        }

    def process_frame(
        self,
        rgba_bytes: bytes,
        cap_w: int,
        cap_h: int,
        screen_w: int,
        screen_h: int,
        active_game: str = "",
        auto_switch: bool = True,
        enable_topbar: bool = True,
    ) -> str:
        """Process one captured phone screen frame and return JSON overlay payload in physical screen coords."""
        t0 = time.perf_counter()
        if not self._initialized or not rgba_bytes or cap_w < 160 or cap_h < 120:
            return json.dumps({"active": False, "slots": [], "game_id": self._active_gid})

        expected_len = cap_w * cap_h * 4
        arr = np.frombuffer(rgba_bytes, dtype=np.uint8)
        if arr.size < expected_len:
            return json.dumps({"active": False, "slots": [], "game_id": self._active_gid})
        rgba = arr[:expected_len].reshape((cap_h, cap_w, 4))
        frame_bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

        with self._lock:
            if active_game and active_game in self._adapters and active_game != self._active_gid:
                self._active_gid = active_game
                self._load_one_locked(active_game)
                self._adapters[active_game].reset_anchor_lock()
                self._miss_streak = 0
                self._game_active = False

            # Detect phone rotation or resolution change (Landscape <-> Portrait / Foldable unfold!)
            if (screen_w, screen_h) != self._last_screen_size:
                self._last_screen_size = (screen_w, screen_h)
                self._portrait_video_rect = None
                for ad in self._adapters.values():
                    try:
                        ad.reset_anchor_lock()
                    except Exception:
                        pass

            gid = self._active_gid
            self._load_one_locked(gid)
            adapter = self._adapters[gid]
            loaded_adapters = {k: self._adapters[k] for k in self._loaded_gids if k in self._adapters}

        cv_bgr, cv_vp, sx, sy, ox, oy = self._prepare_cv_plane(frame_bgr, screen_w, screen_h)
        ox_phys = ox * (float(screen_w) / float(cap_w))
        oy_phys = oy * (float(screen_h) / float(cap_h))
        now = time.monotonic()

        snap = adapter.anchor_viewport(cv_bgr, cv_vp, scan_topbar=enable_topbar)
        has_game = self._snap_has_game(gid, snap)

        # Fullscreen-equivalent live self-healing re-anchor on degraded frames (throttled 1/1.5s)
        if has_game and (now - self._last_heal_ts) >= 1.5:
            degraded = False
            if gid in ("tft", "jcc"):
                degraded = sum(1 for s in snap.ability_slots if s.kind == "trait") < 2
            elif gid == "dbd":
                degraded = len(snap.ability_slots) < 3
            elif gid == "hearthstone":
                degraded = len(snap.ability_slots) == 0 and len(snap.topbar_slots) < 3
            else:
                degraded = snap.active_hero is None or snap.active_hero_confidence < 0.78
            if degraded:
                self._last_heal_ts = now
                adapter.reset_anchor_lock()
                snap_f = adapter.anchor_viewport(cv_bgr, cv_vp, scan_topbar=enable_topbar)
                n_cur = len(snap.ability_slots) + len(snap.item_slots) + len(snap.topbar_slots)
                n_new = len(snap_f.ability_slots) + len(snap_f.item_slots) + len(snap_f.topbar_slots)
                if self._snap_has_game(gid, snap_f) and (n_new, snap_f.active_hero_confidence) > (n_cur, snap.active_hero_confidence):
                    snap = snap_f

        auto_switched_reason = ""
        if not has_game:
            if self._miss_streak == 0:
                self._miss_start_ts = now
            self._miss_streak += 1
            miss_elapsed = now - self._miss_start_ts

            # Instant structural-fingerprint cross-game detection on the VERY FIRST miss (~10ms landmark gate)!
            if (
                auto_switch
                and len(loaded_adapters) > 1
                and now >= self._switch_cooldown_until
                and (now - self._last_detect_ts) >= 0.12
                and self._miss_streak >= 1
            ):
                self._last_detect_ts = now
                det = detect_active_game(
                    cv_bgr,
                    cv_vp,
                    loaded_adapters,
                    window_title="",
                    exclude_game_id=gid,
                )
                if det is not None and det.score >= 0.84:
                    with self._lock:
                        self._active_gid = det.game_id
                        gid = det.game_id
                        adapter = self._adapters[gid]
                    self._switch_cooldown_until = now + 0.5
                    self._miss_streak = 0
                    self._game_active = True
                    auto_switched_reason = det.reason
                    # Immediately run clean full pass on the newly switched game!
                    adapter.reset_anchor_lock()
                    snap = adapter.anchor_viewport(cv_bgr, cv_vp, scan_topbar=enable_topbar)
                    has_game = self._snap_has_game(gid, snap)

        if not has_game:
            # Brief anti-flicker grace during deaths/animations, but drop quickly (1.1s) when auto-switching
            # so stale boxes from a previous game NEVER linger on top of a different game!
            grace_sec = 1.1 if auto_switch else 2.5
            if (
                self._game_active
                and self._last_good_payload is not None
                and self._miss_streak < 2
                and (now - self._last_good_ts) < grace_sec
            ):
                held = dict(self._last_good_payload)
                held["held"] = True
                held["ms"] = int(round((time.perf_counter() - t0) * 1000))
                return json.dumps(held, ensure_ascii=False)
            self._game_active = False
            self._last_good_payload = None
            return json.dumps(
                {
                    "active": False,
                    "game_id": gid,
                    "game_name": GAME_NAMES.get(gid, gid),
                    "source": snap.source,
                    "slots": [],
                    "video_rect": [
                        int(round(ox_phys)),
                        int(round(oy_phys)),
                        int(round(cv_vp.w * sx)),
                        int(round(cv_vp.h * sy)),
                    ],
                    "orientation": "portrait" if cap_h > cap_w else "landscape",
                    "ms": int(round((time.perf_counter() - t0) * 1000)),
                },
                ensure_ascii=False,
            )

        self._miss_streak = 0
        self._game_active = True

        # Universal anti-jitter slot-rect position lock on the same viewport (0px bounce on phone too!)
        if not hasattr(self, "_locked_slot_rects"):
            self._locked_slot_rects: dict[tuple[str, str], Rect] = {}
            self._locked_rect_key: tuple[str, int, int, int, int] = ("", 0, 0, 0, 0)
            self._locked_rect_ab_cnt: int = -1
        cur_vp_key = (gid, int(round(ox_phys)), int(round(oy_phys)), int(round(cv_vp.w * sx)), int(round(cv_vp.h * sy)))
        if (
            cur_vp_key[0] != self._locked_rect_key[0]
            or abs(cur_vp_key[1] - self._locked_rect_key[1]) > 12
            or abs(cur_vp_key[2] - self._locked_rect_key[2]) > 12
            or abs(cur_vp_key[3] - self._locked_rect_key[3]) > 12
            or abs(cur_vp_key[4] - self._locked_rect_key[4]) > 12
        ):
            self._locked_slot_rects.clear()
            self._locked_rect_key = cur_vp_key
            self._locked_rect_ab_cnt = -1
        if gid == "dota2":
            ab_cnt = len(snap.ability_slots)
            if self._locked_rect_ab_cnt >= 0 and ab_cnt != self._locked_rect_ab_cnt:
                for k in list(self._locked_slot_rects.keys()):
                    if k[0] in ("ability", "talents", "aghanims"):
                        del self._locked_slot_rects[k]
            self._locked_rect_ab_cnt = ab_cnt
        _tol = 9 if gid in ("dota2", "lol", "valorant", "dbd") else 6
        all_raw_slots = list(snap.ability_slots) + list(snap.item_slots) + list(snap.topbar_slots)
        serialized: list[dict[str, Any]] = []
        for idx, sl in enumerate(all_raw_slots):
            k_sl = (sl.kind, sl.label)
            lk_r = self._locked_slot_rects.get(k_sl)
            r_cur = sl.rect
            slot_tol = 6 if (gid == "dota2" and sl.kind in ("ability", "talents", "aghanims")) else _tol
            if (
                lk_r is not None
                and abs(r_cur.x - lk_r.x) <= slot_tol
                and abs(r_cur.y - lk_r.y) <= slot_tol
                and abs(r_cur.w - lk_r.w) <= slot_tol
                and abs(r_cur.h - lk_r.h) <= slot_tol
            ):
                if r_cur != lk_r:
                    sl = AnchoredSlot(
                        kind=sl.kind, rect=lk_r, label=sl.label, confidence=sl.confidence,
                        ability=sl.ability, item=sl.item, hero=sl.hero, trait=sl.trait, augment=sl.augment,
                    )
            else:
                self._locked_slot_rects[k_sl] = r_cur
            item = self._serialize_slot(sl, gid, sx, sy, ox_phys, oy_phys, screen_w, screen_h, idx)
            if item is not None:
                serialized.append(item)

        payload = {
            "active": True,
            "held": False,
            "game_id": gid,
            "game_name": GAME_NAMES.get(gid, gid),
            "source": snap.source,
            "auto_switched": auto_switched_reason,
            "active_hero": snap.active_hero.name if snap.active_hero else "",
            "active_hero_conf": round(float(snap.active_hero_confidence), 3),
            "video_rect": [
                int(round(ox_phys)),
                int(round(oy_phys)),
                int(round(cv_vp.w * sx)),
                int(round(cv_vp.h * sy)),
            ],
            "orientation": "portrait" if cap_h > cap_w else "landscape",
            "slots": serialized,
            "ms": int(round((time.perf_counter() - t0) * 1000)),
        }
        self._last_good_payload = payload
        self._last_good_ts = now
        return json.dumps(payload, ensure_ascii=False)

    def get_catalog(self, game_id: str, category: str = "all", query: str = "", limit: int = 80) -> str:
        """Offline Chinese encyclopedia search across all 7 games."""
        with self._lock:
            self._load_one_locked(game_id)
            ad = self._adapters.get(game_id)
        if ad is None or not ad.is_data_ready():
            return json.dumps({"items": [], "categories": []}, ensure_ascii=False)

        q = (query or "").strip().lower()
        out: list[dict[str, Any]] = []
        cats: list[str] = []

        def _match(text: str) -> bool:
            return (not q) or (q in (text or "").lower())

        # Heroes / Agents / Survivors
        heroes = ad.list_heroes() if hasattr(ad, "list_heroes") else []
        if heroes:
            cats.append("heroes")
            if category in ("all", "heroes"):
                for h in heroes:
                    if not (_match(h.name) or _match(h.english_name)):
                        continue
                    ab_txt = "\n\n".join(
                        f"【{a.name}】\n{a.description}"
                        for a in h.abilities[:6]
                        if a.description
                    )
                    out.append({
                        "category": "heroes",
                        "title": h.name,
                        "subtitle": h.english_name,
                        "badge": h.primary_attr or "英雄/角色",
                        "summary": " / ".join(a.name for a in h.abilities[:5] if a.name),
                        "details": ab_txt,
                        "icon_path": h.icon_path or h.portrait_path or "",
                    })

        # Items / Weapons / Cards
        items = ad.list_items() if hasattr(ad, "list_items") else []
        if items:
            cats.append("items")
            if category in ("all", "items"):
                for it in items:
                    if not (_match(it.name) or _match(it.english_name) or _match(it.description)):
                        continue
                    details = "\n\n".join(
                        x for x in [
                            "\n".join(f"• {a}" for a in it.stats[:6] if a) if it.stats else "",
                            it.description or "",
                            "\n".join(f"※ {n}" for n in it.notes[:3] if n) if it.notes else "",
                        ] if x
                    )
                    out.append({
                        "category": "items",
                        "title": it.name,
                        "subtitle": it.english_name,
                        "badge": f"金币 {it.cost}" if it.cost else "装备/物品",
                        "summary": (it.description or "")[:120],
                        "details": details,
                        "icon_path": it.icon_path or "",
                    })

        # Traits (TFT/JCC)
        traits = ad.list_traits() if hasattr(ad, "list_traits") else []
        if traits:
            cats.append("traits")
            if category in ("all", "traits"):
                for tr in traits:
                    if not (_match(tr.name) or _match(tr.description)):
                        continue
                    bp = "\n".join(f"【{c}】{e}" for c, e in tr.levels)
                    c_names = [c.get("name", "") if isinstance(c, dict) else str(c) for c in tr.champions]
                    out.append({
                        "category": "traits",
                        "title": tr.name,
                        "subtitle": tr.kind or "羁绊",
                        "badge": "/".join(str(c) for c, _ in tr.levels),
                        "summary": tr.description or "",
                        "details": bp + (f"\n\n【所属棋子】{'、'.join(x for x in c_names if x)}" if c_names else ""),
                        "icon_path": tr.icon_path or "",
                    })

        # Augments (TFT/JCC/LoL ARAM)
        augs = ad.list_augments() if hasattr(ad, "list_augments") else []
        if augs:
            cats.append("augments")
            if category in ("all", "augments"):
                for a in augs:
                    if not (_match(a.name) or _match(a.description)):
                        continue
                    out.append({
                        "category": "augments",
                        "title": a.name,
                        "subtitle": a.tier or "海克斯",
                        "badge": a.tier or "",
                        "summary": a.description or "",
                        "details": a.description or "",
                        "icon_path": a.icon_path or "",
                    })

        # DBD Perks
        perks = ad.list_perks() if hasattr(ad, "list_perks") else []
        if perks:
            cats.append("perks")
            if category in ("all", "perks"):
                for pk in perks:
                    if not (_match(pk.name) or _match(pk.description)):
                        continue
                    out.append({
                        "category": "perks",
                        "title": pk.name,
                        "subtitle": pk.damage_type or "技能",
                        "badge": pk.behavior or "",
                        "summary": pk.description or "",
                        "details": pk.description or "",
                        "icon_path": pk.icon_path or "",
                    })

        return json.dumps(
            {
                "game_id": game_id,
                "categories": cats,
                "total": len(out),
                "items": out[: max(20, int(limit))],
            },
            ensure_ascii=False,
        )

    def get_jcc_seasons(self) -> str:
        with self._lock:
            self._load_one_locked("jcc")
            ad = self._adapters.get("jcc")
        if ad is None or not hasattr(ad, "list_available_seasons"):
            return json.dumps({"seasons": [], "current": ""})
        try:
            seasons = [{"key": k, "label": lbl} for k, lbl in ad.list_available_seasons()]
            cur = getattr(ad, "current_season_key", "")
            return json.dumps({"seasons": seasons, "current": cur}, ensure_ascii=False)
        except Exception:
            return json.dumps({"seasons": [], "current": ""})

    def set_jcc_season(self, season_key: str) -> str:
        with self._lock:
            self._load_one_locked("jcc")
            ad = self._adapters.get("jcc")
        if ad is None or not hasattr(ad, "select_season"):
            return json.dumps({"ok": False})
        try:
            ok = bool(ad.select_season(season_key))
            return json.dumps({"ok": ok, "season_key": season_key}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)


    def check_all_updates(self) -> str:
        """Check all 7 games' live official versions in parallel (~1.5-2.5s)."""
        from src.core.update_manager import check_all_games_updates

        with self._lock:
            adapters_snap = dict(self._adapters)
        infos = check_all_games_updates(adapters_snap)
        outdated = [i for i in infos if i.has_update]
        return json.dumps(
            {
                "ok": True,
                "outdated_count": len(outdated),
                "games": [
                    {
                        "game_id": i.game_id,
                        "game_name": i.game_name,
                        "local_version": i.local_version,
                        "has_update": i.has_update,
                        "reason": i.reason,
                        "force_icons": i.force_icons,
                    }
                    for i in infos
                ],
            },
            ensure_ascii=False,
        )

    def start_update_task(self, target_game_id: str = "", force_icons: bool = False) -> str:
        """Start background full data pull + auto-Chinese translation + hot reload for 1 or all outdated games."""
        from src.core.update_manager import sync_and_translate_game, update_all_outdated_games

        with self._update_lock:
            if self._update_state.get("running"):
                return json.dumps({"started": False, "message": "已有更新任务正在进行中"}, ensure_ascii=False)
            self._update_state = {
                "running": True,
                "percent": 2,
                "message": "正在连接官方服务器检测版本...",
                "finished": False,
                "ok": True,
                "result": None,
            }

        with self._lock:
            adapters_snap = dict(self._adapters)

        def _prog(cur: int, tot: int, msg: str) -> None:
            pct = max(1, min(99, int(round((cur / max(1, tot)) * 100))))
            with self._update_lock:
                self._update_state["percent"] = pct
                self._update_state["message"] = msg

        def _worker() -> None:
            try:
                if target_game_id == "all":
                    gids = list(adapters_snap.keys())
                    upd_list = []
                    fail_list = []
                    tr_tot = 0
                    for idx_g, gid_one in enumerate(gids):
                        def _sub_prog(c: int, t: int, m: str, _i: int = idx_g, _n: int = max(1, len(gids))) -> None:
                            pct_g = int(round(((_i + (c / max(1, t))) / _n) * 100))
                            _prog(pct_g, 100, m)
                        ok_1, msg_1, n_tr_1 = sync_and_translate_game(
                            gid_one,
                            adapters_snap[gid_one],
                            force_icons=force_icons,
                            progress_cb=_sub_prog,
                        )
                        tr_tot += n_tr_1
                        if ok_1:
                            upd_list.append(adapters_snap[gid_one].name)
                        else:
                            fail_list.append(f"{adapters_snap[gid_one].name}:{msg_1}")
                    ok = len(upd_list) > 0
                    tr_note = f"（已自动汉化 {tr_tot} 条）" if tr_tot > 0 else ""
                    msg = (
                        f"全部 {len(upd_list)}/{len(gids)} 款游戏全量同步完成{tr_note}"
                        if not fail_list
                        else f"完成 {len(upd_list)}/{len(gids)} 款{tr_note}，失败：{fail_list[0]}"
                    )
                    res_obj = {"ok": ok, "message": msg, "translated": tr_tot}
                elif target_game_id and target_game_id in adapters_snap:
                    ok, msg, n_tr = sync_and_translate_game(
                        target_game_id,
                        adapters_snap[target_game_id],
                        force_icons=force_icons,
                        progress_cb=_prog,
                    )
                    res_obj = {"ok": ok, "message": msg, "translated": n_tr, "game_id": target_game_id}
                else:
                    res_obj = update_all_outdated_games(
                        adapters_snap,
                        force_icons=force_icons,
                        progress_cb=_prog,
                    )
                    upd = res_obj.get("updated") or []
                    fail = res_obj.get("failed") or []
                    if res_obj.get("up_to_date"):
                        ok, msg = True, "全部 7 款游戏词库均已是最新版本！"
                    elif upd:
                        tr_tot = sum(int(x.get("translated", 0)) for x in upd)
                        names = "、".join(str(x.get("game_name", "")) for x in upd)
                        tr_note = f"（已自动汉化 {tr_tot} 条）" if tr_tot > 0 else ""
                        ok, msg = True, f"更新完成：{names}{tr_note}"
                    else:
                        ok, msg = False, f"更新失败：{fail[0].get('message', '网络异常') if fail else '未知错误'}"
                with self._lock:
                    for gid_k, ad_k in self._adapters.items():
                        if ad_k.is_data_ready():
                            self._loaded_gids.add(gid_k)
                with self._update_lock:
                    self._update_state = {
                        "running": False,
                        "percent": 100,
                        "message": msg,
                        "finished": True,
                        "ok": ok,
                        "result": res_obj,
                    }
            except Exception as exc:
                with self._update_lock:
                    self._update_state = {
                        "running": False,
                        "percent": 100,
                        "message": f"更新异常: {exc}",
                        "finished": True,
                        "ok": False,
                        "result": None,
                    }

        threading.Thread(target=_worker, daemon=True, name="MobileUpdateWorker").start()
        return json.dumps({"started": True, "message": "已启动后台全量更新与自动汉化"}, ensure_ascii=False)

    def get_update_progress(self) -> str:
        with self._update_lock:
            return json.dumps(self._update_state, ensure_ascii=False)


# Singleton instance used directly by Kotlin via Chaquopy
_ENGINE = MobileEngine()


def init_engine(data_dir: str, active_game: str = "dota2", ocr_hook: Any = None) -> str:
    return _ENGINE.init(data_dir, active_game=active_game, ocr_hook=ocr_hook)


def get_status() -> str:
    return _ENGINE.get_status()


def set_active_game(game_id: str) -> str:
    return _ENGINE.set_active_game(game_id)


def reset_anchors() -> None:
    _ENGINE.reset_anchors()


def process_frame(
    rgba_bytes: bytes,
    cap_w: int,
    cap_h: int,
    screen_w: int,
    screen_h: int,
    active_game: str = "",
    auto_switch: bool = True,
    enable_topbar: bool = True,
) -> str:
    return _ENGINE.process_frame(
        rgba_bytes=rgba_bytes,
        cap_w=int(cap_w),
        cap_h=int(cap_h),
        screen_w=int(screen_w),
        screen_h=int(screen_h),
        active_game=active_game,
        auto_switch=bool(auto_switch),
        enable_topbar=bool(enable_topbar),
    )


def get_catalog(game_id: str, category: str = "all", query: str = "", limit: int = 80) -> str:
    return _ENGINE.get_catalog(game_id, category=category, query=query, limit=int(limit))


def get_jcc_seasons() -> str:
    return _ENGINE.get_jcc_seasons()


def set_jcc_season(season_key: str) -> str:
    return _ENGINE.set_jcc_season(season_key)


def check_all_updates() -> str:
    return _ENGINE.check_all_updates()


def start_update_task(target_game_id: str = "", force_icons: bool = False) -> str:
    return _ENGINE.start_update_task(target_game_id=target_game_id, force_icons=bool(force_icons))


def get_update_progress() -> str:
    return _ENGINE.get_update_progress()
