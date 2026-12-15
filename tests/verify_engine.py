"""End-to-end verification suite for Dota 2 hybrid recognition, anti-cooldown, live API, and Qt UI."""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from src.core.models import HoverResult, Rect
from src.core.vision import compute_cooldown_variant, load_image_unicode
from src.games.dota2.adapter import Dota2Adapter, _select_bar_abilities
from src.games.dota2.hud_layout import build_ability_slot_rects, get_topbar_portrait_rects
from src.games.dota2.live_api import fetch_live_matches


def test_recognition_under_cooldown_and_compression(adapter: Dota2Adapter) -> None:
    heroes = adapter.list_heroes()
    assert len(heroes) >= 120, f"Expected >=120 heroes, got {len(heroes)}"

    vp = Rect(0, 0, 1920, 1080)
    rng = random.Random(42)

    # Pick 10 heroes for a simulated match (including 4-skill, 5-skill, and 6-skill heroes)
    pool = rng.sample(heroes, 10)
    tested = 0
    hero_hits = 0
    topbar_total = 0
    topbar_hits = 0
    roi_hits = 0

    for target_hero in pool[:6]:
        # Build synthetic 1920x1080 frame with noisy dark background
        frame = np.full((1080, 1920, 3), 24, dtype=np.uint8)

        # Place 10 topbar portraits (half darkened as if dead!)
        tb_rects = get_topbar_portrait_rects(vp)
        for idx, (_, r) in enumerate(tb_rects):
            h = pool[idx]
            p_img = load_image_unicode(h.portrait_path)
            if p_img is None:
                continue
            if idx % 3 == 0:
                p_img = compute_cooldown_variant(p_img)
            resized = cv2.resize(p_img, (r.w, r.h), interpolation=cv2.INTER_AREA)
            frame[r.y : r.y2, r.x : r.x2] = resized

        # Place bottom ability bar (with 50% skills heavily darkened + white countdown text!)
        _, bar_abs = _select_bar_abilities(target_hero)
        if len(bar_abs) < 4:
            continue
        ab_rects = build_ability_slot_rects(vp, len(bar_abs))
        for idx, ((_, r), ab) in enumerate(zip(ab_rects, bar_abs)):
            a_img = load_image_unicode(ab.icon_path)
            if a_img is None:
                continue
            if idx % 2 == 0:
                # Simulate cooldown darkening + countdown number overlay
                a_img = compute_cooldown_variant(a_img)
                cv2.putText(
                    a_img,
                    str(4 + idx * 3),
                    (a_img.shape[1] // 4, int(a_img.shape[0] * 0.68)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (245, 245, 245),
                    3,
                    cv2.LINE_AA,
                )
            resized = cv2.resize(a_img, (r.w, r.h), interpolation=cv2.INTER_AREA)
            frame[r.y : r.y2, r.x : r.x2] = resized

        # Simulate H.264 stream compression blur + JPEG artifacts
        _, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        stream_frame = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        t0 = time.perf_counter()
        snap = adapter.anchor_viewport(stream_frame, vp, scan_topbar=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        tested += 1
        ok_hero = snap.active_hero is not None and snap.active_hero.id == target_hero.id
        if ok_hero:
            hero_hits += 1

        tb_matched_ids = {s.hero.id for s in snap.topbar_slots if s.hero}
        expected_ids = {h.id for h in pool}
        tb_ok = len(tb_matched_ids & expected_ids)
        tb_wrong = len(tb_matched_ids - expected_ids)
        assert tb_wrong == 0, f"Unexpected false positive TopBar hero: {tb_matched_ids - expected_ids}"
        topbar_total += 10
        topbar_hits += tb_ok

        # Also test ROI fallback on the 2nd ability center
        r1 = ab_rects[1][1]
        cx, cy = r1.x + r1.w // 2, r1.y + r1.h // 2
        roi_rect = Rect(cx - 72, cy - 72, 144, 144)
        roi = stream_frame[roi_rect.y : roi_rect.y2, roi_rect.x : roi_rect.x2]
        roi_res = adapter.match_roi_fallback(roi, roi_rect, cx, cy, candidate_hero_ids=[h.id for h in pool])
        if roi_res and roi_res.ability and roi_res.ability.internal_name == bar_abs[1].internal_name:
            roi_hits += 1

        print(
            f"Hero={target_hero.name:<8} | detected={(snap.active_hero.name if snap.active_hero else 'NONE'):<8} "
            f"conf={snap.active_hero_confidence:.2f} | slots={len(snap.ability_slots)} | "
            f"topbar={tb_ok}/10 | time={elapsed_ms:.1f}ms"
        )

    print(
        f"\nSUMMARY: Bottom Hero Lock = {hero_hits}/{tested}, "
        f"TopBar Portraits = {topbar_hits}/{topbar_total}, "
        f"ROI Fallback = {roi_hits}/{tested}"
    )
    assert hero_hits == tested, f"Expected 100% hero lock, got {hero_hits}/{tested}"
    # Dead desaturated portraits are intentionally skipped to prevent false votes; all alive heroes must match
    assert topbar_hits >= int(topbar_total * 0.6), f"TopBar alive accuracy too low: {topbar_hits}/{topbar_total}"


def test_live_api() -> None:
    matches = fetch_live_matches(limit=10)
    print(f"OpenDota Live API returned {len(matches)} active matches.")
    assert len(matches) > 0
    print("Top live match:", matches[0].summary())


def test_ui_instantiation(adapter: Dota2Adapter) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from src.config import AppConfig
    from src.core.controller import HybridController
    from src.ui.control_panel import ControlPanel
    from src.ui.hud_debug_overlay import HudDebugOverlay
    from src.ui.region_selector import RegionSelectorOverlay
    from src.ui.tooltip_overlay import SkillTooltipOverlay

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    ctrl = HybridController(cfg, adapter)
    tooltip = SkillTooltipOverlay()
    debug_ov = HudDebugOverlay()
    selector = RegionSelectorOverlay()
    panel = ControlPanel(cfg, ctrl, tooltip, debug_ov, selector)

    # Render one ability card and one hero card to verify zero runtime UI errors
    hero = adapter.get_hero(1) or adapter.list_heroes()[0]
    ab = hero.abilities[0]
    tooltip.show_result(HoverResult("ability", 0.95, "anchored_slot", None, ab, hero, None, "Q"), 400, 400)
    tooltip.show_result(HoverResult("talents", 0.95, "talents_slot", None, None, hero, None, "天赋树"), 400, 400)
    tooltip.show_result(HoverResult("aghanims", 0.95, "aghanims_slot", None, None, hero, None, "神杖/魔晶"), 400, 400)
    tooltip.show_result(HoverResult("hero", 0.92, "topbar_slot", None, None, hero, None, "天辉1"), 400, 100)
    tooltip.hide()
    panel.hide()
    print("Qt UI instantiation & ability/hero tooltip rendering PASSED.")


if __name__ == "__main__":
    adapter = Dota2Adapter()
    assert adapter.load_local_data(), "Local Dota 2 data must be synced first!"
    test_recognition_under_cooldown_and_compression(adapter)
    test_live_api()
    test_ui_instantiation(adapter)
    print("\nALL VERIFICATION CHECKS PASSED!")
