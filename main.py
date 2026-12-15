"""Entry point for 观赛百科助手 (DOTA 2 / 英雄联盟 / 云顶之弈 / 金铲铲 / 黎明杀机 / 无畏契约 / 炉石传说)."""

from __future__ import annotations

import sys

from src.core.capture import enable_dpi_awareness

# Must be called before creating QApplication so Win32 coordinates match physical pixels
enable_dpi_awareness()

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from src.config import AppConfig
from src.core.controller import HybridController
from src.games.base import GameAdapter
from src.games.dbd.adapter import DbdAdapter
from src.games.dota2.adapter import Dota2Adapter
from src.games.hearthstone.adapter import HearthstoneAdapter
from src.games.lol.adapter import LoLAdapter
from src.games.tft.adapter import JccAdapter, TftAdapter
from src.games.valorant.adapter import ValorantAdapter
from src.ui.control_panel import APP_BRAND_NAME, ControlPanel, create_app_icon
from src.ui.hud_debug_overlay import HudDebugOverlay
from src.ui.region_selector import RegionSelectorOverlay
from src.ui.tooltip_overlay import SkillTooltipOverlay


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_BRAND_NAME)
    app.setWindowIcon(create_app_icon())
    app.setQuitOnLastWindowClosed(False)

    config = AppConfig.load()
    adapters: dict[str, GameAdapter] = {
        "dota2": Dota2Adapter(),
        "lol": LoLAdapter(),
        "tft": TftAdapter(),
        "jcc": JccAdapter(),
        "dbd": DbdAdapter(),
        "valorant": ValorantAdapter(),
        "hearthstone": HearthstoneAdapter(),
    }
    # Fast startup: load active game synchronously (<200ms), then load the other 6 games in parallel in background!
    active_gid = config.active_game if config.active_game in adapters else "dota2"
    active_adapter = adapters[active_gid]
    if active_gid == "jcc" and config.jcc_season_key and hasattr(active_adapter, "select_season"):
        active_adapter.select_season(config.jcc_season_key)
    if not active_adapter.is_data_ready():
        active_adapter.load_local_data()
    has_local = active_adapter.is_data_ready()

    controller = HybridController(config, active_adapter, adapters=adapters)
    tooltip = SkillTooltipOverlay(opacity=config.tooltip_opacity)
    debug_overlay = HudDebugOverlay()
    region_selector = RegionSelectorOverlay()
    panel = ControlPanel(config, controller, tooltip, debug_overlay, region_selector, adapters=adapters)

    # Register our own windows so auto-viewport detection never targets our control panel
    controller.register_own_hwnd(int(panel.winId()))
    controller.register_own_hwnd(int(tooltip.winId()))
    controller.register_own_hwnd(int(debug_overlay.winId()))
    controller.register_own_hwnd(int(region_selector.winId()))

    panel.show()
    controller.start()

    # Load all other 6 game indices concurrently in the background (~300ms) so auto-switching is ready immediately!
    import threading
    from concurrent.futures import ThreadPoolExecutor

    def _bg_preload_other_games() -> None:
        others = [(gid, ad) for gid, ad in adapters.items() if gid != active_gid]

        def _load_one(pair: tuple[str, GameAdapter]) -> None:
            gid, ad = pair
            try:
                if gid == "jcc" and config.jcc_season_key and hasattr(ad, "select_season"):
                    ad.select_season(config.jcc_season_key)
                if not ad.is_data_ready():
                    ad.load_local_data()
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_load_one, others))
        # Once all 7 adapters are loaded, immediately trigger a fresh check if we haven't locked a game yet!
        controller._reanchor_signal.emit()

    threading.Thread(target=_bg_preload_other_games, daemon=True, name="BgAdapterPreload").start()

    if not has_local:
        # First launch: automatically sync official Chinese data + icons for active game
        QTimer.singleShot(300, lambda: controller.start_data_sync(force_icons=False))

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
