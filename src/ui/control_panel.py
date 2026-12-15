"""Main dark control window and system tray integration."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QCompleter,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from src.config import AppConfig
from src.core.capture import get_cursor_pos
from src.core.controller import HybridController
from src.core.models import AbilityInfo, AnchorSnapshot, HeroInfo, HoverResult
from src.games.base import GameAdapter
from src.games.dota2.aliases import format_hero_search_label, hero_matches_query, resolve_hero_from_query
from src.games.dota2.live_api import LiveMatchInfo, fetch_live_matches
from src.games.dbd.data_sync import DbdDataStore
from src.games.lol.aliases import format_lol_hero_label, lol_hero_matches_query
from src.games.jcc.data_sync import JccDataStore
from src.games.tft.data_sync import TftDataStore
from src.ui.dbd_roster_tab import DbdRosterTab
from src.ui.hud_debug_overlay import HudDebugOverlay
from src.ui.lol_runes_tab import LoLRunesTab
from src.ui.moba_encyclopedia_tab import MobaEncyclopediaTab
from src.ui.region_selector import RegionSelectorOverlay
from src.ui.tft_roster_tab import TftRosterTab
from src.ui.tooltip_overlay import SkillTooltipOverlay
from src.ui.topbar_confirm_dialog import TopBarConfirmDialog

DARK_QSS = """
QMainWindow {
    background-color: #0B0D12;
}
QWidget {
    background-color: transparent;
    color: #E5E7EB;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QWidget#Sidebar {
    background-color: #0B0D12;
    border-right: 1px solid #1C212E;
}
QWidget#Workspace {
    background-color: #10131A;
}
QFrame#TopHeader {
    background-color: #10131A;
    border-bottom: 1px solid #1C212E;
}
QFrame#StatusFooter {
    background-color: #0D1017;
    border-top: 1px solid #1A1F2C;
}
QFrame#Card {
    background-color: #151923;
    border: 1px solid #212736;
    border-radius: 10px;
}
QFrame#SegContainer {
    background-color: #0B0D12;
    border: 1px solid #1E2433;
    border-radius: 8px;
}
QLabel#SectionTitle {
    color: #94A3B8;
    font-size: 11px;
    font-weight: 600;
}
QLabel#HeaderPill {
    background-color: #171C28;
    border: 1px solid #252C3D;
    border-radius: 10px;
    color: #94A3B8;
    font-size: 11px;
    padding: 2px 9px;
}
QPushButton {
    background-color: #1A202D;
    color: #E2E8F0;
    border: 1px solid #283044;
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #22293A;
    border-color: #3A4560;
    color: #F8FAFC;
}
QPushButton:pressed {
    background-color: #161B26;
}
QPushButton:disabled {
    background-color: #141822;
    color: #4B5563;
    border-color: #1E2432;
}
QPushButton#PrimaryBtn {
    background-color: #DFAF5B;
    border: 1px solid #E8BF74;
    color: #0D1017;
    font-weight: 700;
}
QPushButton#PrimaryBtn:hover {
    background-color: #ECC273;
    border-color: #F3D18E;
    color: #0B0D12;
}
QPushButton#PrimaryBtn:pressed {
    background-color: #C99844;
}
QPushButton#GhostBtn {
    background-color: transparent;
    border: 1px solid #252C3D;
    color: #94A3B8;
}
QPushButton#GhostBtn:hover {
    background-color: #1A202D;
    color: #E5E7EB;
    border-color: #364059;
}
QPushButton#SegBtn {
    background-color: transparent;
    border: none;
    border-radius: 6px;
    padding: 5px 13px;
    color: #8B97AD;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#SegBtn:hover {
    color: #E2E8F0;
    background-color: #151A25;
}
QPushButton#SegBtn:checked {
    background-color: #212838;
    color: #F6E3BA;
}
QLineEdit, QComboBox, QSpinBox {
    background-color: #0D1017;
    border: 1px solid #242B3B;
    border-radius: 7px;
    padding: 5px 9px;
    color: #F1F5F9;
    selection-background-color: #3A4D70;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
    border-color: #DFAF5B;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #151923;
    border: 1px solid #2A3347;
    selection-background-color: #232C3F;
    selection-color: #F6E3BA;
    color: #E5E7EB;
    outline: none;
}
QListWidget {
    background-color: #0D1017;
    border: 1px solid #202635;
    border-radius: 8px;
    padding: 4px;
    color: #E2E8F0;
    outline: none;
}
QListWidget::item {
    padding: 6px 8px;
    border-radius: 6px;
}
QListWidget::item:hover {
    background-color: #171D2A;
}
QListWidget::item:selected {
    background-color: #222B3E;
    color: #F6E3BA;
}
QCheckBox {
    spacing: 7px;
    color: #CBD5E1;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #354057;
    background-color: #0D1017;
}
QCheckBox::indicator:hover {
    border-color: #DFAF5B;
}
QCheckBox::indicator:checked {
    background-color: #DFAF5B;
    border-color: #E8BF74;
}
QProgressBar {
    background-color: #0D1017;
    border: none;
    border-radius: 3px;
    text-align: center;
    max-height: 6px;
    color: transparent;
}
QProgressBar::chunk {
    background-color: #DFAF5B;
    border-radius: 3px;
}
QScrollArea {
    background-color: transparent;
    border: none;
}
QScrollBar:vertical {
    background: transparent;
    width: 6px;
    margin: 2px 0;
}
QScrollBar::handle:vertical {
    background: #272F42;
    border-radius: 3px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #3B4660;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    height: 0;
}
QScrollBar:horizontal {
    background: transparent;
    height: 6px;
    margin: 0 2px;
}
QScrollBar::handle:horizontal {
    background: #272F42;
    border-radius: 3px;
    min-width: 28px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: none;
    width: 0;
}
QMenu {
    background-color: #151923;
    border: 1px solid #283044;
    border-radius: 8px;
    padding: 4px;
    color: #E5E7EB;
}
QMenu::item {
    padding: 6px 18px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: #222B3E;
    color: #F6E3BA;
}
QMenu::separator {
    height: 1px;
    background: #232A3A;
    margin: 4px 8px;
}
"""


APP_BRAND_NAME = "观赛百科助手"


def _resolve_asset_path(rel_path: str) -> Path:
    """Resolve bundled asset path in both development tree and PyInstaller one-file EXE."""
    import sys

    if getattr(sys, "frozen", False):
        meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        p_m = meipass / "assets" / rel_path
        if p_m.exists():
            return p_m
        p_exe = Path(sys.executable).resolve().parent / "assets" / rel_path
        if p_exe.exists():
            return p_exe
    return Path(__file__).resolve().parents[2] / "assets" / rel_path


def create_app_icon() -> QIcon:
    icon_png = _resolve_asset_path("app_icon.png")
    if icon_png.exists():
        ic = QIcon(str(icon_png))
        if not ic.isNull():
            return ic
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor("#101A2C"))
    p.setPen(QColor("#E2B463"))
    p.drawRoundedRect(3, 3, 58, 58, 14, 14)
    p.setBrush(QColor("#1A2E4C"))
    p.drawRoundedRect(12, 12, 40, 28, 6, 6)
    p.setPen(QColor("#F6E3BA"))
    font = p.font()
    font.setBold(True)
    font.setPixelSize(18)
    p.setFont(font)
    p.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, "百科")
    p.end()
    return QIcon(pm)


class ControlPanel(QMainWindow):
    """Desktop control center & system tray host."""

    live_matches_loaded = Signal(object, str)  # (list[LiveMatchInfo], error_msg)
    custom_portraits_learned = Signal(int)
    jcc_catalog_refreshed = Signal(int)

    def __init__(
        self,
        config: AppConfig,
        controller: HybridController,
        tooltip: SkillTooltipOverlay,
        debug_overlay: HudDebugOverlay,
        region_selector: RegionSelectorOverlay,
        adapters: Optional[dict[str, GameAdapter]] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.controller = controller
        self.tooltip = tooltip
        self.debug_overlay = debug_overlay
        self.region_selector = region_selector
        self.adapters: dict[str, GameAdapter] = adapters or {controller.adapter.game_id: controller.adapter}

        self._live_matches: list[LiveMatchInfo] = []
        self._selected_hero: Optional[HeroInfo] = None
        self._quitting = False

        self.setWindowTitle(f"{APP_BRAND_NAME} · DOTA 2 / 英雄联盟 / 云顶 / 金铲铲 / 黎明杀机 / 无畏契约 / 炉石传说")
        self.resize(980, 700)
        self.setMinimumSize(860, 620)
        self._icon = create_app_icon()
        self.setWindowIcon(self._icon)
        chk_png = _resolve_asset_path("check_dark.png")
        chk_rule = (
            f"\nQCheckBox::indicator:checked {{ image: url({chk_png.as_posix()}); }}\n"
            if chk_png.exists()
            else ""
        )
        self.setStyleSheet(DARK_QSS + chk_rule)

        self._build_ui()
        self._setup_tray()
        self._bind_signals()
        self._refresh_hero_list()
        self._sync_ui_from_config()

        # Preview auto-hide timer
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self.tooltip.hide)

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        # ── Left Navigation Sidebar (212px, obsidian flat) ──
        sidebar = QWidget()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(212)
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(14, 14, 14, 12)
        sb_lay.setSpacing(6)

        # Brand lockup
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        brand_ic = QLabel()
        brand_ic.setPixmap(self._icon.pixmap(30, 30))
        brand_ic.setFixedSize(30, 30)
        brand_row.addWidget(brand_ic)
        brand_txt = QLabel(
            f"<div style='font-size:15px; font-weight:700; color:#F3F4F6;'>{APP_BRAND_NAME}</div>"
            "<div style='font-size:11px; color:#64748B; margin-top:1px;'>纯绿色 · 不读内存</div>"
        )
        brand_row.addWidget(brand_txt, 1)
        sb_lay.addLayout(brand_row)

        div_top = QFrame()
        div_top.setFixedHeight(1)
        div_top.setStyleSheet("background-color: #1A1F2C;")
        sb_lay.addSpacing(4)
        sb_lay.addWidget(div_top)
        sb_lay.addSpacing(4)

        sec_games = QLabel("支持游戏")
        sec_games.setObjectName("SectionTitle")
        sec_games.setContentsMargins(6, 0, 0, 2)
        sb_lay.addWidget(sec_games)

        self._game_card_btns: dict[str, QPushButton] = {}
        self._game_meta: dict[str, tuple[str, str, str]] = {
            "dota2": ("DOTA 2", "技能 · 装备 · A杖天赋", "#E84C44"),
            "lol": ("英雄联盟", "技能 · 装备 · 符文海克斯", "#D4A84E"),
            "tft": ("云顶之弈", "羁绊 · 装备 · 海克斯", "#38BDF8"),
            "jcc": ("金铲铲之战", "返场赛季 · 半屏兼容", "#F5A623"),
            "dbd": ("黎明杀机", "技能 · 力量 · 配件人类", "#B666FA"),
            "valorant": ("无畏契约", "特工 · 技能 · 武器库", "#FF4655"),
            "hearthstone": ("炉石传说", "战棋 · 对战 · 随从技能", "#F5B841"),
        }
        for gid, (gtitle, gsub, accent) in self._game_meta.items():
            if gid not in self.adapters:
                continue
            btn = QPushButton(f"  {gtitle}\n  {gsub}")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            badge_p = _resolve_asset_path(f"badges/{gid}.png")
            if badge_p.exists():
                btn.setIcon(QIcon(str(badge_p)))
                btn.setIconSize(QSize(26, 26))
            btn.setMinimumHeight(44)
            btn.setProperty("accent", accent)
            btn.clicked.connect(lambda _chk=False, g=gid: self._select_game_by_id(g))
            self._game_card_btns[gid] = btn
            sb_lay.addWidget(btn)

        sb_lay.addStretch(1)

        # Bottom run-state toggle & subtle shortcut legend
        self._btn_toggle_run = QPushButton("●  运行中 · 点击暂停")
        self._btn_toggle_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_toggle_run.setMinimumHeight(36)
        self._btn_toggle_run.clicked.connect(self._toggle_enabled)
        sb_lay.addWidget(self._btn_toggle_run)

        hk_hint = QLabel("Ctrl+Shift+A 框选 · D 调试 · P 暂停")
        hk_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hk_hint.setStyleSheet("color: #4E5B70; font-size: 11px; padding-top: 2px;")
        sb_lay.addWidget(hk_hint)

        shell.addWidget(sidebar)

        # ── Right Contextual Workspace ──
        workspace = QWidget()
        workspace.setObjectName("Workspace")
        ws_lay = QVBoxLayout(workspace)
        ws_lay.setContentsMargins(0, 0, 0, 0)
        ws_lay.setSpacing(0)

        # Clean Top Context Header
        header = QFrame()
        header.setObjectName("TopHeader")
        header.setFixedHeight(56)
        hd_lay = QHBoxLayout(header)
        hd_lay.setContentsMargins(20, 0, 20, 0)
        hd_lay.setSpacing(10)

        self._lbl_header_icon = QLabel()
        self._lbl_header_icon.setFixedSize(24, 24)
        hd_lay.addWidget(self._lbl_header_icon)

        self._lbl_header_title = QLabel("DOTA 2")
        self._lbl_header_title.setStyleSheet("font-size: 16px; font-weight: 700; color: #F3F4F6;")
        hd_lay.addWidget(self._lbl_header_title)

        self._lbl_header_pill = QLabel("待定锚")
        self._lbl_header_pill.setObjectName("HeaderPill")
        self._lbl_header_pill.setFixedHeight(22)
        self._lbl_header_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hd_lay.addWidget(self._lbl_header_pill, 0, Qt.AlignmentFlag.AlignVCenter)

        # Inline JCC Season / Returning-Event selector (only visible when 金铲铲之战 is active)
        self._lbl_jcc_season = QLabel("赛季：")
        self._lbl_jcc_season.setStyleSheet("color: #94A3B8; font-size: 12px;")
        hd_lay.addWidget(self._lbl_jcc_season)
        self._cmb_jcc_season = QComboBox()
        self._cmb_jcc_season.setMinimumWidth(180)
        self._cmb_jcc_season.setMaximumWidth(230)
        self._cmb_jcc_season.setToolTip("随时切换金铲铲当前主赛季或返场活动赛季（如大橘大利、天选福星、画之灵等）")
        self._cmb_jcc_season.currentIndexChanged.connect(self._on_header_jcc_season_changed)
        hd_lay.addWidget(self._cmb_jcc_season)

        hd_lay.addStretch(1)

        # Contextual Segmented Pill Navigation (shows ONLY views belonging to the active game!)
        seg_frame = QFrame()
        seg_frame.setObjectName("SegContainer")
        seg_frame.setFixedHeight(34)
        self._seg_lay = QHBoxLayout(seg_frame)
        self._seg_lay.setContentsMargins(3, 3, 3, 3)
        self._seg_lay.setSpacing(2)
        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_btns: dict[int, QPushButton] = {}
        nav_defs = [
            (0, "控制中心"),
            (2, "英雄与装备图鉴"),
            (7, "英雄与装备图鉴"),
            (1, "实时对局"),
            (3, "天赋符文"),
            (4, "云顶图鉴"),
            (5, "金铲铲图鉴"),
            (6, "黎明杀机图鉴"),
            (8, "特工与武器图鉴"),
            (9, "炉石卡牌图鉴"),
        ]
        for page_idx, label in nav_defs:
            nb = QPushButton(label)
            nb.setObjectName("SegBtn")
            nb.setCheckable(True)
            nb.setCursor(Qt.CursorShape.PointingHandCursor)
            nb.clicked.connect(lambda _c=False, idx=page_idx: self._switch_page(idx))
            self._nav_group.addButton(nb, page_idx)
            self._nav_btns[page_idx] = nb
            self._seg_lay.addWidget(nb)
        hd_lay.addWidget(seg_frame, 0, Qt.AlignmentFlag.AlignVCenter)
        ws_lay.addWidget(header)

        # Page Stack
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_settings_tab())      # 0: 控制中心
        self._stack.addWidget(self._build_live_api_tab())      # 1: DOTA 2 实时对局 API
        self._dota2_wiki_tab = MobaEncyclopediaTab(
            game_id="dota2",
            get_heroes_fn=self._get_dota2_heroes,
            get_items_fn=self._get_dota2_items,
            get_neutral_abilities_fn=self._get_dota2_neutral_abilities,
            on_lock_hero=self._lock_hero_obj,
            on_unlock_hero=self._unlock_manual_hero,
            on_preview_hero=self._preview_hero_obj,
            on_preview_ability=self._preview_ability,
            on_sync_requested=self._sync_dota2_now,
            parent=self,
        )
        self._stack.addWidget(self._dota2_wiki_tab)            # 2: DOTA 2 英雄/装备/中立/野怪百科
        self._runes_tab = LoLRunesTab(
            get_trees_fn=self._get_lol_rune_trees,
            get_version_fn=self._get_lol_data_version,
            on_sync_requested=self._sync_lol_runes_now,
            parent=self,
        )
        self._stack.addWidget(self._runes_tab)                 # 3: LoL 天赋符文
        self._tft_tab = TftRosterTab(
            get_store_fn=TftDataStore.get_shared,
            on_sync_requested=self._sync_tft_now,
            title_prefix="云顶之弈",
            is_jcc=False,
            parent=self,
        )
        self._stack.addWidget(self._tft_tab)                   # 4: 云顶之弈图鉴
        self._jcc_tab = TftRosterTab(
            get_store_fn=JccDataStore.get_shared,
            on_sync_requested=self._sync_jcc_now,
            title_prefix="金铲铲之战",
            is_jcc=True,
            on_jcc_season_selected=self._switch_jcc_season,
            on_jcc_catalog_refresh=self._refresh_jcc_catalog_async,
            parent=self,
        )
        self._stack.addWidget(self._jcc_tab)                   # 5: 金铲铲图鉴
        self._dbd_tab = DbdRosterTab(
            get_store_fn=DbdDataStore.get_shared,
            on_sync_requested=self._sync_dbd_now,
            parent=self,
        )
        self._stack.addWidget(self._dbd_tab)                   # 6: 黎明杀机图鉴
        self._lol_wiki_tab = MobaEncyclopediaTab(
            game_id="lol",
            get_heroes_fn=self._get_lol_heroes,
            get_items_fn=self._get_lol_items,
            get_augments_fn=self._get_lol_augments,
            on_lock_hero=self._lock_hero_obj,
            on_unlock_hero=self._unlock_manual_hero,
            on_preview_hero=self._preview_hero_obj,
            on_preview_ability=self._preview_ability,
            on_sync_requested=self._sync_lol_runes_now,
            parent=self,
        )
        self._stack.addWidget(self._lol_wiki_tab)              # 7: LoL 英雄与装备图鉴
        self._val_wiki_tab = MobaEncyclopediaTab(
            game_id="valorant",
            get_heroes_fn=self._get_valorant_heroes,
            get_items_fn=self._get_valorant_items,
            get_skins_fn=self._get_valorant_skins,
            on_lock_hero=self._lock_hero_obj,
            on_unlock_hero=self._unlock_manual_hero,
            on_preview_hero=self._preview_hero_obj,
            on_preview_ability=self._preview_ability,
            on_sync_requested=self._sync_valorant_now,
            parent=self,
        )
        self._stack.addWidget(self._val_wiki_tab)              # 8: 无畏契约特工与武器图鉴
        self._hs_wiki_tab = MobaEncyclopediaTab(
            game_id="hearthstone",
            get_heroes_fn=self._get_hs_heroes,
            get_items_fn=self._get_hs_items,
            on_lock_hero=None,
            on_unlock_hero=None,
            on_preview_hero=self._preview_hero_obj,
            on_preview_ability=self._preview_ability,
            on_sync_requested=self._sync_hs_now,
            parent=self,
        )
        self._stack.addWidget(self._hs_wiki_tab)               # 9: 炉石传说卡牌图鉴
        ws_lay.addWidget(self._stack, 1)

        # Quiet Bottom Status Bar
        footer = QFrame()
        footer.setObjectName("StatusFooter")
        footer.setFixedHeight(28)
        ft_lay = QHBoxLayout(footer)
        ft_lay.setContentsMargins(18, 0, 18, 0)
        self._status_lbl = QLabel("就绪")
        self._status_lbl.setStyleSheet("color: #64748B; font-size: 12px;")
        ft_lay.addWidget(self._status_lbl, 1)
        ws_lay.addWidget(footer)

        shell.addWidget(workspace, 1)
        self._switch_page(0)

    def _switch_page(self, page_idx: int) -> None:
        self._stack.setCurrentIndex(page_idx)
        btn = self._nav_btns.get(page_idx)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)

    def _build_settings_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(14)

        # ── Card 1: 画面定锚与实时状态 ──
        anchor_card = QFrame()
        anchor_card.setObjectName("Card")
        ac_lay = QVBoxLayout(anchor_card)
        ac_lay.setContentsMargins(16, 14, 16, 14)
        ac_lay.setSpacing(10)

        ac_head = QHBoxLayout()
        lbl_ac = QLabel("画面定锚与状态")
        lbl_ac.setObjectName("SectionTitle")
        ac_head.addWidget(lbl_ac, 1)
        self._btn_quick_lock = QPushButton("一键锁定当前英雄")
        self._btn_quick_lock.setObjectName("GhostBtn")
        self._btn_quick_lock.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_quick_lock.clicked.connect(self._toggle_quick_lock_current_hero)
        ac_head.addWidget(self._btn_quick_lock)
        ac_lay.addLayout(ac_head)

        self._lbl_anchor_info = QLabel("等待检测直播 / 视频对局画面...")
        self._lbl_anchor_info.setWordWrap(True)
        self._lbl_anchor_info.setStyleSheet("color: #E2E8F0; font-size: 13px; line-height: 1.45;")
        ac_lay.addWidget(self._lbl_anchor_info)

        self._lbl_pool_info = QLabel("候选英雄池：自动识别")
        self._lbl_pool_info.setWordWrap(True)
        self._lbl_pool_info.setStyleSheet("color: #7E8CA3; font-size: 12px;")
        ac_lay.addWidget(self._lbl_pool_info)

        # Primary Viewport Action Bar (Single gold primary CTA + calm secondary actions)
        vp_btns = QHBoxLayout()
        vp_btns.setSpacing(8)
        self._btn_select_region = QPushButton("框选视频区域 (Ctrl+Shift+A)")
        self._btn_select_region.setObjectName("PrimaryBtn")
        self._btn_select_region.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_select_region.setMinimumHeight(34)
        self._btn_select_region.clicked.connect(self._start_region_select)
        vp_btns.addWidget(self._btn_select_region)

        self._btn_auto_vp = QPushButton("全屏固定识别")
        self._btn_auto_vp.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_auto_vp.setMinimumHeight(34)
        self._btn_auto_vp.setToolTip("直接锁定当前显示器整屏识别，绝不跳框（小窗播放可用左侧框选）")
        self._btn_auto_vp.clicked.connect(self.controller.set_fullscreen_viewport)
        vp_btns.addWidget(self._btn_auto_vp)

        self._btn_confirm_topbar = QPushButton("校准本局10英雄 (T)")
        self._btn_confirm_topbar.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_confirm_topbar.setMinimumHeight(34)
        self._btn_confirm_topbar.setToolTip("快捷键 Ctrl+Shift+T：截图放大确认本局10位英雄")
        self._btn_confirm_topbar.clicked.connect(self._open_topbar_confirm_dialog)
        vp_btns.addWidget(self._btn_confirm_topbar)
        vp_btns.addStretch(1)
        ac_lay.addLayout(vp_btns)

        # Contextual Manual Hero Lock Row (ONLY shown for DOTA 2 / LoL!)
        self._hero_lock_row_widget = QWidget()
        lock_row = QHBoxLayout(self._hero_lock_row_widget)
        lock_row.setContentsMargins(0, 4, 0, 0)
        lock_row.setSpacing(8)
        self._edit_manual_lock = QLineEdit()
        self._edit_manual_lock.setPlaceholderText("输入英雄名或简称锁定（如 PA / DF / 小牛 / 亚索 / 盲僧），回车生效...")
        self._edit_manual_lock.returnPressed.connect(self._lock_hero_from_manual_input)
        lock_row.addWidget(self._edit_manual_lock, 1)

        self._btn_manual_lock = QPushButton("锁定")
        self._btn_manual_lock.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_manual_lock.clicked.connect(self._lock_hero_from_manual_input)
        lock_row.addWidget(self._btn_manual_lock)

        self._btn_manual_unlock = QPushButton("解除")
        self._btn_manual_unlock.setObjectName("GhostBtn")
        self._btn_manual_unlock.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_manual_unlock.clicked.connect(self._unlock_manual_hero)
        lock_row.addWidget(self._btn_manual_unlock)
        ac_lay.addWidget(self._hero_lock_row_widget)

        lay.addWidget(anchor_card)

        # ── Card 2: 识别与交互设置 ──
        pref_card = QFrame()
        pref_card.setObjectName("Card")
        pf_lay = QVBoxLayout(pref_card)
        pf_lay.setContentsMargins(16, 14, 16, 14)
        pf_lay.setSpacing(12)

        lbl_pf = QLabel("识别与交互设置")
        lbl_pf.setObjectName("SectionTitle")
        pf_lay.addWidget(lbl_pf)

        # Clean Switches Row 1
        chk_row1 = QHBoxLayout()
        chk_row1.setSpacing(18)
        self._chk_debug = QCheckBox("显示定锚调试框 (Ctrl+Shift+D)")
        self._chk_debug.toggled.connect(self._on_settings_changed)
        chk_row1.addWidget(self._chk_debug)

        self._chk_fg_only = QCheckBox("仅视频/直播前台时识别")
        self._chk_fg_only.setToolTip("切出其他软件或普通网页标签自动暂停，切回视频直播页自动恢复")
        self._chk_fg_only.toggled.connect(self._on_settings_changed)
        chk_row1.addWidget(self._chk_fg_only)

        self._chk_auto_switch = QCheckBox("自动识别并切换游戏")
        self._chk_auto_switch.setToolTip(
            "切换不同游戏直播/视频时，根据画面物理HUD锚点（精准区分云顶/金铲铲/LoL/DOTA2/DBD/无畏契约/炉石）自动切换游戏模式"
        )
        self._chk_auto_switch.toggled.connect(self._on_settings_changed)
        chk_row1.addWidget(self._chk_auto_switch)

        self._chk_roi = QCheckBox("局部兜底识别")
        self._chk_roi.toggled.connect(self._on_settings_changed)
        chk_row1.addWidget(self._chk_roi)
        chk_row1.addStretch(1)
        pf_lay.addLayout(chk_row1)

        # Contextual Switches Row 2 (hidden for TFT/JCC/DBD!)
        self._chk_row2_widget = QWidget()
        chk_row2 = QHBoxLayout(self._chk_row2_widget)
        chk_row2.setContentsMargins(0, 0, 0, 0)
        chk_row2.setSpacing(18)
        self._chk_topbar = QCheckBox("自动扫描顶栏")
        self._chk_topbar.toggled.connect(self._on_settings_changed)
        chk_row2.addWidget(self._chk_topbar)

        self._chk_auto_prompt_tb = QCheckBox("框选后自动弹出10英雄确认")
        self._chk_auto_prompt_tb.toggled.connect(self._on_settings_changed)
        chk_row2.addWidget(self._chk_auto_prompt_tb)
        chk_row2.addStretch(1)
        pf_lay.addWidget(self._chk_row2_widget)

        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background-color: #1F2534;")
        pf_lay.addWidget(sep)

        # Trigger Row
        row1 = QHBoxLayout()
        row1.setSpacing(10)
        lbl_tm = QLabel("触发方式")
        lbl_tm.setStyleSheet("color: #94A3B8;")
        row1.addWidget(lbl_tm)
        self._cmb_trigger = QComboBox()
        self._cmb_trigger.addItem("鼠标悬停自动弹出", "dwell")
        self._cmb_trigger.addItem("按住热键 + 悬停弹出", "hotkey")
        self._cmb_trigger.currentIndexChanged.connect(self._on_settings_changed)
        row1.addWidget(self._cmb_trigger, 1)

        lbl_hk = QLabel("热键")
        lbl_hk.setStyleSheet("color: #94A3B8;")
        row1.addWidget(lbl_hk)
        self._cmb_hotkey = QComboBox()
        self._cmb_hotkey.setMinimumWidth(74)
        self._cmb_hotkey.addItem("Alt", 0x12)
        self._cmb_hotkey.addItem("Ctrl", 0x11)
        self._cmb_hotkey.addItem("Shift", 0x10)
        self._cmb_hotkey.currentIndexChanged.connect(self._on_settings_changed)
        row1.addWidget(self._cmb_hotkey)
        pf_lay.addLayout(row1)

        # Numeric Tuning Row
        row2 = QHBoxLayout()
        row2.setSpacing(10)
        lbl_dw = QLabel("悬停延迟(ms)")
        lbl_dw.setStyleSheet("color: #94A3B8;")
        row2.addWidget(lbl_dw)
        self._spin_dwell = QSpinBox()
        self._spin_dwell.setRange(50, 1000)
        self._spin_dwell.setSingleStep(50)
        self._spin_dwell.setFixedWidth(82)
        self._spin_dwell.valueChanged.connect(self._on_settings_changed)
        row2.addWidget(self._spin_dwell)

        lbl_an = QLabel("定锚间隔(ms)")
        lbl_an.setStyleSheet("color: #94A3B8;")
        row2.addWidget(lbl_an)
        self._spin_anchor = QSpinBox()
        self._spin_anchor.setRange(800, 5000)
        self._spin_anchor.setSingleStep(200)
        self._spin_anchor.setFixedWidth(86)
        self._spin_anchor.valueChanged.connect(self._on_settings_changed)
        row2.addWidget(self._spin_anchor)

        self._lbl_debounce = QLabel("防抖(次)")
        self._lbl_debounce.setStyleSheet("color: #94A3B8;")
        row2.addWidget(self._lbl_debounce)
        self._spin_debounce = QSpinBox()
        self._spin_debounce.setRange(1, 10)
        self._spin_debounce.setFixedWidth(68)
        self._spin_debounce.setToolTip("主播切别人视角需连续停留这么多次定锚才会切换")
        self._spin_debounce.valueChanged.connect(self._on_settings_changed)
        row2.addWidget(self._spin_debounce)
        row2.addStretch(1)
        pf_lay.addLayout(row2)

        lay.addWidget(pref_card)

        # ── Card 3: 官方数据与自动更新 ──
        sync_card = QFrame()
        sync_card.setObjectName("Card")
        s_lay = QVBoxLayout(sync_card)
        s_lay.setContentsMargins(16, 13, 16, 13)
        s_lay.setSpacing(8)

        s_top = QHBoxLayout()
        s_top.setSpacing(10)
        s_info_col = QVBoxLayout()
        s_info_col.setSpacing(3)
        lbl_db = QLabel("官方数据与同步")
        lbl_db.setObjectName("SectionTitle")
        s_info_col.addWidget(lbl_db)
        self._lbl_data_stat = QLabel("本地数据库状态：检查中...")
        self._lbl_data_stat.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        s_info_col.addWidget(self._lbl_data_stat)
        s_top.addLayout(s_info_col, 1)

        self._btn_check_all = QPushButton("全游版本检测")
        self._btn_check_all.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_check_all.clicked.connect(lambda: self.controller.check_and_update_all_games(silent=False))
        s_top.addWidget(self._btn_check_all)

        self._btn_sync = QPushButton("全量同步并汉化")
        self._btn_sync.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_sync.clicked.connect(lambda: self.controller.start_data_sync(force_icons=True))
        s_top.addWidget(self._btn_sync)
        s_lay.addLayout(s_top)

        self._chk_auto_update = QCheckBox("启动及每6小时自动监测全部 7 款游戏版本更新，全量拉取并自动汉化")
        self._chk_auto_update.setStyleSheet("color: #7E8CA3; font-size: 12px;")
        self._chk_auto_update.toggled.connect(self._on_settings_changed)
        s_lay.addWidget(self._chk_auto_update)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        s_lay.addWidget(self._progress)

        lay.addWidget(sync_card)
        lay.addStretch(1)

        scroll.setWidget(content)
        return scroll

    def _build_live_api_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(10)

        hint = QLabel(
            "通过 OpenDota 实时对局接口拉取高分局/职业赛。绑定当前观看的对局后，引擎只在【本局 10 位英雄】内匹配。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #7E8CA3; font-size: 12px;")
        lay.addWidget(hint)

        bar = QHBoxLayout()
        self._edit_live_filter = QLineEdit()
        self._edit_live_filter.setPlaceholderText("按战队名 / 职业选手名 / 英雄名筛选实时对局...")
        self._edit_live_filter.textChanged.connect(self._render_live_match_list)
        bar.addWidget(self._edit_live_filter, 1)

        self._btn_refresh_live = QPushButton("刷新实时对局")
        self._btn_refresh_live.setObjectName("PrimaryBtn")
        self._btn_refresh_live.clicked.connect(self._fetch_live_matches_async)
        bar.addWidget(self._btn_refresh_live)
        lay.addLayout(bar)

        self._list_live = QListWidget()
        lay.addWidget(self._list_live, 1)

        act_bar = QHBoxLayout()
        self._btn_bind_match = QPushButton("绑定选中对局（锁定10英雄池）")
        self._btn_bind_match.setObjectName("PrimaryBtn")
        self._btn_bind_match.clicked.connect(self._bind_selected_match)
        act_bar.addWidget(self._btn_bind_match)

        self._btn_unbind_match = QPushButton("解除对局绑定")
        self._btn_unbind_match.clicked.connect(self._unbind_match)
        act_bar.addWidget(self._btn_unbind_match)
        lay.addLayout(act_bar)

        self._lbl_bound_match = QLabel("当前未绑定实时对局")
        self._lbl_bound_match.setStyleSheet("color: #E6C15A;")
        lay.addWidget(self._lbl_bound_match)
        return tab

    def _build_hero_browser_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(10)

        top = QHBoxLayout()
        self._edit_hero_search = QLineEdit()
        self._edit_hero_search.setPlaceholderText("搜索英雄中文 / 英文 / 别名（如：PA、DF、小牛、水人、火猫、卡尔）...")
        self._edit_hero_search.textChanged.connect(self._refresh_hero_list)
        top.addWidget(self._edit_hero_search, 1)

        self._btn_unlock_hero = QPushButton("取消英雄锁定（恢复自动识别）")
        self._btn_unlock_hero.clicked.connect(lambda: self.controller.set_locked_hero(None))
        top.addWidget(self._btn_unlock_hero)
        lay.addLayout(top)

        split = QHBoxLayout()
        self._list_heroes = QListWidget()
        self._list_heroes.setFixedWidth(260)
        self._list_heroes.currentItemChanged.connect(self._on_hero_selected)
        split.addWidget(self._list_heroes)

        right = QFrame()
        right.setObjectName("Card")
        r_lay = QVBoxLayout(right)
        self._lbl_hero_detail = QLabel("在左侧选择一位英雄，可锁定为主视角或点击技能预览悬浮窗")
        self._lbl_hero_detail.setWordWrap(True)
        r_lay.addWidget(self._lbl_hero_detail)

        btn_row = QHBoxLayout()
        self._btn_lock_hero = QPushButton("锁定为主视角英雄（低画质100%兜底）")
        self._btn_lock_hero.setObjectName("PrimaryBtn")
        self._btn_lock_hero.clicked.connect(self._lock_selected_hero)
        btn_row.addWidget(self._btn_lock_hero)

        self._btn_preview_hero = QPushButton("预览英雄卡")
        self._btn_preview_hero.clicked.connect(self._preview_selected_hero)
        btn_row.addWidget(self._btn_preview_hero)
        r_lay.addLayout(btn_row)

        r_lay.addWidget(QLabel("<b style='color:#9EB2CD;'>点击下方技能按钮立即预览桌面悬浮窗效果：</b>"))
        self._ability_btn_container = QVBoxLayout()
        self._ability_btn_container.setSpacing(5)
        r_lay.addLayout(self._ability_btn_container)
        r_lay.addStretch(1)

        split.addWidget(right, 1)
        lay.addLayout(split, 1)
        return tab

    def _setup_tray(self) -> None:
        self._tray = QSystemTrayIcon(self._icon, self)
        self._tray.setToolTip(f"{APP_BRAND_NAME} · DOTA2 / LoL / 云顶 / 金铲铲 / 黎明杀机 / 无畏契约 / 炉石传说")

        menu = QMenu()
        act_show = QAction("打开控制面板", self)
        act_show.triggered.connect(self.show_and_focus)
        menu.addAction(act_show)

        act_region = QAction("框选视频区域 (Ctrl+Shift+A)", self)
        act_region.triggered.connect(self._start_region_select)
        menu.addAction(act_region)

        act_tb_confirm = QAction("截图校准本局10英雄 (Ctrl+Shift+T)", self)
        act_tb_confirm.triggered.connect(self._open_topbar_confirm_dialog)
        menu.addAction(act_tb_confirm)

        act_toggle = QAction("暂停 / 恢复识别 (Ctrl+Shift+P)", self)
        act_toggle.triggered.connect(self._toggle_enabled)
        menu.addAction(act_toggle)

        act_debug = QAction("开关 HUD 调试框 (Ctrl+Shift+D)", self)
        act_debug.triggered.connect(self._toggle_debug_hotkey)
        menu.addAction(act_debug)

        menu.addSeparator()
        act_quit = QAction("退出程序", self)
        act_quit.triggered.connect(self._quit_app)
        menu.addAction(act_quit)

        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_tray_activated)
        self._tray.show()

    def _bind_signals(self) -> None:
        self.controller.hover_matched.connect(self._on_hover_matched)
        self.controller.hover_cleared.connect(self.tooltip.hide)
        self.controller.anchor_updated.connect(self._on_anchor_updated)
        self.controller.adapter_changed.connect(self._on_adapter_changed)
        self.controller.foreground_active_changed.connect(self._on_foreground_active_changed)
        self.controller.status_changed.connect(self._status_lbl.setText)
        self.controller.sync_progress.connect(self._on_sync_progress)
        self.controller.sync_finished.connect(self._on_sync_finished)
        self.region_selector.region_selected.connect(self._on_region_selected)
        self.live_matches_loaded.connect(self._on_live_matches_loaded)
        self.custom_portraits_learned.connect(lambda _n: self._update_data_stat_label())
        self.jcc_catalog_refreshed.connect(self._on_jcc_catalog_refreshed)
        # Global hotkeys (work even when minimized to tray or watching fullscreen streams)
        self.controller.mouse.hotkey_select_region.connect(self._start_region_select)
        self.controller.mouse.hotkey_toggle_pause.connect(self._toggle_enabled)
        self.controller.mouse.hotkey_toggle_debug.connect(self._toggle_debug_hotkey)
        self.controller.mouse.hotkey_confirm_topbar.connect(self._open_topbar_confirm_dialog)

    def _update_run_toggle_style(self) -> None:
        if self.config.enabled:
            self._btn_toggle_run.setText("●  运行中 · 点击暂停")
            self._btn_toggle_run.setStyleSheet(
                "QPushButton { background-color: #0E221D; border: 1px solid #1C4A3D; border-radius: 8px; "
                "color: #6EE7B7; font-size: 12px; font-weight: 600; padding: 6px 10px; }"
                "QPushButton:hover { background-color: #132E27; border-color: #10B981; color: #A7F3D0; }"
            )
        else:
            self._btn_toggle_run.setText("●  已暂停 · 点击恢复")
            self._btn_toggle_run.setStyleSheet(
                "QPushButton { background-color: #261C0E; border: 1px solid #523A18; border-radius: 8px; "
                "color: #FCD34D; font-size: 12px; font-weight: 600; padding: 6px 10px; }"
                "QPushButton:hover { background-color: #332512; border-color: #F59E0B; color: #FEF3C7; }"
            )

    def _sync_ui_from_config(self) -> None:
        self._update_run_toggle_style()
        self._chk_debug.blockSignals(True)
        self._chk_auto_prompt_tb.blockSignals(True)
        self._chk_topbar.blockSignals(True)
        self._chk_roi.blockSignals(True)
        self._chk_fg_only.blockSignals(True)
        self._chk_auto_switch.blockSignals(True)
        self._chk_auto_update.blockSignals(True)
        self._cmb_trigger.blockSignals(True)
        self._cmb_hotkey.blockSignals(True)
        self._spin_dwell.blockSignals(True)
        self._spin_anchor.blockSignals(True)
        self._spin_debounce.blockSignals(True)

        self._chk_debug.setChecked(self.config.show_debug_overlay)
        self._chk_auto_prompt_tb.setChecked(self.config.auto_prompt_topbar_on_select)
        self._chk_topbar.setChecked(self.config.enable_topbar_scan)
        self._chk_roi.setChecked(self.config.enable_roi_fallback)
        self._chk_fg_only.setChecked(self.config.only_when_video_foreground)
        self._chk_auto_switch.setChecked(self.config.auto_switch_game)
        self._chk_auto_update.setChecked(self.config.auto_check_updates)
        idx_t = self._cmb_trigger.findData(self.config.trigger_mode)
        if idx_t >= 0:
            self._cmb_trigger.setCurrentIndex(idx_t)
        idx_k = self._cmb_hotkey.findData(self.config.hotkey_vk)
        if idx_k >= 0:
            self._cmb_hotkey.setCurrentIndex(idx_k)
        self._spin_dwell.setValue(self.config.dwell_ms)
        self._spin_anchor.setValue(self.config.anchor_interval_ms)
        self._spin_debounce.setValue(self.config.hero_switch_confirm_count)

        self._chk_debug.blockSignals(False)
        self._chk_auto_prompt_tb.blockSignals(False)
        self._chk_topbar.blockSignals(False)
        self._chk_roi.blockSignals(False)
        self._chk_fg_only.blockSignals(False)
        self._chk_auto_switch.blockSignals(False)
        self._chk_auto_update.blockSignals(False)
        self._cmb_trigger.blockSignals(False)
        self._cmb_hotkey.blockSignals(False)
        self._spin_dwell.blockSignals(False)
        self._spin_anchor.blockSignals(False)
        self._spin_debounce.blockSignals(False)

        self._sync_game_specific_ui()
        self._update_data_stat_label()
        self._update_pool_label()

    def _is_dota2(self) -> bool:
        return self.controller.adapter.game_id == "dota2"

    def _is_autochess(self) -> bool:
        return self.controller.adapter.game_id in ("tft", "jcc")

    def _is_dbd(self) -> bool:
        return self.controller.adapter.game_id == "dbd"

    def _is_valorant(self) -> bool:
        return self.controller.adapter.game_id == "valorant"

    def _is_hearthstone(self) -> bool:
        return self.controller.adapter.game_id == "hearthstone"

    def _get_valorant_heroes(self) -> list[HeroInfo]:
        ad = self.adapters.get("valorant")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_heroes()

    def _get_valorant_items(self) -> list:
        ad = self.adapters.get("valorant")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_items() if hasattr(ad, "list_items") else []

    def _get_valorant_skins(self) -> list[dict]:
        ad = self.adapters.get("valorant")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_skins() if hasattr(ad, "list_skins") else []

    def _sync_valorant_now(self) -> None:
        ad = self.adapters.get("valorant")
        if ad is None:
            return
        if self.controller.adapter is not ad:
            self.controller.switch_adapter(ad)
        self.controller.start_data_sync(force_icons=False)

    def _get_hs_heroes(self) -> list[HeroInfo]:
        ad = self.adapters.get("hearthstone")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_heroes()

    def _get_hs_items(self) -> list:
        ad = self.adapters.get("hearthstone")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_items() if hasattr(ad, "list_items") else []

    def _sync_hs_now(self) -> None:
        ad = self.adapters.get("hearthstone")
        if ad is None:
            return
        if self.controller.adapter is not ad:
            self.controller.switch_adapter(ad)
        self.controller.start_data_sync(force_icons=False)

    def _sync_dbd_now(self) -> None:
        dbd_ad = self.adapters.get("dbd")
        if dbd_ad is None:
            return
        if self.controller.adapter is not dbd_ad:
            self.controller.switch_adapter(dbd_ad)
        self.controller.start_data_sync(force_icons=False)

    def _sync_tft_now(self) -> None:
        tft_ad = self.adapters.get("tft")
        if tft_ad is None:
            return
        if self.controller.adapter is not tft_ad:
            self.controller.switch_adapter(tft_ad)
        self.controller.start_data_sync(force_icons=False)

    def _sync_jcc_now(self) -> None:
        jcc_ad = self.adapters.get("jcc")
        if jcc_ad is None:
            return
        if self.controller.adapter is not jcc_ad:
            self.controller.switch_adapter(jcc_ad)
        self.controller.start_data_sync(force_icons=False)

    def _switch_jcc_season(self, season_key: str) -> None:
        jcc_ad = self.adapters.get("jcc")
        if jcc_ad is None or not season_key:
            return
        if hasattr(jcc_ad, "get_active_season_key") and jcc_ad.get_active_season_key() == season_key and self.controller.adapter is jcc_ad:
            return
        self.controller.switch_jcc_season(season_key, jcc_adapter=jcc_ad)

    def _on_header_jcc_season_changed(self) -> None:
        key = str(self._cmb_jcc_season.currentData() or "")
        if key:
            self._switch_jcc_season(key)

    def _refresh_jcc_season_selectors(self) -> None:
        st = JccDataStore.get_shared()
        seasons = st.list_seasons(limit=24)
        self._cmb_jcc_season.blockSignals(True)
        self._cmb_jcc_season.clear()
        for entry in seasons:
            cached = " ✓" if st.is_season_cached(entry.key) else ""
            self._cmb_jcc_season.addItem(f"{entry.display_label()}{cached}", entry.key)
        idx = self._cmb_jcc_season.findData(st.active_season_key)
        if idx >= 0:
            self._cmb_jcc_season.setCurrentIndex(idx)
        self._cmb_jcc_season.blockSignals(False)
        if hasattr(self, "_jcc_tab"):
            self._jcc_tab.refresh_season_dropdown()

    def _refresh_jcc_catalog_async(self) -> None:
        self._status_lbl.setText("正在联网获取金铲铲官方最新主赛季与返场活动目录...")

        def _worker() -> None:
            entries = JccDataStore.get_shared().refresh_catalog()
            self.jcc_catalog_refreshed.emit(len(entries))

        threading.Thread(target=_worker, daemon=True, name="JccCatalogWorker").start()

    def _on_jcc_catalog_refreshed(self, count: int) -> None:
        self._refresh_jcc_season_selectors()
        if count > 0:
            live = [e.name for e in JccDataStore.get_shared().list_seasons(8) if e.is_live_tab]
            live_str = f"（当前热门/返场：{'、'.join(live)}）" if live else ""
            self._status_lbl.setText(f"已刷新金铲铲官方赛季目录（共 {count} 个赛季/返场模式）{live_str}")
        else:
            self._status_lbl.setText("刷新金铲铲赛季目录失败，请检查网络连接")

    def _get_dota2_heroes(self) -> list[HeroInfo]:
        ad = self.adapters.get("dota2")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_heroes()

    def _get_dota2_items(self) -> list:
        ad = self.adapters.get("dota2")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_items() if hasattr(ad, "list_items") else []

    def _get_dota2_neutral_abilities(self) -> list[AbilityInfo]:
        ad = self.adapters.get("dota2")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_neutral_abilities() if hasattr(ad, "list_neutral_abilities") else []

    def _sync_dota2_now(self) -> None:
        ad = self.adapters.get("dota2")
        if ad is None:
            return
        if self.controller.adapter is not ad:
            self.controller.switch_adapter(ad)
        self.controller.start_data_sync(force_icons=False)

    def _get_lol_heroes(self) -> list[HeroInfo]:
        ad = self.adapters.get("lol")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_heroes()

    def _get_lol_items(self) -> list:
        ad = self.adapters.get("lol")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_items() if hasattr(ad, "list_items") else []

    def _get_lol_augments(self) -> list:
        ad = self.adapters.get("lol")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_augments() if hasattr(ad, "list_augments") else []

    def _lock_hero_obj(self, hero: HeroInfo) -> None:
        self.controller.set_locked_hero(hero.id)
        self._update_pool_label()
        self._status_lbl.setText(f"已强制锁定主视角英雄：{hero.name}")

    def _preview_hero_obj(self, hero: HeroInfo) -> None:
        px, py = get_cursor_pos()
        res = HoverResult(kind="hero", confidence=1.0, source="preview", hero=hero, slot_label="图鉴预览")
        self.tooltip.show_result(res, px, py)
        self._preview_timer.start(4500)

    def _get_lol_rune_trees(self) -> list[dict]:
        ad = self.adapters.get("lol")
        if ad is None:
            return []
        if not ad.list_heroes() and ad.is_data_ready():
            ad.load_local_data()
        return ad.list_rune_trees() if hasattr(ad, "list_rune_trees") else []

    def _get_lol_data_version(self) -> str:
        ad = self.adapters.get("lol")
        if ad is None:
            return ""
        return ad.get_data_version() if hasattr(ad, "get_data_version") else ""

    def _sync_lol_runes_now(self) -> None:
        lol_ad = self.adapters.get("lol")
        if lol_ad is None:
            return
        if self.controller.adapter is not lol_ad:
            self.controller.switch_adapter(lol_ad)
        self.controller.start_data_sync(force_icons=True)

    def _format_hero_label(self, h: HeroInfo) -> str:
        if self._is_dota2():
            return format_hero_search_label(h)
        if self._is_autochess():
            return f"{h.name} ({h.primary_attr})"
        return format_lol_hero_label(h)

    def _hero_matches(self, h: HeroInfo, kw: str) -> bool:
        if self._is_dota2():
            return hero_matches_query(h, kw)
        if self._is_autochess():
            q = kw.strip().lower()
            return (not q) or (q in f"{h.name} {h.english_name} {h.primary_attr}".lower())
        return lol_hero_matches_query(h, kw)

    def _select_game_by_id(self, gid: str) -> None:
        target = self.adapters.get(gid)
        if target is not None and target is not self.controller.adapter:
            self.controller.switch_adapter(target)

    def _on_adapter_changed(self, _gid: str) -> None:
        self._edit_manual_lock.clear()
        self._sync_game_specific_ui()
        self._refresh_hero_list()
        self._update_data_stat_label()
        self._update_pool_label()

    def _sync_game_specific_ui(self) -> None:
        cur_gid = self.controller.adapter.game_id
        is_d2 = self._is_dota2()
        is_ac = self._is_autochess()
        is_jcc = cur_gid == "jcc"
        is_dbd = self._is_dbd()
        is_val = self._is_valorant()
        is_hs = self._is_hearthstone()
        is_moba = not is_ac and not is_dbd and not is_hs

        # Update top workspace header icon + title
        gtitle, _gsub, gacc = self._game_meta.get(cur_gid, (self.controller.adapter.display_name, "", "#DFAF5B"))
        self._lbl_header_title.setText(gtitle)
        badge_p = _resolve_asset_path(f"badges/{cur_gid}.png")
        if badge_p.exists():
            pm = QPixmap(str(badge_p)).scaled(
                24, 24, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self._lbl_header_icon.setPixmap(pm)

        # Highlight active game row in the left sidebar with crisp 3px accent bar
        for gid, btn in getattr(self, "_game_card_btns", {}).items():
            acc = str(btn.property("accent") or "#DFAF5B")
            if gid == cur_gid:
                btn.setStyleSheet(
                    f"QPushButton {{ text-align: left; padding: 6px 10px 6px 9px; border-radius: 8px; "
                    f"background-color: #171D2A; border: 1px solid #263045; border-left: 3px solid {acc}; "
                    f"color: #F8FAFC; font-weight: 600; font-size: 12px; }}"
                )
            else:
                btn.setStyleSheet(
                    "QPushButton { text-align: left; padding: 6px 10px 6px 11px; border-radius: 8px; "
                    "background-color: transparent; border: 1px solid transparent; "
                    "color: #8895AA; font-size: 12px; font-weight: 500; }"
                    "QPushButton:hover { background-color: #131722; color: #DCE4F0; }"
                )

        # Contextual Segmented Nav Pills: show ONLY the 2-3 pages relevant to the active game!
        game_pages = {
            "dota2": [0, 2, 1],
            "lol": [0, 7, 3],
            "tft": [0, 4],
            "jcc": [0, 5],
            "dbd": [0, 6],
            "valorant": [0, 8],
            "hearthstone": [0, 9],
        }
        allowed = game_pages.get(cur_gid, [0])
        for pidx, nb in self._nav_btns.items():
            nb.setVisible(pidx in allowed)
        if self._stack.currentIndex() not in allowed:
            # If switching from one game's encyclopedia page to another game, jump cleanly to its encyclopedia or home
            self._switch_page(allowed[1] if (self._stack.currentIndex() != 0 and len(allowed) > 1) else 0)

        self._lbl_jcc_season.setVisible(is_jcc)
        self._cmb_jcc_season.setVisible(is_jcc)
        if is_jcc:
            self._refresh_jcc_season_selectors()
        if hasattr(self, "_jcc_tab"):
            self._jcc_tab.refresh_data()
        if hasattr(self, "_tft_tab"):
            self._tft_tab.refresh_data()

        # Declutter controls not applicable to the active game
        self._hero_lock_row_widget.setVisible(is_moba)
        self._btn_confirm_topbar.setVisible(is_d2)
        self._chk_row2_widget.setVisible(is_moba)
        self._chk_auto_prompt_tb.setVisible(is_d2)
        self._chk_topbar.setVisible(is_moba)
        self._chk_topbar.setText(
            "自动扫描顶栏" if is_d2 else ("自动扫描顶部10特工栏" if is_val else "自动扫描小地图4队友")
        )
        self._lbl_debounce.setVisible(is_moba)
        self._spin_debounce.setVisible(is_moba)

        self._btn_sync.setText("同步更新")
        if is_d2:
            self._edit_manual_lock.setPlaceholderText("输入英雄名或别名锁定（如 PA / DF / ES / 小牛 / 水人 / 卡尔），回车生效...")
        elif is_val:
            self._edit_manual_lock.setPlaceholderText("输入特工中文或英文名锁定（如 夜露 / 捷风 / 不死鸟 / 雷兹 / Jett），回车生效...")
        elif not is_ac and not is_dbd and not is_hs:
            self._edit_manual_lock.setPlaceholderText("输入英雄名或简称锁定（如 TF / 卡牌 / VN / EZ / 亚索 / 盲僧），回车生效...")

    def _update_data_stat_label(self) -> None:
        from src.core.ocr import is_ocr_available

        heroes = self.controller.adapter.list_heroes()
        items = self.controller.adapter.list_items() if hasattr(self.controller.adapter, "list_items") else []
        ocr_tag = "铭牌OCR:就绪" if is_ocr_available() else "铭牌OCR:未启用"
        if self._is_dbd():
            perks = self.controller.adapter.list_perks() if hasattr(self.controller.adapter, "list_perks") else []
            addons = self.controller.adapter.list_addons() if hasattr(self.controller.adapter, "list_addons") else []
            ver = self.controller.adapter.get_data_version() if hasattr(self.controller.adapter, "get_data_version") else ""
            ver_tag = f" (v{ver})" if ver else ""
            if perks:
                self._lbl_data_stat.setText(
                    f"本地就绪{ver_tag}：{len(perks)} 技能 / {len(items)} 物品 / {len(addons)} 配件"
                )
            else:
                self._lbl_data_stat.setText("本地尚无黎明杀机数据，请点击同步")
            return
        if heroes:
            ab_cnt = sum(len(h.abilities) for h in heroes)
            ver = self.controller.adapter.get_data_version() if hasattr(self.controller.adapter, "get_data_version") else ""
            ver_tag = f" (v{ver})" if ver else ""
            custom_tag = ""
            if hasattr(self.controller.adapter, "get_custom_icon_counts"):
                hc, ac, ic = self.controller.adapter.get_custom_icon_counts()
                if hc or ac or ic:
                    custom_tag = f" | 至宝/不朽图标:{hc}头像/{ac}技能/{ic}装备"
            unit_hero = "棋子" if self._is_autochess() else ("特工" if self._is_valorant() else "英雄")
            unit_item = "武器" if self._is_valorant() else ("随从/法术" if self._is_hearthstone() else "装备")
            self._lbl_data_stat.setText(
                f"本地就绪{ver_tag}：{len(heroes)} {unit_hero} / "
                f"{(f'{len(self.controller.adapter.list_traits())} 羁绊' if hasattr(self.controller.adapter, 'list_traits') else f'{ab_cnt} 技能')} / "
                f"{len(items)} {unit_item}{custom_tag} | {ocr_tag}"
            )
        else:
            self._lbl_data_stat.setText(f"本地尚无数据，请点击同步 | {ocr_tag}")

    def _update_pool_label(self) -> None:
        if self._is_autochess():
            self._btn_quick_lock.setText("重置/刷新为主播当前棋盘（开新局点此）")
            self._lbl_pool_info.setText("高速实时模式（350ms）：快速切画面自动同步左侧羁绊、装备与海克斯")
            return
        if self._is_dbd():
            self._btn_quick_lock.setText("重新扫描当前黎明杀机画面")
            self._lbl_pool_info.setText("自动适配 70%~100% HUD 缩放：悬停右下角 4 个技能与左下角物品/配件即可查看中文详解")
            return
        if self._is_hearthstone():
            self._btn_quick_lock.setText("重新扫描当前炉石对局画面")
            self._lbl_pool_info.setText("酒馆战棋 + 传统对战/竞技场自动识别：悬停场上随从、酒馆法术、双方英雄与技能即可查看中文详解（含三连金色效果）")
            return
        if self.config.locked_hero_id:
            h = self.controller.adapter.get_hero(self.config.locked_hero_id)
            hname = h.name if h else str(self.config.locked_hero_id)
            tb_extra = f" | 顶栏已锁 {len(self.config.locked_topbar_heroes)} 人" if self.config.locked_topbar_heroes else ""
            self._lbl_pool_info.setText(f"当前已手动锁定主视角英雄：{hname}{tb_extra}")
            self._btn_quick_lock.setText(f"解除锁定（{hname}）")
        else:
            self._btn_quick_lock.setText("一键锁定当前英雄（彻底防切视角）")
            if self.config.locked_topbar_heroes:
                names = [
                    (self.controller.adapter.get_hero(hid).name if self.controller.adapter.get_hero(hid) else str(hid))
                    for hid in self.config.locked_topbar_heroes.values()
                ]
                self._lbl_pool_info.setText(f"已确认锁定本局 {len(names)} 英雄（零重复顶栏识别）：{', '.join(names)}")
            elif self.config.bound_hero_ids:
                names = [
                    (self.controller.adapter.get_hero(hid).name if self.controller.adapter.get_hero(hid) else str(hid))
                    for hid in self.config.bound_hero_ids
                ]
                self._lbl_pool_info.setText(f"API 绑定10英雄池：{', '.join(names)}")
                self._lbl_bound_match.setText(f"已绑定对局：{self.config.bound_match_label}")
            else:
                self._lbl_pool_info.setText("候选英雄池：自动（按 Ctrl+Shift+T 可放大确认锁定本局10英雄）")
                self._lbl_bound_match.setText("当前未绑定实时对局")

    def _lock_hero_from_manual_input(self) -> None:
        txt = self._edit_manual_lock.text().strip()
        if not txt:
            return
        heroes = self.controller.adapter.list_heroes()
        if self._is_dota2():
            hero = resolve_hero_from_query(heroes, txt)
        else:
            q = txt.strip().lower()
            hero = next((h for h in heroes if h.name.lower() == q or h.short_name.lower() == q), None)
            if hero is None:
                hero = next((h for h in heroes if lol_hero_matches_query(h, q)), None)
        if hero is None:
            self._status_lbl.setText(f"未找到匹配的英雄：{txt}")
            return
        self.controller.set_locked_hero(hero.id)
        self._edit_manual_lock.setText(self._format_hero_label(hero))
        self._update_pool_label()
        self._status_lbl.setText(f"已手动锁定主视角英雄：{hero.name}（主播切视角不再变化）")

    def _unlock_manual_hero(self) -> None:
        self.controller.set_locked_hero(None)
        self._edit_manual_lock.clear()
        self._update_pool_label()
        self._status_lbl.setText("已解除主视角英雄锁定，恢复自动识别")

    def _toggle_quick_lock_current_hero(self) -> None:
        if self._is_autochess():
            self.controller.reset_autochess_board(retrigger=True)
            return
        if self._is_dbd() or self._is_hearthstone():
            self.controller.trigger_anchor_pass()
            return
        if self.config.locked_hero_id:
            self.controller.set_locked_hero(None)
            self._status_lbl.setText("已解除主视角英雄锁定，恢复防抖自动识别")
        else:
            snap = self.controller.snapshot
            if snap.active_hero is not None:
                self.controller.set_locked_hero(snap.active_hero.id)
                self._status_lbl.setText(f"已永久锁定主视角英雄：{snap.active_hero.name}（主播切视角不再变化）")
            else:
                self._status_lbl.setText("当前尚未识别到主视角英雄，请先播放画面或去图鉴页手动锁定")
        self._update_pool_label()

    def _on_settings_changed(self) -> None:
        self.config.show_debug_overlay = self._chk_debug.isChecked()
        self.config.auto_prompt_topbar_on_select = self._chk_auto_prompt_tb.isChecked()
        self.config.enable_topbar_scan = self._chk_topbar.isChecked()
        self.config.enable_roi_fallback = self._chk_roi.isChecked()
        self.config.only_when_video_foreground = self._chk_fg_only.isChecked()
        self.config.auto_switch_game = self._chk_auto_switch.isChecked()
        self.config.auto_check_updates = self._chk_auto_update.isChecked()
        self.config.trigger_mode = str(self._cmb_trigger.currentData())
        self.config.hotkey_vk = int(self._cmb_hotkey.currentData())
        self.config.dwell_ms = int(self._spin_dwell.value())
        self.config.anchor_interval_ms = int(self._spin_anchor.value())
        self.config.hero_switch_confirm_count = int(self._spin_debounce.value())
        self.controller.apply_config_changes()
        self.debug_overlay.update_snapshot(
            self.controller.snapshot,
            self.config.show_debug_overlay
            and self.config.enabled
            and self.controller.is_video_foreground_active,
        )

    def _on_foreground_active_changed(self, active: bool) -> None:
        if not active:
            self.tooltip.hide()
            self.debug_overlay.hide()
        else:
            self.debug_overlay.update_snapshot(
                self.controller.snapshot,
                self.config.show_debug_overlay and self.config.enabled,
            )

    def _toggle_enabled(self) -> None:
        self.config.enabled = not self.config.enabled
        self.controller.apply_config_changes()
        self._update_run_toggle_style()
        if not self.config.enabled:
            self.tooltip.hide()
            self.debug_overlay.hide()
        self._status_lbl.setText("已恢复识别监听" if self.config.enabled else "已暂停识别监听")

    def _toggle_debug_hotkey(self) -> None:
        self._chk_debug.setChecked(not self._chk_debug.isChecked())

    def _start_region_select(self) -> None:
        self._was_visible_before_select = self.isVisible()
        self.tooltip.hide()
        self.hide()
        QTimer.singleShot(120, self.region_selector.start_selection)

    def _on_region_selected(self, rect) -> None:
        self.controller.set_manual_viewport(rect)
        self._status_lbl.setText(f"已锁定视频区域: ({rect.x}, {rect.y}) {rect.w}×{rect.h}")
        if self._is_dota2() and self.config.auto_prompt_topbar_on_select and self.controller.adapter.is_data_ready():
            # Immediately capture the 10 TopBar portraits and let the user confirm/lock them once!
            QTimer.singleShot(140, self._open_topbar_confirm_dialog)
            return
        # Keep the video/livestream window in the foreground (do NOT pop ControlPanel over the video,
        # otherwise foreground-guard immediately pauses recognition!)
        self._tray.showMessage(
            APP_BRAND_NAME,
            f"已锁定视频区域 {rect.w}×{rect.h}，可直接悬停查看技能与装备！（点击托盘图标可打开控制面板）",
            QSystemTrayIcon.MessageIcon.Information,
            2200,
        )

    def _open_topbar_confirm_dialog(self) -> None:
        """Capture current TopBar 10 portraits, magnify them, and let user confirm/lock for the match."""
        if not self._is_dota2():
            self._status_lbl.setText("当前为英雄联盟模式，无需校准顶部10英雄栏（底部血条与技能栏自动识别）")
            return
        if not self.controller.adapter.is_data_ready():
            self._status_lbl.setText("本地英雄数据尚未就绪，请先同步数据")
            return
        was_vis = self.isVisible()
        self.tooltip.hide()
        if was_vis:
            self.hide()
            from PySide6.QtWidgets import QApplication
            QApplication.processEvents()

        vp, previews = self.controller.capture_topbar_preview_data()
        if not previews:
            self._status_lbl.setText("未能截取到有效的视频画面，请先按 Ctrl+Shift+A 框选视频区域")
            if was_vis:
                self.show_and_focus()
            return

        dlg = TopBarConfirmDialog(
            heroes=self.controller.adapter.list_heroes(),
            previews=previews,
            existing_lock=self.config.locked_topbar_heroes,
            recapture_fn=lambda: self.controller.capture_topbar_preview_data()[1],
            parent=None,
        )
        accepted = dlg.exec() == TopBarConfirmDialog.DialogCode.Accepted
        if accepted:
            if dlg.unlock_requested:
                self.controller.set_locked_topbar_heroes({})
                self._status_lbl.setText("已解除本局 10 英雄锁定，恢复自动扫描顶栏")
            elif dlg.confirmed_mapping is not None:
                self.controller.set_locked_topbar_heroes(dlg.confirmed_mapping)
                learn_pairs = dlg.get_learnable_crops()
                if learn_pairs:
                    self.controller.learn_custom_hero_portraits_async(
                        learn_pairs,
                        on_done=lambda n: self.custom_portraits_learned.emit(n),
                    )
                cnt = len(dlg.confirmed_mapping)
                self._status_lbl.setText(f"已锁定本局 {cnt} 位英雄（整局不再重复识别顶栏）")
                if not was_vis:
                    self._tray.showMessage(
                        APP_BRAND_NAME,
                        f"已锁定本局 {cnt} 位英雄！顶栏不再重复识别，下一局按 Ctrl+Shift+T 刷新。",
                        QSystemTrayIcon.MessageIcon.Information,
                        2500,
                    )
        self._update_pool_label()
        if was_vis:
            self.show_and_focus()

    def _on_hover_matched(self, result: HoverResult, px: int, py: int) -> None:
        self._preview_timer.stop()
        self.tooltip.show_result(result, px, py)

    def _on_anchor_updated(self, snap: AnchorSnapshot) -> None:
        vp_txt = f"{snap.viewport.w}×{snap.viewport.h} @ ({snap.viewport.x},{snap.viewport.y})" if snap.viewport else "无"
        mode_txt = (
            "手动框选"
            if self.config.viewport_mode == "manual_rect"
            else ("全屏固定" if self.config.viewport_mode == "fullscreen" else "自动窗口")
        )
        if self._is_autochess():
            active_traits = [s.trait.name for s in snap.ability_slots if s.trait is not None]
            hex_cnt = sum(1 for s in snap.ability_slots if s.kind == "augment")
            if self.controller.adapter.game_id == "jcc" and hasattr(self, "_jcc_tab"):
                self._jcc_tab.set_live_traits(active_traits)
            elif hasattr(self, "_tft_tab"):
                self._tft_tab.set_live_traits(active_traits)
            tr_txt = "、".join(active_traits[:6]) if active_traits else "等待识别画面"
            self._lbl_header_pill.setText(
                f"羁绊 {len(active_traits)} · 装 {len(snap.item_slots)} · 海 {hex_cnt}" if active_traits else "待定锚"
            )
            self._lbl_anchor_info.setText(
                f"视口 ({mode_txt})：{vp_txt}\n"
                f"激活羁绊 ({len(active_traits)})：{tr_txt}  |  装备：{len(snap.item_slots)} 件  |  海克斯：{hex_cnt} 个"
            )
        elif self._is_dbd():
            perks_txt = "、".join(s.ability.name for s in snap.ability_slots if s.ability is not None) or "等待识别对局"
            items_txt = (
                "、".join(
                    (s.ability.name if s.kind == "ability" and s.ability is not None else s.item.name)
                    for s in snap.item_slots
                    if (s.ability is not None or s.item is not None)
                )
                or "无"
            )
            survs_txt = "、".join(s.hero.name for s in snap.topbar_slots if s.hero is not None) or "无"
            self._lbl_header_pill.setText(
                f"技 {len(snap.ability_slots)} · 物 {len(snap.item_slots)} · 人 {len(snap.topbar_slots)}"
                if (snap.ability_slots or snap.item_slots)
                else "待定锚"
            )
            self._lbl_anchor_info.setText(
                f"视口 ({mode_txt})：{vp_txt}\n"
                f"技能 ({len(snap.ability_slots)})：{perks_txt}  |  力量/物品/配件：{items_txt}\n"
                f"逃生者 ({len(snap.topbar_slots)})：{survs_txt}"
            )
        elif self._is_hearthstone():
            cards_txt = "、".join(s.item.name for s in snap.item_slots[:7] if s.item is not None) or "空场"
            hp_txt = "、".join(s.ability.name for s in snap.ability_slots if s.ability is not None) or "无"
            heroes_txt = "、".join(s.hero.name for s in snap.topbar_slots if s.hero is not None) or "无"
            mode_hs = "酒馆战棋" if "战棋" in snap.source else ("传统对战" if snap.source.startswith(("HS", "炉石")) else "待定锚")
            self._lbl_header_pill.setText(
                f"{mode_hs} · 场{len(snap.item_slots)} 技{len(snap.ability_slots)}"
                if (snap.item_slots or snap.ability_slots or snap.topbar_slots)
                else "待定锚"
            )
            self._lbl_anchor_info.setText(
                f"视口 ({mode_txt})：{vp_txt}  |  模式：{mode_hs}\n"
                f"场上随从/法术 ({len(snap.item_slots)})：{cards_txt}\n"
                f"双方英雄：{heroes_txt}  |  英雄技能：{hp_txt}"
            )
        else:
            hero_txt = (
                f"{snap.active_hero.name} ({int(round(snap.active_hero_confidence * 100))}%)"
                if snap.active_hero
                else f"未检测到 {self.controller.adapter.display_name} 对局画面"
            )
            hex_cnt = sum(1 for s in snap.ability_slots if s.kind == "augment")
            hex_tag = f"  |  海克斯：{hex_cnt} 个" if hex_cnt else ""
            pill_hex = f" · 海{hex_cnt}" if hex_cnt else ""
            self._lbl_header_pill.setText(
                f"{snap.active_hero.name} {int(round(snap.active_hero_confidence * 100))}%{pill_hex}"
                if snap.active_hero
                else "待定锚"
            )
            self._lbl_anchor_info.setText(
                f"视口 ({mode_txt})：{vp_txt}\n"
                f"主视角英雄：{hero_txt}  |  技能槽：{len(snap.ability_slots) - hex_cnt} 个  |  "
                f"装备：{len(snap.item_slots)} 件  |  队友/顶部：{len(snap.topbar_slots)} 个{hex_tag}"
            )
        self.debug_overlay.update_snapshot(
            snap,
            self.config.show_debug_overlay
            and self.config.enabled
            and self.controller.is_video_foreground_active,
        )
        self._update_pool_label()

    def _on_sync_progress(self, cur: int, tot: int, msg: str) -> None:
        self._btn_sync.setEnabled(False)
        if hasattr(self, "_btn_check_all"):
            self._btn_check_all.setEnabled(False)
        self._progress.setVisible(True)
        self._progress.setMaximum(max(1, tot))
        self._progress.setValue(min(cur, max(1, tot)))
        self._status_lbl.setText(msg)

    def _on_sync_finished(self, ok: bool, msg: str) -> None:
        self._btn_sync.setEnabled(True)
        if hasattr(self, "_btn_check_all"):
            self._btn_check_all.setEnabled(True)
        self._progress.setVisible(False)
        self._status_lbl.setText(msg)
        self._update_data_stat_label()
        self._refresh_hero_list()
        if hasattr(self, "_dota2_wiki_tab"):
            self._dota2_wiki_tab.refresh_data()
        if hasattr(self, "_lol_wiki_tab"):
            self._lol_wiki_tab.refresh_data()
        if hasattr(self, "_runes_tab"):
            self._runes_tab.refresh_data()
        if hasattr(self, "_tft_tab"):
            self._tft_tab.refresh_data()
        if hasattr(self, "_jcc_tab"):
            self._jcc_tab.refresh_data()
            self._refresh_jcc_season_selectors()
        if hasattr(self, "_dbd_tab"):
            self._dbd_tab.refresh_data()
        if hasattr(self, "_val_wiki_tab"):
            self._val_wiki_tab.refresh_data()
        if hasattr(self, "_hs_wiki_tab"):
            self._hs_wiki_tab.refresh_data()
        if not ok and not self.controller.last_sync_was_silent:
            QMessageBox.warning(self, "数据同步失败", msg)

    def _fetch_live_matches_async(self) -> None:
        self._btn_refresh_live.setEnabled(False)
        self._status_lbl.setText("正在从 OpenDota 拉取实时对局...")

        def worker() -> None:
            try:
                matches = fetch_live_matches(limit=60)
                self.live_matches_loaded.emit(matches, "")
            except Exception as exc:
                self.live_matches_loaded.emit([], f"拉取实时对局失败: {exc}")

        threading.Thread(target=worker, daemon=True, name="LiveApiWorker").start()

    def _on_live_matches_loaded(self, matches: list[LiveMatchInfo], err: str) -> None:
        self._btn_refresh_live.setEnabled(True)
        if err:
            self._status_lbl.setText(err)
            return
        self._live_matches = matches
        self._render_live_match_list()
        self._status_lbl.setText(f"已拉取 {len(matches)} 场正在进行的 DOTA 2 实时对局")

    def _render_live_match_list(self) -> None:
        kw = self._edit_live_filter.text().strip().lower()
        heroes = self.controller.adapter.list_heroes()
        name_map = {h.id: h.name for h in heroes}
        alias_matched_ids = {h.id for h in heroes if hero_matches_query(h, kw)} if kw else set()
        self._list_live.clear()
        for m in self._live_matches:
            text = m.summary(name_map)
            if kw and (kw not in text.lower()) and not (set(m.all_hero_ids) & alias_matched_ids):
                continue
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, m)
            self._list_live.addItem(item)

    def _bind_selected_match(self) -> None:
        item = self._list_live.currentItem()
        if item is None:
            return
        m: LiveMatchInfo = item.data(Qt.ItemDataRole.UserRole)
        label = f"{m.radiant_name or '天辉'} vs {m.dire_name or '夜魇'} ({m.average_mmr or '联赛'})"
        self.controller.set_bound_match(label, m.all_hero_ids)
        self._update_pool_label()
        self._status_lbl.setText(f"已绑定实时对局：{label}（{len(m.all_hero_ids)} 位英雄）")

    def _unbind_match(self) -> None:
        self.controller.set_bound_match("", [])
        self._update_pool_label()
        self._status_lbl.setText("已解除实时对局绑定")

    def _refresh_hero_list(self) -> None:
        heroes = self.controller.adapter.list_heroes()
        completer_items = [self._format_hero_label(h) for h in heroes]

        # Keep manual hero lock completer synced with latest hero list + aliases
        if hasattr(self, "_edit_manual_lock"):
            comp = QCompleter(completer_items, self._edit_manual_lock)
            comp.setFilterMode(Qt.MatchFlag.MatchContains)
            comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            comp.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
            comp.activated.connect(lambda _txt: QTimer.singleShot(0, self._lock_hero_from_manual_input))
            self._edit_manual_lock.setCompleter(comp)

    def _on_hero_selected(self, current: QListWidgetItem | None, _prev) -> None:
        if current is None:
            return
        hid = int(current.data(Qt.ItemDataRole.UserRole))
        hero = self.controller.adapter.get_hero(hid)
        self._selected_hero = hero
        if hero is None:
            return

        self._lbl_hero_detail.setText(
            f"<b style='font-size:14px; color:#F6E3BA;'>{hero.name}</b> ({hero.english_name}) · "
            f"{hero.primary_attr} / {hero.attack_type}<br>"
            f"血量 {hero.base_health} | 魔法 {hero.base_mana} | 攻击 {hero.damage_min}-{hero.damage_max} | 移速 {hero.move_speed}"
        )

        # Rebuild ability preview buttons
        while self._ability_btn_container.count():
            w = self._ability_btn_container.takeAt(0).widget()
            if w:
                w.deleteLater()

        for ab in hero.abilities[:7]:
            tag = "先天" if ab.is_innate else ("神杖" if ab.is_granted_by_scepter else ("魔晶" if ab.is_granted_by_shard else "技能"))
            btn = QPushButton(f"[{tag}] {ab.name}   (CD: {ab.cooldowns or '-'} | 蓝耗: {ab.mana_costs or '-'})")
            btn.setStyleSheet("text-align: left; padding: 6px 10px;")
            btn.clicked.connect(lambda _chk=False, a=ab, h=hero: self._preview_ability(a, h))
            self._ability_btn_container.addWidget(btn)

    def _lock_selected_hero(self) -> None:
        if self._selected_hero is None:
            return
        self.controller.set_locked_hero(self._selected_hero.id)
        self._update_pool_label()
        self._status_lbl.setText(f"已强制锁定主视角英雄：{self._selected_hero.name}")

    def _preview_selected_hero(self) -> None:
        if self._selected_hero is None:
            return
        px, py = get_cursor_pos()
        res = HoverResult(kind="hero", confidence=1.0, source="preview", hero=self._selected_hero, slot_label="图鉴预览")
        self.tooltip.show_result(res, px, py)
        self._preview_timer.start(4500)

    def _preview_ability(self, ab: AbilityInfo, hero: HeroInfo) -> None:
        px, py = get_cursor_pos()
        res = HoverResult(kind="ability", confidence=1.0, source="preview", ability=ab, hero=hero, slot_label="预览")
        self.tooltip.show_result(res, px, py)
        self._preview_timer.start(4500)

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.DoubleClick, QSystemTrayIcon.ActivationReason.Trigger):
            if self.isVisible():
                self.hide()
            else:
                self.show_and_focus()

    def show_and_focus(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._quitting:
            event.accept()
            return
        # Minimize to system tray instead of exiting
        event.ignore()
        self.hide()
        self._tray.showMessage(
            APP_BRAND_NAME,
            "已最小化到系统托盘并在后台持续运行，右键托盘图标可退出。",
            QSystemTrayIcon.MessageIcon.Information,
            2500,
        )

    def _quit_app(self) -> None:
        self._quitting = True
        self.controller.stop()
        self.tooltip.hide()
        self.debug_overlay.hide()
        self._tray.hide()
        self.close()
        from PySide6.QtWidgets import QApplication
        QApplication.quit()
