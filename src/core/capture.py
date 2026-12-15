"""DPI-aware Windows screen capture and video viewport detection."""

from __future__ import annotations

import ctypes
import sys
import threading
from typing import Optional

import cv2
import numpy as np

from src.core.models import Rect

_IS_WINDOWS = sys.platform == "win32"
if _IS_WINDOWS:
    from ctypes import wintypes
    import mss
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
else:
    wintypes = None  # type: ignore[assignment]
    mss = None  # type: ignore[assignment]
    user32 = None  # type: ignore[assignment]
    kernel32 = None  # type: ignore[assignment]
GA_ROOT = 2
MONITOR_DEFAULTTONEAREST = 2
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

BROWSER_PROCS: set[str] = {
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "brave.exe",
    "opera.exe",
    "vivaldi.exe",
    "360chrome.exe",
    "360chromex.exe",
    "360se.exe",
    "qqbrowser.exe",
    "sogouexplorer.exe",
    "quark.exe",
    "arc.exe",
    "centbrowser.exe",
    "whale.exe",
    "liebao.exe",
}

DEDICATED_MEDIA_PROCS: set[str] = {
    "douyu.exe",
    "douyulive.exe",
    "douyuclient.exe",
    "huya.exe",
    "huyaclient.exe",
    "bilibili.exe",
    "twitch.exe",
    "cc.exe",
    "yy.exe",
    "kuaishou.exe",
    "douyin.exe",
    "simple_live_app.exe",
    "simplelive.exe",
    "potplayermini64.exe",
    "potplayermini.exe",
    "vlc.exe",
    "mpv.exe",
    "mpc-hc64.exe",
    "mpc-hc.exe",
    "mpc-be64.exe",
    "mpc-be.exe",
    "wmplayer.exe",
    "video.ui.exe",
    "ffplay.exe",
    "dota2.exe",
    "obs64.exe",
    "kodi.exe",
    "zyplayer.exe",
}

STREAM_PLATFORMS: tuple[str, ...] = (
    "斗鱼",
    "虎牙",
    "纯粹直播",
    "哔哩哔哩",
    "bilibili",
    "twitch",
    "youtube",
    "抖音",
    "快手",
    "cc直播",
    "网易cc",
    "企鹅电竞",
    "虎扑",
    "完美世界",
    "acfun",
    "kick",
    "trovo",
    "afreecatv",
    "soop",
)

VIDEO_TITLE_KEYWORDS: tuple[str, ...] = STREAM_PLATFORMS + (
    "直播",
    "视频",
    "dota",
    "刀塔",
    "英雄联盟",
    "lol",
    "云顶",
    "金铲铲",
    "录像",
    "回放",
    "replay",
    "vod",
    "potplayer",
    "vlc",
    "mpv",
    "播放器",
    ".mp4",
    ".mkv",
    ".flv",
    ".webm",
    ".avi",
    ".mov",
)


if _IS_WINDOWS:
    class POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]


    class MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", RECT),
            ("rcWork", RECT),
            ("dwFlags", wintypes.DWORD),
        ]


def enable_dpi_awareness() -> None:
    """Ensure physical pixel coordinates across 1080p/2K/4K and multi-monitor DPI scaling."""
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass


def get_cursor_pos() -> tuple[int, int]:
    pt = POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def is_vk_pressed(vk_code: int) -> bool:
    return bool(user32.GetAsyncKeyState(vk_code) & 0x8000)


def get_monitor_rect_at(x: int, y: int) -> Rect:
    pt = POINT(x, y)
    hmon = user32.MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST)
    info = MONITORINFO()
    info.cbSize = ctypes.sizeof(MONITORINFO)
    if hmon and user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
        r = info.rcMonitor
        return Rect(r.left, r.top, r.right - r.left, r.bottom - r.top)
    return Rect(0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))


def get_window_info_at(x: int, y: int) -> tuple[int, str, Rect]:
    """Return (top_hwnd, title, client_rect_in_screen_coords) under physical pixel (x, y)."""
    pt = POINT(x, y)
    hwnd = user32.WindowFromPoint(pt)
    if not hwnd:
        return 0, "", get_monitor_rect_at(x, y)
    root = user32.GetAncestor(hwnd, GA_ROOT)
    if root:
        hwnd = root

    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    title = buf.value

    crect = RECT()
    if user32.GetClientRect(hwnd, ctypes.byref(crect)):
        tl = POINT(crect.left, crect.top)
        br = POINT(crect.right, crect.bottom)
        user32.ClientToScreen(hwnd, ctypes.byref(tl))
        user32.ClientToScreen(hwnd, ctypes.byref(br))
        w = max(1, br.x - tl.x)
        h = max(1, br.y - tl.y)
        return int(hwnd), title, Rect(int(tl.x), int(tl.y), int(w), int(h))

    wrect = RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(wrect))
    return int(hwnd), title, Rect(
        int(wrect.left),
        int(wrect.top),
        max(1, int(wrect.right - wrect.left)),
        max(1, int(wrect.bottom - wrect.top)),
    )


def get_foreground_window_info() -> tuple[int, str, Rect]:
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return 0, "", get_monitor_rect_at(0, 0)
    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    title = buf.value
    crect = RECT()
    if user32.GetClientRect(hwnd, ctypes.byref(crect)):
        tl = POINT(crect.left, crect.top)
        br = POINT(crect.right, crect.bottom)
        user32.ClientToScreen(hwnd, ctypes.byref(tl))
        user32.ClientToScreen(hwnd, ctypes.byref(br))
        w = max(1, br.x - tl.x)
        h = max(1, br.y - tl.y)
        return int(hwnd), title, Rect(int(tl.x), int(tl.y), int(w), int(h))
    return int(hwnd), title, get_monitor_rect_at(0, 0)


def get_window_process_name(hwnd: int) -> str:
    """Return lowercase executable basename (e.g. 'chrome.exe', 'potplayermini64.exe') for hwnd."""
    if not hwnd:
        return ""
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return ""
    hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not hproc:
        return ""
    try:
        size = wintypes.DWORD(512)
        buf = ctypes.create_unicode_buffer(512)
        if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
            path = buf.value
            return path.rsplit("\\", 1)[-1].lower()
    except Exception:
        pass
    finally:
        kernel32.CloseHandle(hproc)
    return ""


def is_window_minimized(hwnd: int) -> bool:
    return bool(hwnd and user32.IsIconic(hwnd))


def get_window_pid(hwnd: int) -> int:
    if not hwnd:
        return 0
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


def extract_stream_platform(title: str) -> str:
    low = (title or "").lower()
    for p in STREAM_PLATFORMS:
        if p in low:
            return p
    return ""


def is_video_or_stream_window(
    hwnd: int,
    title: str,
    proc_name: str,
    bound_hwnd: int = 0,
    bound_proc: str = "",
    bound_platform: str = "",
    bound_title: str = "",
) -> bool:
    """Return True iff the foreground window is an active video player, game, or livestream page.

    - For dedicated players / streaming clients (PotPlayer, Douyu, Huya, VLC, Dota 2, etc.):
      active whenever that bound player/client is in the foreground (pauses on Alt-Tab to WeChat/Word/etc.).
    - For multi-tab web browsers (Chrome, Edge, Firefox, etc.):
      active ONLY when the active browser tab's title is a livestream/video page (pauses immediately
      even if you stay in the same browser window and switch to a non-video tab like Baidu/Mail/Docs!).
    """
    if not hwnd or is_window_minimized(hwnd):
        return False

    proc = (proc_name or "").lower()
    t_low = (title or "").lower()

    # 1. Bound window/app exists (user selected region via Ctrl+Shift+A)
    if bound_hwnd or bound_proc:
        if bound_proc in BROWSER_PROCS:
            # Must be in the bound browser (not another app like WeChat/Explorer)
            if proc not in BROWSER_PROCS:
                return False
            if bound_hwnd and hwnd != bound_hwnd and proc != bound_proc:
                return False
            # Inside browser: require the active tab title to still be a video/livestream page
            if bound_platform and bound_platform in t_low:
                return True
            if any(k in t_low for k in VIDEO_TITLE_KEYWORDS):
                return True
            if bound_title and t_low == bound_title.lower():
                return True
            return False

        # Non-browser dedicated player/client bound by user
        if bound_hwnd and hwnd == bound_hwnd:
            return True
        if bound_proc and proc == bound_proc:
            return True
        return False

    # 2. Unbound fallback (auto_window mode or saved manual_viewport across restarts)
    if proc in DEDICATED_MEDIA_PROCS:
        return True
    if proc in BROWSER_PROCS:
        return any(k in t_low for k in VIDEO_TITLE_KEYWORDS)
    # Any other app whose window title explicitly indicates Dota 2 / livestream / video player
    return any(k in t_low for k in ("dota 2", "dota2", "斗鱼", "虎牙", "哔哩哔哩", "twitch", "直播", "播放器"))


class ScreenCapturer:
    """Thread-safe fast screen capturer using per-thread mss instances."""

    def __init__(self) -> None:
        self._local = threading.local()

    def _get_sct(self) -> mss.mss:
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._local.sct = sct
        return sct

    def grab_rect(self, rect: Rect) -> Optional[np.ndarray]:
        """Capture physical screen rectangle as BGR uint8 numpy array."""
        if rect.w <= 2 or rect.h <= 2:
            return None
        sct = self._get_sct()
        # Clamp to virtual screen bounds so mss never raises on off-screen regions
        vs = sct.monitors[0]
        vx1, vy1 = vs["left"], vs["top"]
        vx2, vy2 = vx1 + vs["width"], vy1 + vs["height"]

        x1 = max(vx1, rect.x)
        y1 = max(vy1, rect.y)
        x2 = min(vx2, rect.x2)
        y2 = min(vy2, rect.y2)
        if x2 - x1 <= 2 or y2 - y1 <= 2:
            return None

        monitor = {"left": int(x1), "top": int(y1), "width": int(x2 - x1), "height": int(y2 - y1)}
        raw = sct.grab(monitor)
        img = np.asarray(raw, dtype=np.uint8)
        return np.ascontiguousarray(img[:, :, :3])  # BGRA -> BGR

    def grab_around(self, cx: int, cy: int, size: int) -> tuple[Optional[np.ndarray], Rect]:
        half = size // 2
        rect = Rect(cx - half, cy - half, size, size)
        return self.grab_rect(rect), rect


def _trim_letterbox_once(img_bgr: np.ndarray, rect: Rect, dark_thresh: int = 16) -> Rect:
    """Single-pass inward scan trimming dark/light outer chrome & letterbox bars."""
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 200:
        return rect

    ws = 320
    hs = max(90, min(240, int(round(ws * h / max(1.0, float(w))))))
    small = cv2.resize(img_bgr, (ws, hs), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    row_p15, row_p25, row_p50, row_p75, row_p85 = np.percentile(gray, [15, 25, 50, 75, 85], axis=1)
    col_p15, col_p25, col_p50, col_p75, col_p85 = np.percentile(gray, [15, 25, 50, 75, 85], axis=0)

    # ClearType-immune Danmaku sidebar & browser toolbar detector:
    # - Light-theme sidebars (even packed with 20 lines of ClearType Chinese text!) keep median >= 218 & p75 >= 236
    # - Dark-theme sidebars keep median <= 44, narrow IQR <= 18, and neutral gray chroma <= 14
    # - Real game video (LoL / Dota 2, even winter snow/night maps) stays well outside both regimes!
    g16 = gray.astype(np.int16)
    chroma = small.max(axis=2).astype(np.int16) - small.min(axis=2).astype(np.int16)
    row_med = row_p50.astype(np.int16)
    col_med = col_p50.astype(np.int16)
    row_chroma_med = np.median(chroma, axis=1)
    col_chroma_med = np.median(chroma, axis=0)
    row_flat = ((np.abs(g16 - row_med[:, None]) <= 10) & (chroma <= 18)).mean(axis=1)
    col_flat = ((np.abs(g16 - col_med[None, :]) <= 10) & (chroma <= 18)).mean(axis=0)
    row_colored = ((chroma >= 26) & (g16 >= 32)).mean(axis=1)

    row_is_bar = (
        ((row_p75 <= dark_thresh) & ((row_p85 - row_p15) <= 18))
        | ((row_p50 >= 218) & (row_p75 >= 236))
        # Black letterbox bar with scrolling white danmaku text: digital black median + zero real game color
        | ((row_p50 <= 6) & (row_p25 <= 4) & (row_chroma_med <= 4) & (row_colored <= 0.03))
    )
    col_is_bar = (
        ((col_p75 <= dark_thresh + 8) & ((col_p85 - col_p15) <= 18))
        | (col_p75 <= dark_thresh)
        | ((col_p50 >= 218) & (col_p75 >= 236))
        | ((col_p50 <= 44) & (col_p75 <= 54) & ((col_p75 - col_p25) <= 12) & ((col_p85 - col_p15) <= 22) & (col_chroma_med <= 12))
        | ((col_flat >= 0.72) & ((col_p85 - col_p15) <= 24))
    )

    # Scan strictly INWARD from each outer edge (tolerating thin 1-2px bright separator lines inside
    # a dark/light player chrome bar, e.g. Huya/Douyu/Bilibili/SimpleLive title & chat bars) so a dark
    # vertical seam inside the game (such as the lane next to the minimap!) can NEVER chop off the minimap!
    def _trim_outer(is_bar: np.ndarray, max_frac: float = 0.36) -> tuple[float, float]:
        n = len(is_bar)
        lim = int(n * max_frac)
        # Left / Top inward scan
        s = 0
        i = 0
        while i < lim:
            if is_bar[i]:
                s = i + 1
                i += 1
            else:
                # Allow a thin text/divider strip (<= 4 rows) ONLY if followed by >= 3 more bar rows
                j = i
                while j < min(lim, i + 5) and not is_bar[j]:
                    j += 1
                if j < lim and j + 2 < lim and is_bar[j : j + 3].all():
                    s = j + 1
                    i = j + 1
                else:
                    break
        # Right / Bottom inward scan
        e = n
        i = n - 1
        rlim = n - lim
        while i >= rlim:
            if is_bar[i]:
                e = i
                i -= 1
            else:
                j = i
                while j >= max(rlim, i - 4) and not is_bar[j]:
                    j -= 1
                if j >= rlim and j - 2 >= rlim and is_bar[j - 2 : j + 1].all():
                    e = j
                    i = j - 1
                else:
                    break
        if e - s < int(n * 0.42):
            return 0.0, 1.0
        return s / float(n), e / float(n)

    top_frac, bot_frac = _trim_outer(row_is_bar, max_frac=0.35)
    left_frac, right_frac = _trim_outer(col_is_bar, max_frac=0.38)

    nx = rect.x + int(round(left_frac * rect.w))
    ny = rect.y + int(round(top_frac * rect.h))
    nw = int(round((right_frac - left_frac) * rect.w))
    nh = int(round((bot_frac - top_frac) * rect.h))
    if nw < 320 or nh < 180:
        return rect
    # Guard against chopping dark/grayscale game fog (e.g. LoL death screen!) off an already-clean 16:9 video:
    # if the input is already 16:9 widescreen and trimming ONLY cut left/right horizontally into a narrow <1.50
    # non-widescreen crop (with no top/bottom chrome removed), keep the full 16:9 frame!
    orig_ar = rect.w / max(1.0, float(rect.h))
    new_ar = nw / max(1.0, float(nh))
    if (1.58 <= orig_ar <= 1.86) and new_ar < 1.50 and top_frac < 0.02 and bot_frac > 0.98:
        return rect
    return Rect(nx, ny, nw, nh)


def trim_letterbox(img_bgr: np.ndarray, rect: Rect, dark_thresh: int = 16) -> Rect:
    """Two-pass outer chrome & letterbox trimmer.

    Pass 1 strips outer sidebars/headers (e.g. SimpleLive/Bilibili/Douyu right Danmaku sidebar);
    Pass 2 then cleanly strips any remaining white/dark header above/below the video that previously
    had sidebar tabs ('弹幕列表') sitting on the same horizontal row!
    """
    r1 = _trim_letterbox_once(img_bgr, rect, dark_thresh=dark_thresh)
    if r1 == rect:
        return r1
    dx = max(0, r1.x - rect.x)
    dy = max(0, r1.y - rect.y)
    sub = img_bgr[dy : dy + r1.h, dx : dx + r1.w]
    if sub.size == 0:
        return r1
    r2 = _trim_letterbox_once(sub, r1, dark_thresh=dark_thresh)
    # Preserve 3px bottom margin when bottom chrome was trimmed so flush bottom HUD elements
    # (like LoL's Gold Coin / Dota 2 HP bar / DBD mouse badge) are never sliced off!
    if r2.y2 < rect.y2 - 4:
        r2 = Rect(r2.x, r2.y, r2.w, min(rect.y2 - r2.y, r2.h + 3))
    return r2


def _pick_edge_peaks(profile: np.ndarray, lo: int, hi: int, max_peaks: int = 7, min_sep: int = 6) -> list[int]:
    """Return top local-maximum indices in profile[lo:hi] separated by at least min_sep."""
    lo = max(1, lo)
    hi = min(len(profile) - 1, hi)
    if hi <= lo:
        return []
    sub = profile[lo:hi]
    order = np.argsort(-sub)
    picked: list[int] = []
    med = float(np.median(profile))
    for idx_rel in order:
        val = float(sub[idx_rel])
        if val <= med * 1.15:
            break
        pos = lo + int(idx_rel)
        if all(abs(pos - p) >= min_sep for p in picked):
            picked.append(pos)
            if len(picked) >= max_peaks:
                break
    return picked


def _detect_embedded_video_chrome_reject(img_bgr: np.ndarray, rect: Rect) -> Optional[Rect]:
    """Universal non-fullscreen <video> canvas detector via Dominant Flat-UI-Chrome Rejection + 16:9 Snap.

    Works on ALL browsers (Chrome/Edge/Firefox in Light, Dark, or Custom themes), ALL livestream websites
    (Bilibili/Douyu/Huya/Douyin/YouTube/Twitch), and ALL desktop players on the very first static frame!
    Returns a cropped physical Rect when embedded webpage/app chrome is clearly detected, else None.
    """
    H, W = img_bgr.shape[:2]
    if W < 400 or H < 220:
        return None

    ws = 480
    hs = max(120, int(round(ws * H / float(W))))
    small = cv2.resize(img_bgr, (ws, hs), interpolation=cv2.INTER_AREA)

    # 1. Sample flat pixels (3x3 max-min <= 6) in the outer page-chrome zones
    k3 = np.ones((3, 3), dtype=np.uint8)
    rng = (cv2.dilate(small, k3).astype(np.int16) - cv2.erode(small, k3).astype(np.int16)).max(axis=2)
    flat_mask = rng <= 6

    perim_mask = np.zeros((hs, ws), dtype=bool)
    perim_mask[: max(8, int(hs * 0.22)), :] = True
    perim_mask[hs - max(8, int(hs * 0.14)) :, :] = True
    perim_mask[:, ws - max(8, int(ws * 0.20)) :] = True
    perim_mask[:, : max(4, int(ws * 0.04))] = True

    chrome_flat = small[flat_mask & perim_mask]
    if len(chrome_flat) < ws * hs * 0.06:
        return None

    q_px = (chrome_flat // 12) * 12
    vals, cnts = np.unique(q_px.reshape(-1, 3), axis=0, return_counts=True)
    order = np.argsort(-cnts)
    min_c = max(20, int(perim_mask.sum() * 0.015))
    top_cols = [vals[i].astype(np.float32) + 6.0 for i in order[:5] if cnts[i] >= min_c]
    if not top_cols:
        return None

    # 2. Classify pixels matching dominant solid UI background colors (L_inf <= 16)
    s_f = small.astype(np.float32)
    dmin = np.full((hs, ws), 999.0, dtype=np.float32)
    for c in top_cols:
        d = np.abs(s_f - c).max(axis=2)
        dmin = np.minimum(dmin, d)
    is_ui_bg = (dmin <= 16.0).astype(np.float32)

    ui_dens = cv2.boxFilter(is_ui_bg, ddepth=-1, ksize=(17, 17))
    vid_prob = np.clip((0.52 - ui_dens) / 0.30, 0.0, 1.0)
    if float(vid_prob.mean()) >= 0.84:
        return None

    # 3. Extract largest solid dense-video island
    bin_v = (ui_dens <= 0.46).astype(np.uint8)
    bin_v = cv2.morphologyEx(bin_v, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    bin_v = cv2.morphologyEx(bin_v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19)))
    num, _, stats, _ = cv2.connectedComponentsWithStats(bin_v)
    best_cc = None
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if bw < int(ws * 0.36) or bh < int(hs * 0.34):
            continue
        if area / float(bw * bh) < 0.60:
            continue
        if best_cc is None or area > best_cc[4]:
            best_cc = (int(x), int(y), int(x + bw), int(y + bh), int(area))
    if best_cc is None:
        return None

    cx1, cy1, cx2, cy2, _ = best_cc
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    def _snap_x(x_est: int, y1: int, y2: int, is_left: bool) -> int:
        lo, hi = max(0, x_est - 22), min(ws - 1, x_est + 22)
        best = (x_est, -1e9)
        for x in range(lo, hi + 1):
            if is_left:
                in_m = float((1.0 - is_ui_bg[y1:y2, x : min(ws, x + 5)]).mean())
                out_m = float((1.0 - is_ui_bg[y1:y2, max(0, x - 5) : x]).mean()) if x >= 2 else 0.0
            else:
                in_m = float((1.0 - is_ui_bg[y1:y2, max(0, x - 5) : x]).mean())
                out_m = float((1.0 - is_ui_bg[y1:y2, x : min(ws, x + 5)]).mean()) if x <= ws - 2 else 0.0
            edge_s = min(1.5, float(gx[y1:y2, x].mean()) / 28.0)
            sc = (in_m - out_m) * 1.6 + edge_s * 0.65
            if sc > best[1]:
                best = (x, sc)
        return best[0]

    def _snap_y(y_est: int, x1: int, x2: int, is_top: bool) -> int:
        lo, hi = max(0, y_est - 22), min(hs - 1, y_est + 22)
        best = (y_est, -1e9)
        for y in range(lo, hi + 1):
            if is_top:
                in_m = float((1.0 - is_ui_bg[y : min(hs, y + 5), x1:x2]).mean())
                out_m = float((1.0 - is_ui_bg[max(0, y - 5) : y, x1:x2]).mean()) if y >= 2 else 0.0
            else:
                in_m = float((1.0 - is_ui_bg[max(0, y - 5) : y, x1:x2]).mean())
                out_m = float((1.0 - is_ui_bg[y : min(hs, y + 5), x1:x2]).mean()) if y <= hs - 2 else 0.0
            edge_s = min(1.5, float(gy[y, x1:x2].mean()) / 28.0)
            sc = (in_m - out_m) * 1.6 + edge_s * 0.65
            if sc > best[1]:
                best = (y, sc)
        return best[0]

    rx1 = _snap_x(cx1, cy1, cy2, True)
    rx2 = _snap_x(cx2, cy1, cy2, False)
    ry1 = _snap_y(cy1, rx1, rx2, True)
    ry2 = _snap_y(cy2, rx1, rx2, False)

    # Anti-over-crop per-side guard: only keep a trimmed margin if the discarded strip is genuinely flat UI chrome!
    if rx1 <= 4 or float(is_ui_bg[ry1:ry2, :rx1].mean()) < 0.48:
        rx1 = 0
    if rx2 >= ws - 4 or float(is_ui_bg[ry1:ry2, rx2:].mean()) < 0.48:
        rx2 = ws
    if ry1 <= 4 or float(is_ui_bg[:ry1, rx1:rx2].mean()) < 0.45:
        ry1 = 0
    if ry2 >= hs - 4 or float(is_ui_bg[ry2:, rx1:rx2].mean()) < 0.45:
        ry2 = hs

    # Preserve 2-4px at the bottom edge when a dark bottom HUD bar (e.g. LoL Gold Coin / Dota 2 HP bar)
    # sits flush against the player's bottom border!
    if ry2 < hs - 4:
        ry2 = min(hs, ry2 + 2)

    bw, bh = rx2 - rx1, ry2 - ry1
    # If translucent bottom player control bar (e.g. Bilibili '2:35:10 1080P') clipped ~10-20px off bottom,
    # making ar slightly wider than 16:9 (1.80..1.98), smoothly restore exact 16:9 bottom edge!
    if bh > 0 and 1.80 < (bw / float(bh)) <= 1.98:
        target_bh = int(round(bw / 1.778))
        extra = target_bh - bh
        if 2 <= extra <= int(hs * 0.08) and (ry2 + extra) <= hs:
            ry2 += extra
            bh = ry2 - ry1

    if bw < int(ws * 0.36) or bh < int(hs * 0.34):
        return None
    ar = bw / float(bh)
    if not (1.30 <= ar <= 2.18):
        return None
    if bw >= int(ws * 0.95) and bh >= int(hs * 0.93):
        return None

    sx = W / float(ws)
    sy = H / float(hs)
    return Rect(
        rect.x + int(round(rx1 * sx)),
        rect.y + int(round(ry1 * sy)),
        int(round(bw * sx)),
        int(round(bh * sy)),
    )


def detect_video_canvas_rect(
    img_bgr: np.ndarray,
    rect: Rect,
    motion_map: Optional[np.ndarray] = None,
    allow_embedded_crop: bool = True,
) -> Rect:
    """Automatically detect & crop the active video player canvas inside a browser or desktop player window.

    Combines:
      1. Dominant Flat-UI-Chrome Rejection (`_detect_embedded_video_chrome_reject`) — instantly isolates
         embedded `<video>` rectangles inside Chrome/Edge/Firefox/Bilibili/Douyu/Huya/YouTube/Twitch!
      2. Uniform dark/light bar & player-chrome trimming (`trim_letterbox`)
      3. Legacy Sobel + temporal motion fallback for edge cases!
    """
    if img_bgr is None or img_bgr.size == 0 or rect.w < 360 or rect.h < 200:
        return rect

    base_rect = trim_letterbox(img_bgr, rect)
    if not allow_embedded_crop:
        return base_rect

    # If outer uniform bar/chrome trimming ALREADY stripped substantial borders (>=8% W or >=8% H)
    # and yielded a clean 16:9 / 16:10 canvas (SimpleLive / black letterboxes), lock directly onto base_rect!
    if base_rect != rect and base_rect.h > 0 and (base_rect.w <= int(rect.w * 0.92) or base_rect.h <= int(rect.h * 0.92)):
        base_ar = base_rect.w / float(base_rect.h)
        if 1.54 <= base_ar <= 1.88:
            return base_rect

    # Next run Dominant Flat-UI-Chrome Rejection on the remaining region (handles complex webpages like
    # Bilibili / Douyu / Huya / YouTube / Twitch in Chrome/Edge/Firefox on the very first static frame!)
    dx0_c = base_rect.x - rect.x
    dy0_c = base_rect.y - rect.y
    sub_c = img_bgr[dy0_c : dy0_c + base_rect.h, dx0_c : dx0_c + base_rect.w]
    if sub_c.size > 0:
        chrome_crop = _detect_embedded_video_chrome_reject(sub_c, base_rect)
        if chrome_crop is not None:
            return chrome_crop

    dx0 = base_rect.x - rect.x
    dy0 = base_rect.y - rect.y
    sub_bgr = img_bgr[dy0 : dy0 + base_rect.h, dx0 : dx0 + base_rect.w]
    if sub_bgr.size == 0 or base_rect.w < 420 or base_rect.h < 240:
        return base_rect

    ws = 320
    hs = max(100, min(240, int(round(ws * base_rect.h / max(1.0, float(base_rect.w))))))
    small = cv2.resize(sub_bgr, (ws, hs), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    mag = gx + gy
    tex = np.clip((mag - 12.0) / 36.0, 0.0, 1.0)
    tex = cv2.boxFilter(tex, ddepth=-1, ksize=(7, 7))

    # Fuse temporal motion map (projected into base_rect) when available from live playback
    has_motion = False
    if motion_map is not None and motion_map.ndim == 2 and motion_map.size > 0:
        mh, mw = motion_map.shape[:2]
        mx1 = int(round((dx0 / max(1.0, float(rect.w))) * mw))
        my1 = int(round((dy0 / max(1.0, float(rect.h))) * mh))
        mx2 = max(mx1 + 4, int(round(((dx0 + base_rect.w) / max(1.0, float(rect.w))) * mw)))
        my2 = max(my1 + 4, int(round(((dy0 + base_rect.h) / max(1.0, float(rect.h))) * mh)))
        m_sub = motion_map[max(0, my1) : min(mh, my2), max(0, mx1) : min(mw, mx2)]
        if m_sub.size > 0:
            m_res = cv2.resize(m_sub.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
            if float(np.percentile(m_res, 90)) >= 0.22:
                has_motion = True
                act = 0.65 * np.clip(m_res, 0.0, 1.0) + 0.35 * tex
            else:
                act = tex
        else:
            act = tex
    else:
        act = tex

    total_act = float(act.sum())
    if total_act < ws * hs * 0.04:
        return base_rect

    # 1D Sobel divider line strength + sharp activity step edges
    h_edge = gy.mean(axis=1)
    v_edge = gx.mean(axis=0)
    row_a = act.mean(axis=1)
    col_a = act.mean(axis=0)
    h_step = np.zeros(hs, dtype=np.float32)
    v_step = np.zeros(ws, dtype=np.float32)
    h_step[2:-2] = np.abs(row_a[4:] - row_a[:-4])
    v_step[2:-2] = np.abs(col_a[4:] - col_a[:-4])

    h_norm = h_edge / (float(h_edge.max()) + 1e-5)
    v_norm = v_edge / (float(v_edge.max()) + 1e-5)
    hs_norm = h_step / (float(h_step.max()) + 1e-5)
    vs_norm = v_step / (float(v_step.max()) + 1e-5)

    h_comb = 0.65 * h_norm + 0.35 * hs_norm
    v_comb = 0.65 * v_norm + 0.35 * vs_norm

    top_cands = sorted(set([0] + _pick_edge_peaks(h_norm, int(hs * 0.03), int(hs * 0.36), max_peaks=5, min_sep=4) + _pick_edge_peaks(h_comb, int(hs * 0.03), int(hs * 0.36), max_peaks=4, min_sep=5)))
    bot_cands = sorted(set([hs] + _pick_edge_peaks(h_norm, int(hs * 0.52), int(hs * 0.97), max_peaks=5, min_sep=4) + _pick_edge_peaks(h_comb, int(hs * 0.52), int(hs * 0.97), max_peaks=4, min_sep=5)))
    left_cands = sorted(set([0] + _pick_edge_peaks(v_norm, int(ws * 0.03), int(ws * 0.34), max_peaks=5, min_sep=4) + _pick_edge_peaks(v_comb, int(ws * 0.03), int(ws * 0.34), max_peaks=4, min_sep=5)))
    right_cands = sorted(set([ws] + _pick_edge_peaks(v_norm, int(ws * 0.52), int(ws * 0.97), max_peaks=5, min_sep=4) + _pick_edge_peaks(v_comb, int(ws * 0.52), int(ws * 0.97), max_peaks=4, min_sep=5)))

    integ = cv2.integral(act)

    def _box_sum(x1: int, y1: int, x2: int, y2: int) -> float:
        return float(integ[y2, x2] - integ[y1, x2] - integ[y2, x1] + integ[y1, x1])

    def _score_box(lx: int, ty: int, rx: int, by: int) -> tuple[float, bool]:
        bw = rx - lx
        bh = by - ty
        if bw < int(ws * 0.38) or bh < int(hs * 0.35):
            return -1e9, False
        ar = bw / float(bh)
        if not (1.38 <= ar <= 2.22):
            return -1e9, False

        in_sum = _box_sum(lx, ty, rx, by)
        in_area = float(bw * bh)
        in_mean = in_sum / in_area
        if in_mean < 0.12:
            return -1e9, False

        cov = in_sum / max(1e-5, total_act)
        if cov < (0.76 if has_motion else 0.72):
            return -1e9, False

        # Strict per-side anti-over-crop check: every trimmed strip MUST be genuinely quiet (non-video)!
        trim_limit = (0.48 if has_motion else 0.52) * in_mean
        edge_acc = 0.0
        n_trimmed = 0
        if ty > 4:
            if _box_sum(lx, 0, rx, ty) / float(bw * ty) > trim_limit:
                return -1e9, False
            edge_acc += float(h_comb[ty])
            n_trimmed += 1
        if by < hs - 4:
            if _box_sum(lx, by, rx, hs) / float(bw * (hs - by)) > trim_limit:
                return -1e9, False
            edge_acc += float(h_comb[by])
            n_trimmed += 1
        if lx > 4:
            if _box_sum(0, ty, lx, by) / float(lx * bh) > trim_limit:
                return -1e9, False
            edge_acc += float(v_comb[lx])
            n_trimmed += 1
        if rx < ws - 4:
            if _box_sum(rx, ty, ws, by) / float((ws - rx) * bh) > trim_limit:
                return -1e9, False
            edge_acc += float(v_comb[rx])
            n_trimmed += 1

        out_area = float(ws * hs) - in_area
        out_mean = (total_act - in_sum) / out_area if out_area > 10.0 else 0.0

        # Aspect ratio bonus centered on 16:9 (1.778) and 16:10 (1.60)
        ar_16_9 = float(np.exp(-0.5 * ((ar - 1.778) / 0.09) ** 2))
        ar_16_10 = float(np.exp(-0.5 * ((ar - 1.600) / 0.07) ** 2))
        ar_bonus = max(0.16 * ar_16_9, 0.11 * ar_16_10)
        edge_bonus = 0.08 * (edge_acc / n_trimmed) if n_trimmed > 0 else 0.0
        area_bonus = 0.05 * (in_area / float(ws * hs))

        sc = (in_mean - 1.15 * out_mean) + ar_bonus + edge_bonus + area_bonus
        return sc, True

    full_sc, full_ok = _score_box(0, 0, ws, hs)
    best_sc = full_sc if full_ok else -1e9
    best_box = (0, 0, ws, hs)

    for ty in top_cands:
        for by in bot_cands:
            if by - ty < int(hs * 0.35):
                continue
            for lx in left_cands:
                for rx in right_cands:
                    if rx - lx < int(ws * 0.38):
                        continue
                    sc, ok = _score_box(lx, ty, rx, by)
                    if ok and sc > best_sc:
                        best_sc = sc
                        best_box = (lx, ty, rx, by)

    lx, ty, rx, by = best_box
    if best_box == (0, 0, ws, hs):
        return base_rect
    # Only crop tighter than base_rect if there is a clear contrast/aspect gain AND meaningful trim (>=4%)
    if full_ok and (best_sc - full_sc) < 0.075:
        return base_rect
    if (rx - lx) > int(ws * 0.96) and (by - ty) > int(hs * 0.96):
        return base_rect

    nx = base_rect.x + int(round((lx / float(ws)) * base_rect.w))
    ny = base_rect.y + int(round((ty / float(hs)) * base_rect.h))
    nw = int(round(((rx - lx) / float(ws)) * base_rect.w))
    nh = int(round(((by - ty) / float(hs)) * base_rect.h))
    if nw < 360 or nh < 200:
        return base_rect
    return Rect(nx, ny, nw, nh)
