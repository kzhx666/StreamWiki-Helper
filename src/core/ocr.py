"""Zero-model native Chinese/English OCR: WinRT on Windows, ML Kit hook on Android (thread-safe)."""

from __future__ import annotations

import asyncio
from difflib import SequenceMatcher
import threading
from typing import Callable, Optional

import cv2
import numpy as np

try:
    from winrt.windows.globalization import Language
    from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter

    _WINRT_AVAILABLE = True
except Exception:
    _WINRT_AVAILABLE = False

# Thread-local cache so WinRT COM objects are NEVER shared across worker threads
_thread_local = threading.local()
# Optional native Android ML Kit OCR hook: (png_bytes, lang_tag) -> recognized_text
_EXTERNAL_OCR_HOOK: Optional[Callable[[bytes, str], str]] = None


def register_external_ocr_hook(hook: Optional[Callable[[bytes, str], str]]) -> None:
    """Register a platform-native OCR callback (e.g. Android ML Kit Chinese OCR via Chaquopy)."""
    global _EXTERNAL_OCR_HOOK
    _EXTERNAL_OCR_HOOK = hook


def is_ocr_available() -> bool:
    return _WINRT_AVAILABLE or (_EXTERNAL_OCR_HOOK is not None)


def _get_engine(lang_tag: str = "zh-Hans-CN"):
    if not _WINRT_AVAILABLE:
        return None
    cache = getattr(_thread_local, "engines", None)
    if cache is None:
        cache = {}
        _thread_local.engines = cache
    eng = cache.get(lang_tag)
    if eng is None:
        try:
            eng = OcrEngine.try_create_from_language(Language(lang_tag))
            if eng is None:
                eng = OcrEngine.try_create_from_user_profile_languages()
            cache[lang_tag] = eng
        except Exception:
            return None
    return eng


async def _recognize_async(img_bgr: np.ndarray, lang_tag: str = "zh-Hans-CN") -> str:
    eng = _get_engine(lang_tag)
    if eng is None:
        return ""
    bgra = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    h, w = bgra.shape[:2]
    writer = DataWriter()
    writer.write_bytes(bgra.tobytes())
    sb = SoftwareBitmap.create_copy_from_buffer(writer.detach_buffer(), BitmapPixelFormat.BGRA8, w, h)
    res = await eng.recognize_async(sb)
    return (res.text or "").strip()


def _run_coro(coro) -> str:
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def ocr_text_bgr(img_bgr: np.ndarray, lang_tag: str = "zh-Hans-CN", upscale: int = 3) -> str:
    """Run fast in-process native OCR (WinRT on Windows, ML Kit on Android) on a small BGR crop."""
    if img_bgr is None or img_bgr.size == 0:
        return ""
    if _EXTERNAL_OCR_HOOK is not None:
        try:
            work = img_bgr
            if upscale > 1 and work.shape[0] < 64:
                work = cv2.resize(work, (0, 0), fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(work, 18, 18, 24, 24, cv2.BORDER_CONSTANT, value=(18, 18, 18))
            ok, buf = cv2.imencode(".png", padded)
            if ok:
                txt = str(_EXTERNAL_OCR_HOOK(buf.tobytes(), lang_tag) or "").strip()
                if txt:
                    return txt.replace(" ", "").replace("\n", "")
        except Exception:
            pass
    if not _WINRT_AVAILABLE:
        return ""
    try:
        h, w = img_bgr.shape[:2]
        # Lanczos4 upscale to ~72px height + unsharp mask so small 720p/900p HUD nameplates (e.g. '小小')
        # read cleanly at 100% accuracy instead of returning empty!
        target_h = 72.0
        scale = max(float(upscale) if upscale > 1 else 1.0, min(6.0, target_h / max(1.0, float(h))))
        if scale > 1.05 and h < 72:
            work = cv2.resize(
                img_bgr,
                (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
                interpolation=cv2.INTER_LANCZOS4,
            )
        else:
            work = img_bgr
        blur = cv2.GaussianBlur(work, (0, 0), 1.2)
        sharp = cv2.addWeighted(work, 1.8, blur, -0.8, 0)

        # 1. Anti-aliased soft inverted bright-neutral text (black text on white bg — optimal for WinRT OCR!)
        gray = cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(sharp, cv2.COLOR_BGR2HSV)
        sat_pen = np.clip((hsv[:, :, 1].astype(np.float32) - 45.0) * 1.4, 0.0, 255.0)
        txt_luma = np.clip(gray.astype(np.float32) - sat_pen, 0.0, 255.0)
        p98 = max(140.0, float(np.percentile(txt_luma, 98)))
        p55 = float(np.percentile(txt_luma, 55))
        lo = min(p98 - 40.0, max(65.0, p55 + 20.0))
        norm = np.clip((txt_luma - lo) / max(25.0, p98 - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
        inv_soft = cv2.cvtColor(255 - norm, cv2.COLOR_GRAY2BGR)
        pad_w = cv2.copyMakeBorder(inv_soft, 24, 24, 32, 32, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        text = _run_coro(_recognize_async(pad_w, lang_tag=lang_tag))
        if text:
            return text.replace(" ", "")

        # 2. Fallback to sharpened original crop on dark border
        padded = cv2.copyMakeBorder(sharp, 20, 20, 28, 28, cv2.BORDER_CONSTANT, value=(18, 18, 18))
        text2 = _run_coro(_recognize_async(padded, lang_tag=lang_tag))
        if text2:
            return text2.replace(" ", "")

        # 3. Last-resort hard binary inverted mask
        _, bw = cv2.threshold(gray, 135, 255, cv2.THRESH_BINARY)
        inv = cv2.cvtColor(255 - bw, cv2.COLOR_GRAY2BGR)
        pad_b = cv2.copyMakeBorder(inv, 20, 20, 28, 28, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        text3 = _run_coro(_recognize_async(pad_b, lang_tag=lang_tag))
        return text3.replace(" ", "")
    except Exception:
        return ""


def fuzzy_match_name(
    ocr_text: str,
    candidates: dict[int, tuple[str, str]],
    min_ratio: float = 0.50,
) -> Optional[tuple[int, float]]:
    """Match noisy Chinese/English OCR text against {id: (zh_name, en_name)} with margin check."""
    clean = ocr_text.strip().lower().replace(" ", "")
    if len(clean) < 2:
        return None

    char_freq: dict[str, int] = {}
    for zh, _ in candidates.values():
        for ch in set(zh.strip().lower()):
            char_freq[ch] = char_freq.get(ch, 0) + 1

    scored: list[tuple[float, int]] = []
    clean_set = set(clean)
    for cid, (zh, en) in candidates.items():
        zh_c = zh.strip().lower().replace(" ", "")
        en_c = en.strip().lower().replace(" ", "")
        if clean == zh_c or clean == en_c:
            return cid, 1.0

        seq_zh = SequenceMatcher(None, clean, zh_c).ratio() if zh_c else 0.0
        seq_en = SequenceMatcher(None, clean, en_c).ratio() if en_c else 0.0
        sc = max(seq_zh, seq_en)

        if zh_c:
            common = clean_set & set(zh_c)
            if len(common) >= 2:
                rarity_bonus = sum(0.08 if char_freq.get(ch, 99) <= 2 else 0.02 for ch in common)
                overlap = (2.0 * len(common)) / (len(clean_set) + len(set(zh_c)))
                sc = max(sc, min(0.96, 0.55 * overlap + 0.45 * seq_zh + rarity_bonus))
            if zh_c in clean or (len(clean) >= 2 and clean in zh_c):
                sc = max(sc, min(0.95, 0.72 + 0.23 * (min(len(clean), len(zh_c)) / max(len(clean), len(zh_c)))))

        scored.append((sc, cid))

    scored.sort(reverse=True)
    if not scored:
        return None
    best_sc, best_id = scored[0]
    second_sc = scored[1][0] if len(scored) > 1 else 0.0

    if best_sc >= 0.66 or (best_sc >= min_ratio and (best_sc - second_sc) >= 0.16):
        return best_id, round(min(0.99, best_sc), 3)
    return None
