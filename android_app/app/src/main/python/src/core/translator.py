"""Unified offline-cached English -> Simplified Chinese auto-translator for all 7 games.

Ensures that whenever ANY game releases a brand-new patch, hero, champion, chapter, augment, item,
perk, weapon, or card whose official API temporarily or permanently returns English strings:
  1. Existing verified Chinese translations are 100% preserved.
  2. Any newly introduced English names/descriptions/notes are batch-translated to crisp Simplified
     Chinese via free public translation endpoints (Google Translate GTX -> MyMemory fallback) with
     gaming terminology normalization.
  3. All translations are persisted in `data/zh_translation_cache.json` for instant future reuse.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from src.config import get_data_dir

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_WORD_RE = re.compile(r"[A-Za-z]{3,}")
_KEEP_EXACT = {
    "K/DA", "TFT", "JCC", "DBD", "LOL", "DOTA", "DOTA2", "ARAM", "EMO", "EDM", "HP", "MP",
    "AD", "AP", "CD", "DPS", "AOE", "DOT", "VFX", "MVP", "FPS", "RPG", "SMG", "LMG",
}

# Domain terminology polish applied after machine translation so gaming text reads naturally in Chinese
_GLOSSARY_FIXES: tuple[tuple[str, str], ...] = (
    ("幸存者", "逃生者"),
    ("发电机修好", "发电机修理完成"),
    ("恐怖半径", "恐惧范围"),
    ("恐怖范围", "恐惧范围"),
    ("无法被检测到", "无法侦测"),
    ("无法察觉", "浑然不觉"),
    ("毫无察觉", "浑然不觉"),
    ("受虐狂钩", "天灾钩"),
    ("天灾挂钩", "天灾钩"),
    ("咒术：", "厄咒："),
    ("恩惠：", "恩赐："),
    ("暴露状态", "危险状态"),
    ("疲倦状态", "疲惫状态"),
    ("损坏状态", "不治状态"),
    ("残缺状态", "重伤状态"),
    ("流血状态", "出血状态"),
    ("气场阅读", "气场解读"),
    ("痴迷", "血祭品"),
    ("执念", "血祭品"),
    ("阿哈利姆的权杖", "阿哈利姆神杖"),
    ("阿哈利姆的碎片", "阿哈利姆魔晶"),
    ("法力消耗", "魔法消耗"),
    ("冷却时间：", "冷却："),
)

_CACHE_LOCK = threading.Lock()
_CACHE_MAP: Optional[dict[str, str]] = None


def _cache_path() -> Path:
    return get_data_dir() / "zh_translation_cache.json"


def _load_cache() -> dict[str, str]:
    global _CACHE_MAP
    with _CACHE_LOCK:
        if _CACHE_MAP is not None:
            return _CACHE_MAP
        p = _cache_path()
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    _CACHE_MAP = {str(k): str(v) for k, v in data.items() if v}
                    return _CACHE_MAP
            except Exception:
                pass
        _CACHE_MAP = {}
        return _CACHE_MAP


def _save_cache(cache: dict[str, str]) -> None:
    with _CACHE_LOCK:
        try:
            _cache_path().write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass


def needs_zh_translation(text: str) -> bool:
    """Return True if `text` is primarily untranslated English prose or an untranslated English title."""
    s = (text or "").strip()
    if len(s) < 3 or s.upper() in _KEEP_EXACT:
        return False
    # Ignore URLs, file paths, internal snake_case identifiers
    if s.startswith(("http://", "https://", "item_", "npc_", "ability_")):
        return False
    if "_" in s and " " not in s:
        return False
    en_words = _EN_WORD_RE.findall(s)
    if not en_words:
        return False
    cjk_cnt = len(_CJK_RE.findall(s))
    en_chars = sum(len(w) for w in en_words)
    # Short title (no Chinese at all, >= 1 English word of len >= 3)
    if cjk_cnt == 0 and en_chars >= 4:
        return True
    # Mixed text where English clearly dominates (> 65% English characters and >= 12 English chars)
    if en_chars >= 12 and en_chars > cjk_cnt * 2.5:
        return True
    return False


def _polish_zh(text: str) -> str:
    out = (text or "").strip()
    for src, dst in _GLOSSARY_FIXES:
        if src in out:
            out = out.replace(src, dst)
    return out


def _translate_google_single(client: httpx.Client, text: str) -> str:
    r = client.get(
        "https://translate.googleapis.com/translate_a/single",
        params={"client": "gtx", "sl": "en", "tl": "zh-CN", "dt": "t", "q": text},
    )
    r.raise_for_status()
    arr = r.json()
    if isinstance(arr, list) and arr and isinstance(arr[0], list):
        parts = [str(seg[0]) for seg in arr[0] if isinstance(seg, list) and seg and seg[0]]
        return "".join(parts).strip()
    return ""


def _translate_mymemory_single(client: httpx.Client, text: str) -> str:
    r = client.get(
        "https://api.mymemory.translated.net/get",
        params={"q": text[:450], "langpair": "en|zh-CN"},
    )
    r.raise_for_status()
    data = r.json()
    rd = data.get("responseData") if isinstance(data, dict) else None
    if isinstance(rd, dict) and rd.get("translatedText"):
        out = str(rd["translatedText"]).strip()
        if "MYMEMORY WARNING" not in out.upper():
            return out
    return ""


def translate_batch_en_to_zh(
    texts: list[str],
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    timeout: float = 10.0,
) -> dict[str, str]:
    """Batch-translate unique English strings to Simplified Chinese using cache + free online endpoints."""
    cache = _load_cache()
    unique = list(dict.fromkeys(t.strip() for t in texts if needs_zh_translation(t)))
    result: dict[str, str] = {}
    missing: list[str] = []
    for t in unique:
        if t in cache and cache[t]:
            result[t] = cache[t]
        else:
            missing.append(t)

    if not missing:
        return result

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    total = len(missing)
    done = 0
    sep = "\n@@SEG@@\n"

    try:
        with httpx.Client(headers=headers, timeout=timeout, follow_redirects=True) as client:
            # Group into ~1800-char batches for fast parallel-free throughput
            idx = 0
            while idx < total:
                batch: list[str] = []
                cur_len = 0
                while idx < total and len(batch) < 18:
                    item = missing[idx]
                    if batch and cur_len + len(item) + len(sep) > 1800:
                        break
                    batch.append(item)
                    cur_len += len(item) + len(sep)
                    idx += 1

                if progress_cb:
                    progress_cb(done, total, f"正在自动翻译新增英文词条 ({done}/{total})...")

                translated_ok = False
                if len(batch) > 1:
                    try:
                        joined = sep.join(batch)
                        tr_joined = _translate_google_single(client, joined)
                        parts = re.split(r"\s*@@\s*SEG\s*@@\s*", tr_joined)
                        if len(parts) == len(batch):
                            for src_t, dst_t in zip(batch, parts):
                                clean_zh = _polish_zh(dst_t)
                                if clean_zh and _CJK_RE.search(clean_zh):
                                    result[src_t] = clean_zh
                                    cache[src_t] = clean_zh
                            translated_ok = True
                    except Exception:
                        translated_ok = False

                if not translated_ok:
                    for src_t in batch:
                        zh = ""
                        try:
                            zh = _translate_google_single(client, src_t)
                        except Exception:
                            zh = ""
                        if not zh:
                            try:
                                zh = _translate_mymemory_single(client, src_t)
                            except Exception:
                                zh = ""
                        clean_zh = _polish_zh(zh)
                        if clean_zh and _CJK_RE.search(clean_zh):
                            result[src_t] = clean_zh
                            cache[src_t] = clean_zh
                        time.sleep(0.05)

                done += len(batch)
    except Exception:
        pass

    if result:
        _save_cache(cache)
    if progress_cb:
        progress_cb(total, total, f"新增词条翻译完成（共翻译 {len(result)} 条）")
    return result


# Fields eligible for automatic Chinese translation inside local JSON databases
_TRANSLATABLE_KEYS = frozenset({
    "name",
    "description",
    "summary",
    "lore",
    "notes",
    "stats",
    "scepter_desc",
    "shard_desc",
    "active_desc",
    "passive_desc",
    "title",
    "text",
})
# Never overwrite explicit English reference fields or internal enum keys!
_SKIP_KEYS = frozenset({
    "english_name",
    "en_name",
    "internal_name",
    "short_name",
    "id",
    "icon_file",
    "icon_path",
    "portrait_file",
    "portrait_path",
    "uuid",
    "patch",
    "version",
    "season",
    "rarity",
    "tier",
    "item_type",
    "killer",
    "card_id",
    "role",
    "owner",
    "character",
    "kind",
    "type",
    "category",
    "slot",
    "key",
})


def _collect_english_strings(node: Any, out: list[str], parent_key: str = "") -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if k in _SKIP_KEYS:
                continue
            if isinstance(v, str):
                if k in _TRANSLATABLE_KEYS and needs_zh_translation(v):
                    out.append(v)
            elif isinstance(v, list):
                if k in _TRANSLATABLE_KEYS:
                    for elem in v:
                        if isinstance(elem, str) and needs_zh_translation(elem):
                            out.append(elem)
                        elif isinstance(elem, (dict, list)):
                            _collect_english_strings(elem, out, k)
                else:
                    for elem in v:
                        if isinstance(elem, (dict, list)):
                            _collect_english_strings(elem, out, k)
            elif isinstance(v, dict):
                _collect_english_strings(v, out, k)
    elif isinstance(node, list):
        for elem in node:
            if isinstance(elem, (dict, list)):
                _collect_english_strings(elem, out, parent_key)


def _apply_translations(node: Any, tr_map: dict[str, str], parent_key: str = "") -> int:
    changed = 0
    if isinstance(node, dict):
        for k, v in list(node.items()):
            if k in _SKIP_KEYS:
                continue
            if isinstance(v, str):
                if k in _TRANSLATABLE_KEYS:
                    sv = v.strip()
                    if sv in tr_map and tr_map[sv] != sv:
                        node[k] = tr_map[sv]
                        changed += 1
            elif isinstance(v, list):
                if k in _TRANSLATABLE_KEYS:
                    for idx, elem in enumerate(v):
                        if isinstance(elem, str):
                            se = elem.strip()
                            if se in tr_map and tr_map[se] != se:
                                v[idx] = tr_map[se]
                                changed += 1
                        elif isinstance(elem, (dict, list)):
                            changed += _apply_translations(elem, tr_map, k)
                else:
                    for elem in v:
                        if isinstance(elem, (dict, list)):
                            changed += _apply_translations(elem, tr_map, k)
            elif isinstance(v, dict):
                changed += _apply_translations(v, tr_map, k)
    elif isinstance(node, list):
        for elem in node:
            if isinstance(elem, (dict, list)):
                changed += _apply_translations(elem, tr_map, parent_key)
    return changed


def translate_game_json_files(
    game_id: str,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> int:
    """Scan a game's local JSON database(s), auto-translate any newly added English entries to Chinese, and save."""
    gdir = get_data_dir() / game_id
    if not gdir.exists():
        return 0
    json_files = [
        p for p in sorted(gdir.glob("*.json"))
        if p.name not in ("sync_meta.json", "update_state.json") and not p.name.startswith(".")
    ]
    if not json_files:
        return 0

    total_translated = 0
    for jp in json_files:
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        pending: list[str] = []
        _collect_english_strings(data, pending)
        if not pending:
            continue
        tr_map = translate_batch_en_to_zh(pending, progress_cb=progress_cb)
        if not tr_map:
            continue
        n_changed = _apply_translations(data, tr_map)
        if n_changed > 0:
            jp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            total_translated += n_changed
    return total_translated
