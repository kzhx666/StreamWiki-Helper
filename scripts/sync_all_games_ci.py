"""Headless CI data sync script for GitHub Actions release builds.

Synchronizes all 7 supported games (official Chinese JSONs + icons + vector indices)
concurrently, writes clean default `data/config.json` & `data/update_state.json`,
and optionally builds Android's compact `data_bundle.zip` in the same run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import AppConfig, get_data_dir
from src.core.update_manager import check_all_games_updates, load_update_state, save_update_state, sync_and_translate_game
from src.games.dbd.adapter import DbdAdapter
from src.games.dota2.adapter import Dota2Adapter
from src.games.hearthstone.adapter import HearthstoneAdapter
from src.games.lol.adapter import LoLAdapter
from src.games.tft.adapter import JccAdapter, TftAdapter
from src.games.valorant.adapter import ValorantAdapter


def sync_one(gid: str, adapter) -> tuple[str, bool, str, float]:
    t0 = time.perf_counter()
    last_msg = ""
    for attempt in range(1, 3):
        try:
            ok, msg, n_tr = sync_and_translate_game(gid, adapter, force_icons=False)
            last_msg = f"{msg} (translated={n_tr})"
            if ok:
                return gid, True, last_msg, time.perf_counter() - t0
            print(f"[{gid}] attempt {attempt} returned ok=False: {last_msg}", flush=True)
        except Exception as exc:
            last_msg = f"{type(exc).__name__}: {exc}"
            print(f"[{gid}] attempt {attempt} raised: {last_msg}", flush=True)
        time.sleep(2.0)
    return gid, False, last_msg, time.perf_counter() - t0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-android-bundle", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    adapters = {
        "dota2": Dota2Adapter(),
        "lol": LoLAdapter(),
        "tft": TftAdapter(),
        "jcc": JccAdapter(),
        "dbd": DbdAdapter(),
        "valorant": ValorantAdapter(),
        "hearthstone": HearthstoneAdapter(),
    }

    print(f"Starting parallel 7-game official data sync into {get_data_dir()} ...", flush=True)
    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(sync_one, gid, ad): gid for gid, ad in adapters.items()}
        for fut in as_completed(futs):
            gid, ok, msg, dt = fut.result()
            status = "OK" if ok else "FAIL"
            print(f"  [{status}] {gid:12s} ({dt:5.1f}s): {msg}", flush=True)
            if not ok:
                failures.append((gid, msg))

    # Write pristine factory-default config.json
    cfg_path = get_data_dir() / "config.json"
    cfg_path.write_text(json.dumps(asdict(AppConfig()), ensure_ascii=False, indent=2), encoding="utf-8")

    # Record current remote versions into update_state.json so users start clean
    try:
        infos = check_all_games_updates(adapters)
        st = load_update_state()
        for info in infos:
            if info.remote_version:
                st[info.game_id] = {
                    "version": info.remote_version,
                    "synced_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
        save_update_state(st)
        print("Recorded latest 7-game versions into data/update_state.json", flush=True)
    except Exception as exc:
        print(f"Warning: update_state.json version probe skipped: {exc}", flush=True)

    print(f"7-game sync completed in {time.perf_counter() - t_all:.1f}s (failures={len(failures)})", flush=True)
    if failures:
        for gid, msg in failures:
            print(f"  WARNING: {gid} failed -> {msg}", flush=True)
        # Fail only if core games failed (>2 failures); allow 1 transient CN CDN blip without killing entire release
        if len(failures) >= 3:
            return 1

    if args.build_android_bundle:
        from scripts.build_android_assets import build_data_bundle, sync_python_sources

        n_py = sync_python_sources()
        bundle = build_data_bundle()
        print(f"Android bundle ready: {n_py} python files, {bundle} ({bundle.stat().st_size / 1048576:.1f} MB)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
