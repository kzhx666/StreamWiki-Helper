"""OpenDota Live Match API helper to narrow hero recognition pool to the exact 10 heroes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import httpx


OPENDOTA_LIVE_URL = "https://api.opendota.com/api/live"


@dataclass
class LiveMatchInfo:
    match_id: str
    radiant_name: str
    dire_name: str
    average_mmr: int
    spectators: int
    game_time: int
    radiant_score: int
    dire_score: int
    radiant_hero_ids: list[int] = field(default_factory=list)
    dire_hero_ids: list[int] = field(default_factory=list)
    player_names: list[str] = field(default_factory=list)

    @property
    def all_hero_ids(self) -> list[int]:
        return [hid for hid in (self.radiant_hero_ids + self.dire_hero_ids) if hid > 0]

    def summary(self, hero_name_lookup: Optional[dict[int, str]] = None) -> str:
        r_name = self.radiant_name or "天辉"
        d_name = self.dire_name or "夜魇"
        mins = max(0, self.game_time) // 60
        mmr_txt = f"{self.average_mmr}分" if self.average_mmr > 0 else "职业/联赛"
        players_txt = f" | 选手: {', '.join(self.player_names[:4])}" if self.player_names else ""
        heroes_txt = ""
        if hero_name_lookup and self.all_hero_ids:
            names = [hero_name_lookup.get(h, str(h)) for h in self.all_hero_ids[:6]]
            heroes_txt = f" | {' / '.join(names)}..."
        return f"[{mmr_txt} {mins}m {self.radiant_score}:{self.dire_score}] {r_name} vs {d_name}{players_txt}{heroes_txt}"


def fetch_live_matches(limit: int = 60) -> list[LiveMatchInfo]:
    """Fetch currently active high-MMR / tournament Dota 2 matches from OpenDota."""
    headers = {"User-Agent": "Mozilla/5.0"}
    with httpx.Client(headers=headers, timeout=12.0, follow_redirects=True) as client:
        resp = client.get(OPENDOTA_LIVE_URL)
        resp.raise_for_status()
        raw_games = resp.json()

    matches: list[LiveMatchInfo] = []
    for g in raw_games[:limit]:
        players = g.get("players") or []
        rad_ids: list[int] = []
        dire_ids: list[int] = []
        p_names: list[str] = []
        for idx, p in enumerate(players):
            hid = int(p.get("hero_id") or 0)
            team = p.get("team")
            if team == 0 or (team is None and idx < 5):
                if hid > 0:
                    rad_ids.append(hid)
            else:
                if hid > 0:
                    dire_ids.append(hid)
            pname = (p.get("name") or "").strip()
            if pname:
                p_names.append(pname)

        if not (rad_ids or dire_ids):
            continue

        matches.append(
            LiveMatchInfo(
                match_id=str(g.get("match_id") or g.get("lobby_id") or ""),
                radiant_name=str(g.get("team_name_radiant") or "").strip(),
                dire_name=str(g.get("team_name_dire") or "").strip(),
                average_mmr=int(g.get("average_mmr") or 0),
                spectators=int(g.get("spectators") or 0),
                game_time=int(g.get("game_time") or 0),
                radiant_score=int(g.get("radiant_score") or 0),
                dire_score=int(g.get("dire_score") or 0),
                radiant_hero_ids=rad_ids,
                dire_hero_ids=dire_ids,
                player_names=p_names,
            )
        )

    matches.sort(key=lambda m: (bool(m.radiant_name or m.dire_name), m.spectators, m.average_mmr), reverse=True)
    return matches
