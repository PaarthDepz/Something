"""API-Football (RapidAPI) adapter for fixtures, results and rosters.

Implements the data that drives the goals model directly from the live feed
(leagues, upcoming fixtures, recent results). Corner/card rates and detailed
player per-90 numbers require many secondary calls and are left to the
datahub's fallback when not available, so the app degrades gracefully rather
than failing. Every method is defensive: network or shape errors raise and the
datahub substitutes mock data for that slice.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

import requests

from ..config import settings
from .base import Provider

BASE = "https://api-football-v1.p.rapidapi.com/v3"

# Map our stable league ids -> (api id, name, country). Ids match the mock set
# so the dashboard behaves identically whether live or mock.
LEAGUE_META = {
    39: ("Premier League", "England"),
    140: ("La Liga", "Spain"),
    135: ("Serie A", "Italy"),
    78: ("Bundesliga", "Germany"),
    61: ("Ligue 1", "France"),
}


class APIFootballProvider(Provider):
    name = "api-football"
    live = True

    def __init__(self):
        self._season = self._guess_season()

    def _headers(self) -> dict:
        return {
            "x-rapidapi-key": settings.api_football_key,
            "x-rapidapi-host": settings.api_football_host,
        }

    def _get(self, path: str, params: dict) -> dict:
        resp = requests.get(f"{BASE}{path}", headers=self._headers(), params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        if data.get("errors"):
            raise RuntimeError(f"API-Football error: {data['errors']}")
        return data

    @staticmethod
    def _guess_season() -> int:
        now = datetime.now(timezone.utc)
        # European seasons span Aug-May; label by the starting year.
        return now.year if now.month >= 7 else now.year - 1

    def list_leagues(self) -> List[dict]:
        return [{"id": lid, "name": n, "country": c} for lid, (n, c) in LEAGUE_META.items()]

    def list_fixtures(self, league_id: int, days_ahead: int = 7) -> List[dict]:
        data = self._get("/fixtures", {"league": league_id, "season": self._season, "next": 20})
        name = LEAGUE_META.get(league_id, ("", ""))[0]
        out = []
        for item in data.get("response", []):
            fx = item["fixture"]
            teams = item["teams"]
            out.append({
                "id": fx["id"],
                "league_id": league_id,
                "league": name,
                "home": teams["home"]["name"],
                "away": teams["away"]["name"],
                "kickoff": fx["date"],
                "status": fx["status"]["short"],
            })
        return out

    def history(self, league_id: int) -> List[dict]:
        matches: List[dict] = []
        for season in (self._season, self._season - 1):
            try:
                data = self._get("/fixtures", {"league": league_id, "season": season, "status": "FT"})
            except Exception:
                continue
            for item in data.get("response", []):
                goals = item.get("goals", {})
                if goals.get("home") is None or goals.get("away") is None:
                    continue
                matches.append({
                    "home": item["teams"]["home"]["name"],
                    "away": item["teams"]["away"]["name"],
                    "home_goals": int(goals["home"]),
                    "away_goals": int(goals["away"]),
                    "date": item["fixture"]["date"],
                })
            if len(matches) >= 60:
                break
        if len(matches) < 20:
            raise RuntimeError("Insufficient live history")
        return matches

    # Corner/card rates and player rosters need heavy secondary calls; signal
    # the datahub to fall back rather than burning the quota.
    def team_rates(self, league_id: int) -> Dict[str, dict]:
        raise NotImplementedError

    def players(self, league_id: int, team: str) -> List[dict]:
        raise NotImplementedError

    def odds(self, fixture: dict) -> Optional[dict]:
        raise NotImplementedError
