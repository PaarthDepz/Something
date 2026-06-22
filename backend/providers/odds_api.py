"""The Odds API adapter — live decimal odds mapped to our market schema.

Pulls head-to-head, totals and spreads (Asian-handicap proxy) for a league and
matches events to a fixture by team name. Player props / corners / cards are not
on the standard plan, so those slices fall back to the model-vs-mock path in the
datahub. Returns ``None`` when no matching event is found.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

import requests

from ..config import settings
from .base import Provider

BASE = "https://api.the-odds-api.com/v4"

# Our league ids -> The Odds API sport keys.
SPORT_KEYS = {
    39: "soccer_epl",
    140: "soccer_spain_la_liga",
    135: "soccer_italy_serie_a",
    78: "soccer_germany_bundesliga",
    61: "soccer_france_ligue_one",
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


class OddsAPIProvider(Provider):
    name = "the-odds-api"
    live = True

    def _events(self, sport_key: str) -> List[dict]:
        params = {
            "apiKey": settings.odds_api_key,
            "regions": ",".join(settings.regions()),
            "markets": "h2h,totals,spreads",
            "oddsFormat": "decimal",
        }
        resp = requests.get(f"{BASE}/sports/{sport_key}/odds", params=params, timeout=20)
        resp.raise_for_status()
        return resp.json()

    def odds(self, fixture: dict) -> Optional[dict]:
        sport_key = SPORT_KEYS.get(fixture["league_id"])
        if not sport_key:
            return None
        events = self._events(sport_key)
        ev = self._match_event(events, fixture)
        if not ev:
            return None
        return self._map_event(ev, fixture)

    def _match_event(self, events: List[dict], fixture: dict) -> Optional[dict]:
        h, a = _norm(fixture["home"]), _norm(fixture["away"])
        for ev in events:
            eh, ea = _norm(ev.get("home_team", "")), _norm(ev.get("away_team", ""))
            if (h in eh or eh in h) and (a in ea or ea in a):
                return ev
        return None

    def _map_event(self, ev: dict, fixture: dict) -> dict:
        home_team = ev.get("home_team", fixture["home"])
        bookmakers = []
        for bk in ev.get("bookmakers", []):
            markets: dict = {}
            for mk in bk.get("markets", []):
                key = mk.get("key")
                outcomes = mk.get("outcomes", [])
                if key == "h2h":
                    h2h = {}
                    for o in outcomes:
                        if o["name"] == home_team:
                            h2h["Home"] = o["price"]
                        elif _norm(o["name"]) == _norm("Draw"):
                            h2h["Draw"] = o["price"]
                        else:
                            h2h["Away"] = o["price"]
                    if h2h:
                        markets["h2h"] = h2h
                elif key == "totals":
                    markets.setdefault("totals", {})
                    for o in outcomes:
                        line = str(o.get("point"))
                        markets["totals"].setdefault(line, {})
                        markets["totals"][line]["Over" if o["name"] == "Over" else "Under"] = o["price"]
                elif key == "spreads":
                    markets.setdefault("asian_handicap", {})
                    for o in outcomes:
                        point = o.get("point")
                        if point is None:
                            continue
                        # express line from the home team's perspective
                        line = f"{point:+g}" if o["name"] == home_team else f"{-point:+g}"
                        markets["asian_handicap"].setdefault(line, {})
                        side = "Home" if o["name"] == home_team else "Away"
                        markets["asian_handicap"][line][side] = o["price"]
            if markets:
                bookmakers.append({"name": bk.get("title", bk.get("key", "book")), "markets": markets})
        if not bookmakers:
            return None
        return {"fixture_id": fixture["id"], "bookmakers": bookmakers}

    def list_leagues(self):
        raise NotImplementedError

    def list_fixtures(self, league_id: int, days_ahead: int = 7):
        raise NotImplementedError

    def history(self, league_id: int):
        raise NotImplementedError

    def team_rates(self, league_id: int):
        raise NotImplementedError

    def players(self, league_id: int, team: str):
        raise NotImplementedError
