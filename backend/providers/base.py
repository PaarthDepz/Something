"""Provider interface + a tiny TTL cache shared by adapters.

A provider returns plain dicts in these canonical shapes:

league   = {"id", "name", "country"}
fixture  = {"id", "league_id", "league", "home", "away", "kickoff", "status"}
history  = [{"home", "away", "home_goals", "away_goals", "date"}, ...]
rates    = {team_name: {"corners_for","corners_against","cards_for","cards_against"}}
players  = {team_name: [{"name","team","position","minutes_per_game",
                         "shots_p90","sot_p90","goals_p90","assists_p90","cards_p90"}]}
odds     = {"fixture_id", "bookmakers": [{"name", "markets": {...}}]}
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional


class TTLCache:
    def __init__(self, ttl: int = 300):
        self.ttl = ttl
        self._store: Dict[str, tuple] = {}

    def get(self, key: str) -> Optional[Any]:
        item = self._store.get(key)
        if not item:
            return None
        ts, value = item
        if time.time() - ts > self.ttl:
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any) -> None:
        self._store[key] = (time.time(), value)

    def get_or_set(self, key: str, producer: Callable[[], Any]) -> Any:
        cached = self.get(key)
        if cached is not None:
            return cached
        value = producer()
        self.set(key, value)
        return value


class Provider:
    """Base class. Concrete providers override the methods they support."""

    name = "base"
    live = False

    def list_leagues(self) -> List[dict]:
        raise NotImplementedError

    def list_fixtures(self, league_id: int, days_ahead: int = 7) -> List[dict]:
        raise NotImplementedError

    def history(self, league_id: int) -> List[dict]:
        raise NotImplementedError

    def team_rates(self, league_id: int) -> Dict[str, dict]:
        raise NotImplementedError

    def players(self, league_id: int, team: str) -> List[dict]:
        raise NotImplementedError

    def odds(self, fixture: dict) -> Optional[dict]:
        raise NotImplementedError
