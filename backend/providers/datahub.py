"""Orchestrates providers: live-first with per-slice mock fallback + caching.

The rest of the app talks only to the DataHub. It decides, for each slice of
data, whether to use a live provider or the mock provider, fits and caches the
Dixon-Coles goals model, and records which sources were actually used so the UI
can show data provenance.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from ..config import settings
from ..models.dixon_coles import DixonColesModel
from .api_football import APIFootballProvider
from .base import TTLCache
from .mock import mock_provider
from .odds_api import OddsAPIProvider


class DataHub:
    def __init__(self):
        self.cache = TTLCache(settings.cache_ttl)
        self.mock = mock_provider
        self.stats = APIFootballProvider() if settings.stats_live() else None
        self.odds_provider = OddsAPIProvider() if settings.odds_live() else None
        self._fixtures: Dict[int, dict] = {}
        self.sources_used: Dict[str, str] = {}

    # ── provenance ──────────────────────────────────────────────────────
    def _mark(self, slice_name: str, source: str) -> None:
        self.sources_used[slice_name] = source

    def status(self) -> dict:
        return {
            "data_mode": settings.data_mode,
            "stats_live": bool(self.stats),
            "odds_live": bool(self.odds_provider),
            "stats_provider": "api-football" if self.stats else "mock",
            "odds_provider": "the-odds-api" if self.odds_provider else "mock",
            "sources_used": dict(self.sources_used),
        }

    # ── leagues / fixtures ──────────────────────────────────────────────
    def list_leagues(self) -> List[dict]:
        if self.stats:
            try:
                leagues = self.cache.get_or_set("leagues:live", self.stats.list_leagues)
                self._mark("leagues", "api-football")
                return leagues
            except Exception:
                pass
        self._mark("leagues", "mock")
        return self.mock.list_leagues()

    def list_fixtures(self, league_id: int) -> List[dict]:
        fixtures = None
        if self.stats:
            try:
                fixtures = self.cache.get_or_set(
                    f"fixtures:{league_id}", lambda: self.stats.list_fixtures(league_id)
                )
                self._mark("fixtures", "api-football")
            except Exception:
                fixtures = None
        if not fixtures:
            fixtures = self.mock.list_fixtures(league_id)
            self._mark("fixtures", "mock")
        for fx in fixtures:
            self._fixtures[fx["id"]] = fx
        return fixtures

    def get_fixture(self, fixture_id: int) -> Optional[dict]:
        if fixture_id in self._fixtures:
            return self._fixtures[fixture_id]
        # rebuild registry across leagues if cold
        for lg in self.list_leagues():
            self.list_fixtures(lg["id"])
            if fixture_id in self._fixtures:
                return self._fixtures[fixture_id]
        return None

    # ── models / rates / players ────────────────────────────────────────
    def goals_model(self, league_id: int) -> DixonColesModel:
        cached = self.cache.get(f"dc:{league_id}")
        if cached:
            return cached
        history = None
        if self.stats:
            try:
                history = self.stats.history(league_id)
                self._mark("history", "api-football")
            except Exception:
                history = None
        if not history:
            history = self.mock.history(league_id)
            self._mark("history", "mock")
        try:
            model = DixonColesModel.fit(history, time_decay=settings.dc_time_decay)
        except Exception:
            # last-resort: neutral model so the app never hard-fails
            model = DixonColesModel.from_strengths({}, {})
        self.cache.set(f"dc:{league_id}", model)
        return model

    def team_rates(self, league_id: int) -> Dict[str, dict]:
        if self.stats:
            try:
                rates = self.stats.team_rates(league_id)
                self._mark("team_rates", "api-football")
                return rates
            except Exception:
                pass
        self._mark("team_rates", "mock")
        return self.mock.team_rates(league_id)

    def players(self, league_id: int, team: str) -> List[dict]:
        if self.stats:
            try:
                roster = self.stats.players(league_id, team)
                if roster:
                    self._mark("players", "api-football")
                    return roster
            except Exception:
                pass
        self._mark("players", "mock")
        return self.mock.players(league_id, team)

    # ── odds ────────────────────────────────────────────────────────────
    def odds(self, fixture: dict) -> dict:
        if self.odds_provider:
            try:
                live = self.odds_provider.odds(fixture)
                if live and live.get("bookmakers"):
                    self._mark("odds", "the-odds-api")
                    return live
            except Exception:
                pass
        self._mark("odds", "mock")
        return self.mock.odds(fixture)


datahub = DataHub()
