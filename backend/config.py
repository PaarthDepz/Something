"""Central configuration, loaded from environment / .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional at runtime
    pass


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _i(name: str, default: int) -> int:
    try:
        return int(float(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    data_mode: str = os.getenv("DATA_MODE", "auto").lower()

    api_football_key: str = os.getenv("API_FOOTBALL_KEY", "").strip()
    api_football_host: str = os.getenv(
        "API_FOOTBALL_HOST", "api-football-v1.p.rapidapi.com"
    ).strip()

    odds_api_key: str = os.getenv("ODDS_API_KEY", "").strip()
    odds_api_regions: str = os.getenv("ODDS_API_REGIONS", "uk,eu").strip()

    dc_time_decay: float = _f("DC_TIME_DECAY", 0.0045)
    dc_max_goals: int = _i("DC_MAX_GOALS", 10)

    min_edge: float = _f("MIN_EDGE", 0.03)
    min_ev: float = _f("MIN_EV", 0.02)
    # Guardrails so deep-longshot tails (where the model is least reliable)
    # are not flagged as "value": require a floor probability and cap odds.
    min_prob: float = _f("MIN_PROB", 0.05)
    max_odds: float = _f("MAX_ODDS", 15.0)
    kelly_fraction: float = _f("KELLY_FRACTION", 0.25)
    # Cap on full-Kelly fraction before the fractional multiplier, so very
    # short-priced "certainties" don't blow up the recommended stake.
    max_kelly: float = _f("MAX_KELLY", 0.4)
    bankroll: float = _f("BANKROLL", 1000.0)

    cache_ttl: int = _i("CACHE_TTL", 300)

    @property
    def has_stats_key(self) -> bool:
        return bool(self.api_football_key)

    @property
    def has_odds_key(self) -> bool:
        return bool(self.odds_api_key)

    def stats_live(self) -> bool:
        if self.data_mode == "mock":
            return False
        if self.data_mode == "live":
            return True
        return self.has_stats_key

    def odds_live(self) -> bool:
        if self.data_mode == "mock":
            return False
        if self.data_mode == "live":
            return True
        return self.has_odds_key

    def regions(self) -> List[str]:
        return [r.strip() for r in self.odds_api_regions.split(",") if r.strip()]


settings = Settings()
