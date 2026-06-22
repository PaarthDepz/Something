"""Corner and card count models.

Corners are modelled as Poisson; cards are over-dispersed (referee strictness,
match temperament) and modelled as negative-binomial. Expected match counts
come from each team's for/against rates blended with the league average and a
referee adjustment for cards.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .poisson_utils import (
    at_least_k,
    nbinom_pmf_vector,
    over_under_from_pmf,
    poisson_pmf_vector,
)

CORNER_LINES = [8.5, 9.5, 10.5, 11.5, 12.5]
CARD_LINES = [2.5, 3.5, 4.5, 5.5]
MAX_CORNERS = 30
MAX_CARDS = 15


@dataclass
class TeamCountRates:
    """Per-team average counts: for/against at home and away."""

    corners_for: float = 5.2
    corners_against: float = 5.2
    cards_for: float = 1.9
    cards_against: float = 1.9


def expected_match_corners(home: TeamCountRates, away: TeamCountRates, league_avg: float = 10.4) -> Dict[str, float]:
    """Blend attacking corner generation vs opponent corners conceded."""
    home_exp = _blend(home.corners_for, away.corners_against, league_avg / 2)
    away_exp = _blend(away.corners_for, home.corners_against, league_avg / 2)
    # mild home tilt: home sides win slightly more corners
    home_exp *= 1.06
    return {"home": home_exp, "away": away_exp, "total": home_exp + away_exp}


def expected_match_cards(
    home: TeamCountRates,
    away: TeamCountRates,
    ref_strictness: float = 1.0,
    league_avg: float = 3.8,
) -> Dict[str, float]:
    home_exp = _blend(home.cards_for, away.cards_against, league_avg / 2)
    away_exp = _blend(away.cards_for, home.cards_against, league_avg / 2)
    home_exp *= ref_strictness
    away_exp *= ref_strictness * 1.05  # away teams pick up marginally more cards
    return {"home": home_exp, "away": away_exp, "total": home_exp + away_exp}


def corner_markets(expected: Dict[str, float], lines: List[float] = CORNER_LINES) -> Dict:
    total_pmf = poisson_pmf_vector(expected["total"], MAX_CORNERS)
    out = {"expected": round(expected["total"], 2), "totals": {}, "team_totals": {}}
    for line in lines:
        out["totals"][f"{line:g}"] = over_under_from_pmf(total_pmf, line)
    for side in ("home", "away"):
        pmf = poisson_pmf_vector(expected[side], MAX_CORNERS)
        out["team_totals"][side] = {
            f"{ln:g}": over_under_from_pmf(pmf, ln) for ln in (3.5, 4.5, 5.5, 6.5)
        }
    return out


def card_markets(expected: Dict[str, float], dispersion: float = 6.0, lines: List[float] = CARD_LINES) -> Dict:
    total_pmf = nbinom_pmf_vector(expected["total"], dispersion, MAX_CARDS)
    out = {"expected": round(expected["total"], 2), "totals": {}, "team_totals": {}}
    for line in lines:
        out["totals"][f"{line:g}"] = over_under_from_pmf(total_pmf, line)
    for side in ("home", "away"):
        pmf = nbinom_pmf_vector(expected[side], dispersion, MAX_CARDS)
        out["team_totals"][side] = {
            f"{ln:g}": over_under_from_pmf(pmf, ln) for ln in (1.5, 2.5, 3.5)
        }
    return out


def _blend(team_for: float, opp_against: float, anchor: float) -> float:
    """Geometric-ish blend of a team's rate and the opponent's conceded rate,
    softly anchored to the league half-average to tame small samples."""
    val = (0.45 * team_for) + (0.45 * opp_against) + (0.10 * anchor)
    return float(max(val, 0.1))
