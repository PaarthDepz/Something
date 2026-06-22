"""Player prop models: shots, shots on target, goals, assists, cards.

Each player carries per-90 rates. Expected event counts scale those rates by
expected minutes and a match-context multiplier (team attacking strength vs
opponent defence from the goals model). Discrete props are priced with Poisson;
anytime-scorer / card props collapse to a single probability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .poisson_utils import at_least_k, poisson_pmf_vector

MAX_EVENTS = 15


@dataclass
class PlayerRates:
    name: str
    team: str
    position: str = "MID"
    minutes_per_game: float = 80.0
    shots_p90: float = 1.5
    sot_p90: float = 0.6
    goals_p90: float = 0.25
    assists_p90: float = 0.18
    cards_p90: float = 0.25


def _expected(rate_p90: float, minutes: float, context: float) -> float:
    return float(max(rate_p90 * (minutes / 90.0) * context, 1e-4))


def player_prop_lines(
    player: PlayerRates,
    attack_context: float = 1.0,
    discipline_context: float = 1.0,
) -> Dict:
    """Price the common player markets for one player.

    ``attack_context`` scales offensive output (e.g. team expected goals vs
    league baseline); ``discipline_context`` scales card likelihood (e.g.
    referee strictness and match heat).
    """
    minutes = player.minutes_per_game

    exp_shots = _expected(player.shots_p90, minutes, attack_context)
    exp_sot = _expected(player.sot_p90, minutes, attack_context)
    exp_goals = _expected(player.goals_p90, minutes, attack_context)
    exp_assists = _expected(player.assists_p90, minutes, attack_context)
    exp_cards = _expected(player.cards_p90, minutes, discipline_context)

    shots_pmf = poisson_pmf_vector(exp_shots, MAX_EVENTS)
    sot_pmf = poisson_pmf_vector(exp_sot, MAX_EVENTS)

    return {
        "player": player.name,
        "team": player.team,
        "position": player.position,
        "expected": {
            "shots": round(exp_shots, 2),
            "shots_on_target": round(exp_sot, 2),
            "goals": round(exp_goals, 2),
            "assists": round(exp_assists, 2),
            "cards": round(exp_cards, 2),
        },
        "shots_over": {f"{ln:g}": at_least_k(shots_pmf, int(ln + 0.5)) for ln in (0.5, 1.5, 2.5, 3.5)},
        "sot_over": {f"{ln:g}": at_least_k(sot_pmf, int(ln + 0.5)) for ln in (0.5, 1.5, 2.5)},
        "anytime_goal": 1.0 - float(np.exp(-exp_goals)),
        "anytime_assist": 1.0 - float(np.exp(-exp_assists)),
        "to_be_carded": 1.0 - float(np.exp(-exp_cards)),
    }
