"""Turn (model probability, market odds) into actionable value metrics.

Workflow per selection:
  1. implied probability from decimal odds = 1 / odds
  2. de-vig the book of mutually-exclusive outcomes to a fair market prob
  3. edge        = model_prob - fair_market_prob
  4. expected value (EV) per unit staked = model_prob * (odds - 1) - (1 - model_prob)
  5. risk:reward = stake (1) : profit (odds - 1)
  6. Kelly stake = fractional Kelly on the *offered* odds
A selection is flagged as value when edge >= MIN_EDGE and EV >= MIN_EV.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


def implied_prob(odds: float) -> float:
    return 1.0 / odds if odds and odds > 0 else 0.0


def devig(odds_map: Dict[str, float]) -> Dict[str, float]:
    """Normalise implied probabilities of a complete market to remove overround."""
    raw = {k: implied_prob(o) for k, o in odds_map.items() if o and o > 0}
    total = sum(raw.values())
    if total <= 0:
        return {k: 0.0 for k in odds_map}
    return {k: v / total for k, v in raw.items()}


def expected_value(model_prob: float, odds: float) -> float:
    """EV per 1 unit staked."""
    return model_prob * (odds - 1.0) - (1.0 - model_prob)


def kelly_fraction(model_prob: float, odds: float) -> float:
    """Full-Kelly fraction of bankroll. Negative -> no bet."""
    b = odds - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - model_prob
    f = (b * model_prob - q) / b
    return max(f, 0.0)


@dataclass
class ValueBet:
    market: str
    selection: str
    model_prob: float
    fair_odds: float
    book_odds: float
    bookmaker: str
    implied_prob: float
    edge: float
    ev: float
    risk_reward: float
    kelly: float
    stake: float
    confidence: float
    rating: str

    def to_dict(self) -> Dict:
        return {
            "market": self.market,
            "selection": self.selection,
            "model_prob": round(self.model_prob, 4),
            "fair_odds": round(self.fair_odds, 3),
            "book_odds": round(self.book_odds, 3),
            "bookmaker": self.bookmaker,
            "implied_prob": round(self.implied_prob, 4),
            "edge": round(self.edge, 4),
            "edge_pct": round(self.edge * 100, 2),
            "ev": round(self.ev, 4),
            "ev_pct": round(self.ev * 100, 2),
            "risk_reward": round(self.risk_reward, 2),
            "kelly": round(self.kelly, 4),
            "stake": round(self.stake, 2),
            "confidence": round(self.confidence, 3),
            "rating": self.rating,
        }


def evaluate_selection(
    market: str,
    selection: str,
    model_prob: float,
    book_odds: float,
    bookmaker: str,
    fair_market_prob: Optional[float],
    *,
    kelly_frac: float,
    bankroll: float,
    n_matches: int = 0,
    max_kelly: float = 0.4,
) -> Optional[ValueBet]:
    """Build a :class:`ValueBet` if the inputs are well-formed, else ``None``."""
    if not book_odds or book_odds <= 1.0 or model_prob <= 0:
        return None
    imp = implied_prob(book_odds)
    reference = fair_market_prob if fair_market_prob is not None else imp
    edge = model_prob - reference
    ev = expected_value(model_prob, book_odds)
    full_kelly = min(kelly_fraction(model_prob, book_odds), max_kelly)
    stake = full_kelly * kelly_frac * bankroll
    fair_odds = 1.0 / model_prob if model_prob > 0 else 0.0
    risk_reward = (book_odds - 1.0)  # reward per 1 unit of risk

    confidence = _confidence(edge, ev, model_prob, n_matches)
    rating = _rating(edge, ev)

    return ValueBet(
        market=market,
        selection=selection,
        model_prob=model_prob,
        fair_odds=fair_odds,
        book_odds=book_odds,
        bookmaker=bookmaker,
        implied_prob=imp,
        edge=edge,
        ev=ev,
        risk_reward=risk_reward,
        kelly=full_kelly,
        stake=stake,
        confidence=confidence,
        rating=rating,
    )


def _confidence(edge: float, ev: float, model_prob: float, n_matches: int) -> float:
    """Heuristic 0-1 score: bigger edge + sample support + sane probability."""
    edge_score = min(max(edge / 0.15, 0.0), 1.0)
    ev_score = min(max(ev / 0.25, 0.0), 1.0)
    # outcomes that are neither near-certain nor near-impossible are more reliable
    balance = 1.0 - abs(model_prob - 0.5) * 1.4
    balance = min(max(balance, 0.2), 1.0)
    sample = min(n_matches / 200.0, 1.0) if n_matches else 0.5
    return float(0.4 * edge_score + 0.3 * ev_score + 0.15 * balance + 0.15 * sample)


def _rating(edge: float, ev: float) -> str:
    if edge >= 0.08 and ev >= 0.12:
        return "strong"
    if edge >= 0.05 and ev >= 0.06:
        return "solid"
    if edge >= 0.02 and ev >= 0.0:
        return "lean"
    return "pass"
